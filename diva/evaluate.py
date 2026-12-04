"""Held-out evaluation: DIVA's causal posterior-weighted marginal likelihood, the RNN likelihood, posterior tempering, and checkpoint loading.

The DIVA estimator (Methods, held-out prediction): for every trial t of block b, the encoder reads the participant's whole history so far (all
earlier blocks plus trials 1..t of block b), N draws z ~ q(z | history) are taken, the CPRNN is re-run from the start of block b under each
draw, and p(choice_t) is averaged over draws. CPRNN = the same decoder with z = 0. Results are per-participant NLL per real trial.
"""
import json, math, os
import numpy as np, torch, torch.nn.functional as F
from diva.models import CPRNN, IDRNN, DIVA, RNN, LookupEncoder, Step1Model, make_task_embedding

__all__ = ["TAUS", "N_DRAWS", "causal_loglik", "diva_nll", "rnn_nll", "MeanEncoder", "TempEncoder", "eval_tempered", "lofo_tau",
           "checkpoint_path", "load_run", "load_step1"]

TAUS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]   # posterior temperature grid: 0 = posterior-mean plug-in, 1 = untempered
N_DRAWS = 200


@torch.no_grad()
def causal_loglik(model, blocks, y, N=N_DRAWS, id_case=True, enc_blocks=None):
    """Causal posterior-weighted marginal log-likelihood [test_latentrnn_secondstep_causal_posterior_weighting].

    Random numbers: one torch.randn((N, z_dim)) per scored trial, in participant / block / trial order (seed before calling).
    The CPRNN restarts from z2h0(z) at every block if model.reinit_decoder_per_block, else from the state reached on the previous block
    with the posterior mean of its last trial.

    Args:
        model (DIVA): trained model.
        blocks (torch.Tensor): inputs (batch, block, trial, in_dim).
        y (torch.Tensor): choices (batch, block, trial), -100 = not scored.
        N (int): posterior draws per trial.
        id_case (bool): True = DIVA; False = CPRNN (z = 0, no encoder).
        enc_blocks (torch.Tensor, optional): encoder input if it differs from blocks (batch, block, trial, enc_in_dim).
    Returns:
        tuple: summed log-likelihood per participant (batch,) and causal posterior means (batch, block * trial, z_dim) (zeros where unscored).
    """
    model.eval()
    y = y.squeeze(-1)
    B, Bk, T = blocks.shape[:3]
    z_dim, device = model.decoder.z2h0.in_features, blocks.device
    enc = enc_blocks if enc_blocks is not None else blocks
    ll, mu_all = torch.zeros(B, device=device), torch.zeros(B, Bk * T, z_dim)
    reinit = id_case and model.reinit_decoder_per_block
    for i in range(B):
        ll_i, h_start = 0.0, None
        for b in range(Bk):
            if reinit and b > 0: h_start = None
            x_b, acts = blocks[i, b], y[i, b]
            n_valid, mu_last, ll_b = int((acts >= 0).float().sum().item()), None, 0.0
            prev = enc[i, :b] if id_case and b > 0 else None
            for t in range(1, T + 1):
                a = acts[t - 1].long()
                if a < 0: continue
                if id_case:
                    cur = torch.full((T, enc.shape[-1]), -100.0, device=device); cur[:t] = enc[i, b, :t]
                    hist = torch.cat([prev, cur.unsqueeze(0)], dim=0) if prev is not None else cur.unsqueeze(0)
                    mu, lv = model.encoder(hist.unsqueeze(0), return_per_timestep=False)
                    mu, lv = mu[0], lv[0]
                    mu_all[i, b * T + (t - 1)] = mu
                    z = mu + torch.exp(0.5 * lv) * torch.randn((N, z_dim), device=device); mu_last = mu
                else:
                    z = torch.zeros((N, z_dim), device=device)
                h0 = h_start.expand(1, N, -1).contiguous() if id_case and h_start is not None else None
                logits, _ = model.decoder(model.append_task(x_b[:t].unsqueeze(0), b).expand(N, -1, -1), z, hidden=h0)
                ll_b += (torch.logsumexp(F.log_softmax(logits[:, -1], dim=-1)[:, a], dim=0) - math.log(N)).item()
            ll_i += ll_b
            if id_case and n_valid > 0 and mu_last is not None:
                _, h_start = model.decoder(model.append_task(x_b[:n_valid].unsqueeze(0), b), mu_last.unsqueeze(0), hidden=h_start)
        ll[i] = ll_i
    return ll, mu_all


def _per_trial(ll, y):
    return (-ll.cpu() / (y >= 0).reshape(y.shape[0], -1).sum(dim=1).float().cpu().clamp(min=1)).numpy()


def diva_nll(model, X, y, N=N_DRAWS, id_case=True, enc_X=None):
    """Held-out NLL per real trial of DIVA (id_case=True) or of its CPRNN (id_case=False) [compute_rnn_likelihoods_torch, latent branch].

    Args:
        X (torch.Tensor): inputs (batch, trial, in_dim) (single block) or (batch, block, trial, in_dim).
        y (torch.Tensor): choices (batch, [block,] trial), -100 = not scored.
    Returns:
        tuple: NLL per participant (batch,) and causal posterior means (batch, block * trial, z_dim).
    """
    if X.dim() == 3: X, y, enc_X = X.unsqueeze(1), y.unsqueeze(1), (enc_X.unsqueeze(1) if enc_X is not None else None)
    ll, mu = causal_loglik(model, X, y, N=N, id_case=id_case, enc_blocks=enc_X)
    return _per_trial(ll, y), mu


@torch.no_grad()
def rnn_nll(model, X, y):
    """Held-out NLL per real trial of the RNN [compute_rnn_likelihoods_torch, vanilla branch].

    Args:
        model (RNN): trained model.
        X (torch.Tensor): inputs (batch, [block,] trial, in_dim).
        y (torch.Tensor): choices (batch, [block,] trial), -100 = not scored.
    Returns:
        tuple: NLL per participant (batch,) and hidden states (batch, [block *] trial, hid).
    """
    B = y.shape[0]
    logits, _, h = model(X)
    if h.dim() == 4: h = h.reshape(B, -1, h.shape[-1])
    valid = y >= 0; safe = y.clone(); safe[~valid] = 0
    p = F.softmax(logits, dim=-1).gather(-1, safe.long().unsqueeze(-1)).squeeze(-1); p[~valid] = 1.0
    ll = p.clamp(min=1e-8).log().reshape(B, -1).sum(dim=1)
    return (-ll / valid.reshape(B, -1).sum(dim=1).float().clamp(min=1)).cpu().numpy(), h


class MeanEncoder(torch.nn.Module):
    """Posterior-mean plug-in (tau = 0): log-variance forced to -40, so every draw equals mu up to 2e-9."""
    def __init__(self, enc): super().__init__(); self.enc = enc
    def forward(self, x, return_per_timestep=False):
        mu, lv = self.enc(x, return_per_timestep=return_per_timestep); return mu, torch.full_like(lv, -40.0)


class TempEncoder(torch.nn.Module):
    """Tempered posterior: the posterior SD scaled by tau (log-variance + 2 log tau)."""
    def __init__(self, enc, tau): super().__init__(); self.enc = enc; self.shift = 2.0 * math.log(tau)
    def forward(self, x, return_per_timestep=False):
        mu, lv = self.enc(x, return_per_timestep=return_per_timestep); return mu, lv + self.shift


def eval_tempered(model, X, y, taus=TAUS, N=N_DRAWS):
    """Held-out NLL at every posterior temperature, and of the CPRNN [z_ablation_nll_eval.eval_tempered].

    Every pass starts from torch.manual_seed(0); tau = 0 uses the posterior mean with a single draw.

    Args:
        model (DIVA): trained model (its encoder is restored afterwards).
        X (torch.Tensor): inputs (batch, [block,] trial, in_dim).
        y (torch.Tensor): choices (batch, [block,] trial), -100 = not scored.
    Returns:
        tuple: {tau: NLL per participant (batch,)} and the CPRNN NLL per participant (batch,).
    """
    enc0, out = model.encoder, {}
    for tau in taus:
        model.encoder = MeanEncoder(enc0) if tau == 0 else TempEncoder(enc0, tau); torch.manual_seed(0)
        out[tau] = diva_nll(model, X, y, N=(1 if tau == 0 else N))[0]
    model.encoder = enc0; torch.manual_seed(0)
    return out, diva_nll(model, X, y, N=N, id_case=False)[0]


def lofo_tau(ev, key_cols):
    """Leave-one-fold-out tau* [z_ablation_nll_eval.lofo_tau]: per fold f, the tau minimising the mean NLL over the other folds' rows.

    Args:
        ev (pd.DataFrame): long table with columns key_cols + ['fold', 'tau', 'nll'] (one row per participant, seed, tau).
        key_cols (list): grouping columns (e.g. ['task']); [] for one tau* per fold.
    Returns:
        dict: tuple(key values) + (fold,) -> tau*. Ties go to the smallest tau.
    """
    g = ev.groupby(key_cols + ["fold", "tau"]).nll.mean().reset_index(); keys = ev[key_cols].drop_duplicates(); tau = {}
    for _, kr in keys.iterrows():
        gg = g[(g[key_cols] == kr.values).all(1)] if key_cols else g
        for f in sorted(gg.fold.unique()):
            tau[tuple(kr.values) + (int(f),)] = float(gg[gg.fold != f].groupby("tau").nll.mean().idxmin())
    return tau


def checkpoint_path(run_dir, cfg=None):
    """The evaluated checkpoint of a run: epoch{cv_selected_epoch}.pt (inner-CV runs; after step 2.5 if it ran), else the last epochNNNN.pt."""
    cfg = cfg or json.load(open(os.path.join(run_dir, "config.json"))); d = os.path.join(run_dir, "checkpoints"); ep = cfg.get("cv_selected_epoch")
    if ep and os.path.exists(os.path.join(d, f"epoch{ep:04d}.pt")): return os.path.join(d, f"epoch{ep:04d}.pt")
    return os.path.join(d, sorted(f for f in os.listdir(d) if f.startswith("epoch") and f.endswith(".pt") and "pre_step25" not in f)[-1])


def load_run(run_dir, kind, task_ids=None, checkpoint=None, continuous_encoder=None, pack_padding=None, reinit_decoder_per_block=None,
             device="cpu"):
    """Load a trained DIVA or RNN run directory (config.json + checkpoints/) with strict state-dict matching.

    Architecture flags come from config.json's model_config; 'continuous_encoder' and 'reinit_decoder_per_block' must be recorded there
    (no silent defaults), 'pack_padding' is absent from runs that predate the option (= False). Pass a flag explicitly to override it.

    Args:
        run_dir (str): run directory.
        kind (str): 'diva' or 'rnn'.
        task_ids (torch.Tensor, optional): task id per block (block,) for multi-task models.
        checkpoint (str, optional): checkpoint file; default checkpoint_path(run_dir).
    Returns:
        DIVA or RNN in eval mode.
    """
    cfg = json.load(open(os.path.join(run_dir, "config.json"))); mc = cfg["model_config"]
    n_tasks, d_task = mc.get("n_tasks"), mc.get("task_emb_dim", 0)
    if kind == "diva":
        enc = IDRNN(mc["enc_in_dim"], mc["z_dim"], hid=mc["enc_hidden"], n_tasks=n_tasks, task_emb_dim=d_task,
                    continuous_encoder=mc["continuous_encoder"] if continuous_encoder is None else continuous_encoder,
                    pack_padding=mc.get("pack_padding", False) if pack_padding is None else pack_padding)
        m = DIVA(enc, CPRNN(mc["dec_in_dim"], mc["z_dim"], mc["hidden"], mc["A"]), make_task_embedding(n_tasks, d_task),
                 reinit_decoder_per_block=mc["reinit_decoder_per_block"] if reinit_decoder_per_block is None else reinit_decoder_per_block)
    else:
        m = RNN(mc["hidden"], mc["dec_in_dim"], mc["A"], n_tasks=n_tasks, task_emb_dim=d_task)
    m.load_state_dict(torch.load(checkpoint or checkpoint_path(run_dir, cfg), map_location=device), strict=True)
    m.to(device)
    if task_ids is not None: m.set_task_ids(task_ids.to(device))
    return m.eval()


def load_step1(run_dir, task_ids=None, device="cpu"):
    """Load the step-1 model (lookup embeddings + CPRNN + task embedding) of a DIVA run from frozen_decoder/policy_model.pt (strict)."""
    mc = json.load(open(os.path.join(run_dir, "config.json")))["model_config"]
    m = Step1Model(LookupEncoder(mc["n_participants_train"], mc["z_dim"]), CPRNN(mc["dec_in_dim"], mc["z_dim"], mc["hidden"], mc["A"]),
                   n_tasks=mc.get("n_tasks"), task_emb_dim=mc.get("task_emb_dim", 0))
    m.load_state_dict(torch.load(os.path.join(run_dir, "frozen_decoder", "policy_model.pt"), map_location=device), strict=True)
    m.to(device)
    if task_ids is not None: m.set_task_ids(task_ids.to(device))
    return m.eval()
