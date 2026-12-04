"""Training of DIVA (step 1, step 2, step 2.5) and of the RNN baseline, as used for the published models.

Every trainer is full-batch Adam over all training participants. Random numbers: the step-2 prefix curriculum and the inner-CV splits use
numpy's global generator, model initialisation torch's; seed both before building models (experiments/train.py does, in the original order).
Targets are choice indices with -100 at padded trials (ignored by every loss).
"""
import os
import numpy as np, torch, torch.nn.functional as F
from sklearn.model_selection import KFold

__all__ = ["policy_nll", "distillation_nll", "step2_loss", "kl_bernoulli", "train_step1", "train_step1_legacy", "step1_specificity",
           "train_step2", "inner_cv_step2", "train_step2_5", "train_rnn", "inner_cv_rnn"]


def policy_nll(logits, targets, block_weights=None):
    """Choice cross-entropy of a block-structured model [elbo_lossZ].

    Args:
        logits (torch.Tensor): (batch, block, trial, A).
        targets (torch.Tensor): choices (batch, block, trial), -100 = padding.
        block_weights (torch.Tensor, optional): (block,). None -> mean over all real trials; else the per-block mean NLL averaged with these weights
            (multi-task models: 'uniform' weighting = every block counts equally whatever its length).
    Returns:
        torch.Tensor: scalar loss.
    """
    A = logits.shape[-1]
    if block_weights is None: return F.cross_entropy(logits.reshape(-1, A), targets.long().reshape(-1), ignore_index=-100, reduction='mean')
    nll = torch.stack([F.cross_entropy(logits[:, b].reshape(-1, A), targets[:, b].reshape(-1).long(), ignore_index=-100, reduction='mean')
                       for b in range(logits.shape[1])])
    w = block_weights.to(nll.device).float(); w_sum = w.sum()
    return (nll * w).sum() / w_sum if w_sum > 0 else nll.mean()


def distillation_nll(mu, logvar, z_target):
    """Distillation term G [gaussian_nll_point]: Gaussian NLL of the step-1 embedding under the encoder posterior (constant dropped).

    Args:
        mu, logvar (torch.Tensor): posterior (batch, z_dim).
        z_target (torch.Tensor): step-1 lookup embeddings (batch, z_dim).
    """
    var = logvar.exp()
    return 0.5 * (((z_target - mu) ** 2) / (var + 1e-8) + logvar).sum(-1).mean()


def step2_loss(lmbd, mu, logvar, z_target, policy_loss):
    """Step-2 objective [step_two_loss]: lmbd * G + (1 - lmbd) * choice NLL (Methods, step 2)."""
    return lmbd * distillation_nll(mu, logvar, z_target) + (1 - lmbd) * policy_loss


def kl_bernoulli(p_true, p_pred):
    """Mean KL divergence between Bernoulli choice probabilities [compute_kl_divergence_bernoulli] (legacy step 1 only)."""
    eps = 1e-10
    return (p_true * ((p_true + eps) / (p_pred + eps)).log() + (1 - p_true) * ((1 - p_true + eps) / (1 - p_pred + eps)).log()).mean().item()


def _clone(model): return {k: v.detach().clone() for k, v in model.state_dict().items()}


def train_step1(model, ids, X, y, epochs, lr=1e-3, weight_decay=1e-4):
    """Step 1 [train_latentrnn_noblocks_palminteri]: lookup embeddings and CPRNN trained jointly on the choice cross-entropy.

    Used by every inner-CV / human-data run. Selection: the epoch with the lowest training loss; the loss of an epoch is computed before its
    update and the state kept is the one after it (first epoch on ties). (The original also supports a validation set; no published run had one.)

    Args:
        model (Step1Model): model to train in place.
        ids (torch.Tensor): participant indices (batch,).
        X (torch.Tensor): inputs (batch, trial, in_dim) or (batch, block, trial, in_dim).
        y (torch.Tensor): choices (batch, [block,] trial), -100 = padding.
        epochs (int): number of epochs.
    Returns:
        tuple: per-epoch training losses (list of float) and the selected epoch (int); the model holds the selected state.
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses, best, best_epoch, best_state = [], float('inf'), None, None
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        logits, _ = model(ids, X)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1).long(), reduction='mean')
        loss.backward(); opt.step(); losses.append(loss.item())
        if losses[-1] < best: best, best_epoch, best_state = losses[-1], ep, _clone(model)
    model.load_state_dict(best_state); model.eval()
    return losses, best_epoch


def train_step1_legacy(model, ids, X, y, ids_test, X_test, y_test, p_train, p_test, epochs, lr=1e-3, weight_decay=1e-4):
    """Legacy step 1 [train_latentrnn_noblocks] of the published synthetic full-cohort ("canonical") models (Fig. 2c-e).

    Selects on ground truth. Same optimisation as train_step1, but the state restored at the end is the one stored last by either rule:
      (a) the KL divergence between the generative policy's p(arm 0) of the training agents (p_train) and the model's (logits of the epoch,
          before its update) reaches a new minimum -> store the post-update state;
      (b) the choice accuracy on the separately simulated test agents (post-update forward pass; test agent i is decoded with the TRAINING
          embedding z_i, since ids_test index the training table) exceeds its running maximum -> store the post-update state.
    The original additionally logged RSA correlations with the true parameters to wandb (no influence on training; dropped here).

    Args:
        model (Step1Model): model to train in place.
        ids, ids_test (torch.Tensor): participant indices (batch,), (batch_test,).
        X, X_test (torch.Tensor): inputs (batch, trial, in_dim), (batch_test, trial, in_dim).
        y, y_test (torch.Tensor): choices (batch, trial), (batch_test, trial).
        p_train, p_test (torch.Tensor): generative probability of arm 0 (batch, trial), (batch_test, trial).
        epochs (int): number of epochs.
    Returns:
        tuple: training losses (list of float) and the epoch whose state is restored (int).
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses, best_kl, best_acc, best_state, restored = [], float('inf'), 0, None, None
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        logits, _ = model(ids, X)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='mean')
        loss.backward(); opt.step(); losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            kl = kl_bernoulli(p_train, F.softmax(logits, dim=-1)[:, :, 0])
            if kl < best_kl: best_kl, best_state, restored = kl, _clone(model), ep
            acc_test = (model(ids_test, X_test)[0].reshape(-1, logits.size(-1)).argmax(dim=-1) == y_test.reshape(-1).long()).float().mean().item()
        if acc_test > best_acc: best_acc, best_state, restored = acc_test, _clone(model), ep
    model.load_state_dict(best_state); model.eval()
    return losses, restored


@torch.no_grad()
def step1_specificity(model, ids, X, y, z, seed, n_mismatch=50):
    """Step-1 specificity: mean NLL with mismatched embeddings (n_mismatch derangements) minus NLL with the own embedding (diagnostic only).

    Args:
        model (Step1Model): trained step-1 model.
        ids (torch.Tensor): participant indices (batch,).
        X (torch.Tensor): inputs (batch, [block,] trial, in_dim).
        y (torch.Tensor): choices (batch, [block,] trial), -100 = padding.
        z (torch.Tensor): lookup embeddings (batch, z_dim).
        seed (int): seed of the permutation generator.
    Returns:
        tuple: specificity, matched NLL, mismatched NLL (floats).
    """
    model.eval(); A = model.decoder.lin.out_features
    mask = (y.reshape(-1) >= 0).float(); denom = mask.sum().clamp(min=1); target = y.reshape(-1).clamp(min=0).long().unsqueeze(-1)
    nll = lambda logits: float(-(torch.log_softmax(logits.reshape(-1, A), dim=-1).gather(-1, target).squeeze(-1) * mask).sum() / denom)
    matched = nll(model(ids, X)[0])
    rng, n, mis = np.random.default_rng(seed), z.shape[0], []
    for _ in range(n_mismatch):
        perm = rng.permutation(n); same = perm == np.arange(n)
        while same.any(): perm[same] = (perm[same] + 1) % n; same = perm == np.arange(n)
        z_mis = z[torch.as_tensor(perm, device=z.device, dtype=torch.long)]
        if X.dim() == 4: logits = torch.stack([model.decoder(model.append_task(X[:, b], b), z_mis)[0] for b in range(X.size(1))], dim=1)
        else: logits = model.decoder(model.append_task(X, 0), z_mis)[0]
        mis.append(nll(logits))
    mismatched = float(np.mean(mis))
    return mismatched - matched, matched, mismatched


def _save(state, d, ep): torch.save(state, os.path.join(d, f"epoch{ep:04d}.pt"))


def train_step2(model, xenc, blocks, y, z_target, epochs, lmbd, block_weights=None, val=None, lr=1e-3,
                checkpoint_dir=None, loss_dir=None, save_first=False):
    """Step 2 [train_latentrnn_IDRNN_palminteri]: train the IDRNN encoder against the frozen step-1 CPRNN.

    Every epoch draws a prefix length L ~ U{5, ..., T} (numpy global RNG) and trains on the first L trials of every block, so that the encoder
    meets the partial histories it sees in the causal evaluation. Adam without weight decay. The model keeps its last-epoch state.

    Args:
        model (DIVA): model with frozen decoder (requires_grad False) to train in place.
        xenc, blocks (torch.Tensor): encoder / CPRNN inputs (batch, block, trial, in_dim).
        y (torch.Tensor): choices (batch, block, trial), -100 = padding.
        z_target (torch.Tensor): step-1 lookup embeddings (batch, z_dim).
        epochs (int): number of epochs.
        lmbd (float): weight of the distillation term.
        block_weights (torch.Tensor, optional): (block,), see policy_nll.
        val (tuple, optional): (xenc, blocks, y, z_target) of held-out participants, scored after every update on the same prefix.
        checkpoint_dir, loss_dir (str, optional): save state / training loss every 100 epochs (and after epoch 1 if save_first, as the legacy
            synthetic trainer did).
    Returns:
        dict: 'train_loss' (epochs,), and with val: 'val_loss' (objective), 'val_nll' (flat choice NLL), 'val_z_std' (std of mu over participants,
        averaged over z dims), each (epochs,).
    """
    opt = torch.optim.Adam(model.parameters(), lr)
    out = {k: [] for k in (["train_loss", "val_loss", "val_nll", "val_z_std"] if val is not None else ["train_loss"])}
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        L = np.random.randint(5, blocks.size(2) + 1)
        logits, mu, lv = model(xenc[:, :, :L, :], blocks[:, :, :L, :])
        loss = step2_loss(lmbd, mu, lv, z_target, policy_nll(logits, y[:, :, :L], block_weights))
        loss.backward(); opt.step(); out["train_loss"].append(loss.item())
        if val is not None:
            xv, bv, yv, zv = val; model.eval()
            with torch.no_grad():
                vl, vmu, vlv = model(xv[:, :, :L, :], bv[:, :, :L, :])
                out["val_loss"].append(step2_loss(lmbd, vmu, vlv, zv, policy_nll(vl, yv[:, :, :L], block_weights)).item())
                out["val_nll"].append(F.cross_entropy(vl.reshape(-1, vl.shape[-1]), yv[:, :, :L].reshape(-1).long(), reduction='mean').item())
                out["val_z_std"].append(vmu.std(dim=0).mean().item())
        if ep % 100 == 0 or (save_first and ep == 1):
            if checkpoint_dir is not None: _save(model.state_dict(), checkpoint_dir, ep)
            if loss_dir is not None: np.save(os.path.join(loss_dir, f"epoch_{ep:04d}.npy"), np.array(loss.item()))
    model.eval()
    return {k: np.array(v) for k, v in out.items()}


def inner_cv_step2(make_model, xenc, blocks, y, z_target, epochs, lmbd, block_weights=None, n_splits=3):
    """Inner K-fold CV of step 2 [train_latentrnn_IDRNN_palminteri_CV]: selects the number of step-2 epochs.

    Folds: KFold(shuffle=True) driven by numpy's global RNG (no random_state, as published). Step 1 itself was trained on all participants of
    the outer training set, so the inner validation participants contributed to the frozen CPRNN and to their own distillation targets.

    Args:
        make_model (callable): returns a fresh DIVA model with frozen decoder.
        xenc, blocks, y, z_target, epochs, lmbd, block_weights: as train_step2.
    Returns:
        dict: 'selected_epoch' (argmin of the fold-mean validation objective, 1-based) and the fold-mean curves 'val_loss', 'val_nll', 'val_z_std'.
    """
    curves = [train_step2(make_model(), xenc[tr], blocks[tr], y[tr], z_target[tr], epochs, lmbd, block_weights,
                          val=(xenc[te], blocks[te], y[te], z_target[te]))
              for tr, te in KFold(n_splits=n_splits, shuffle=True).split(np.arange(xenc.shape[0]))]
    mean = {k: np.stack([c[k] for c in curves]).mean(axis=0) for k in ("val_loss", "val_nll", "val_z_std")}
    return {"selected_epoch": int(np.argmin(mean["val_loss"]) + 1), **mean}


def train_step2_5(model, xenc, blocks, y, epochs, lr=5e-4, weight_decay=1e-4, block_weights=None):
    """Step 2.5 [train_idrnn_step2_5]: brief joint fine-tune of encoder and CPRNN with the causal per-trial posterior mean as z.

    Unfreezes all parameters and sets return_per_timestep for the duration (reset afterwards). Published only for Dezfouli fold 2 (400 epochs).

    Args:
        model (DIVA): step-2 trained model, modified in place.
        xenc, blocks (torch.Tensor): (batch, block, trial, in_dim).
        y (torch.Tensor): (batch, block, trial).
        epochs (int): number of epochs.
    Returns:
        np.ndarray: training NLL per epoch (epochs,).
    """
    model.return_per_timestep = True
    for p in model.parameters(): p.requires_grad = True
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay); losses = []
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        nll = policy_nll(model(xenc, blocks)[0], y, block_weights)
        nll.backward(); opt.step(); losses.append(float(nll))
    model.return_per_timestep = False; model.eval()
    return np.array(losses)


def train_rnn(model, X, y, epochs, val=None, lr=1e-3, weight_decay=1e-4, checkpoint_dir=None, loss_dir=None, save_first=False):
    """RNN baseline [train_ablated_noblocks_palminteri; train_ablated_noblocks]: choice cross-entropy, Adam with weight decay 1e-4.

    The model keeps its last-epoch state (the final fit after the inner CV; the legacy synthetic trainer also saved per-epoch checkpoints from
    which the last one is read).

    Args:
        model (RNN): model to train in place.
        X (torch.Tensor): inputs (batch, [block,] trial, in_dim).
        y (torch.Tensor): choices (batch, [block,] trial), -100 = padding.
        epochs (int): number of epochs.
        val (tuple, optional): (X, y) of held-out participants, scored after every update.
        checkpoint_dir, loss_dir, save_first: as train_step2.
    Returns:
        dict: 'train_loss' (epochs,) and with val 'val_loss' (epochs,).
    """
    opt = torch.optim.Adam(model.parameters(), lr, weight_decay=weight_decay)
    out = {k: [] for k in (["train_loss", "val_loss"] if val is not None else ["train_loss"])}
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        logits = model(X)[0]
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1).long())
        loss.backward(); opt.step(); out["train_loss"].append(loss.item())
        if val is not None:
            model.eval()
            with torch.no_grad():
                vl = model(val[0])[0]; out["val_loss"].append(F.cross_entropy(vl.view(-1, vl.size(-1)), val[1].reshape(-1).long()).item())
        if ep % 100 == 0 or (save_first and ep == 1):
            if checkpoint_dir is not None: _save(model.state_dict(), checkpoint_dir, ep)
            if loss_dir is not None: np.save(os.path.join(loss_dir, f"epoch_{ep:04d}.npy"), np.array(loss.item()))
    model.eval()
    return {k: np.array(v) for k, v in out.items()}


def inner_cv_rnn(make_model, X, y, epochs, n_splits=3):
    """Inner K-fold CV of the RNN [train_ablated_noblocks_palminteri_CV]: KFold(shuffle=True, numpy global RNG) over participants.

    Returns:
        dict: 'selected_epoch' (argmin of the fold-mean validation NLL, 1-based) and 'val_loss' (epochs,).
    """
    curves = [train_rnn(make_model(), X[tr], y[tr], epochs, val=(X[te], y[te]))["val_loss"]
              for tr, te in KFold(n_splits=n_splits, shuffle=True).split(np.arange(X.shape[0]))]
    mean = np.stack(curves).mean(axis=0)
    return {"selected_epoch": int(np.argmin(mean) + 1), "val_loss": mean}
