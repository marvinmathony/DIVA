"""Held-out test NLL for ONE arm of the matched-HP, selection-free (no inner CV)
control experiment.

Uses exactly the estimator panel a uses (compute_rnn_likelihoods_torch +
test_latentrnn_secondstep_causal_posterior_weighting):
  --arch idrnn   → causal posterior, N importance samples, id_case=True.
                   Also writes the CP-RNN column (same decoder, z-samples = 0)
                   since it comes free from the same model.
  --arch vanilla → plain forward pass.
Both report per-subject PER-TRIAL NLL (the "normalized_likelihood" column, which
despite its name holds per-trial NLL — see compute_rnn_likelihoods_torch).

Works for dezfouli / thalmann (4-D block data, optional task embedding) and
synthetic (3-D data).

Usage:
  python eval_matched_pair_heldout.py --run_dir RUN --arch idrnn \
      --data data_dezfouli --fold 0 --out OUT.csv [--N 200]
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, ".")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
from modelsandtraining import (IDRNN, Decoder, LatentRNN_secondstep, AblatedRNN,
    test_latentrnn_secondstep_causal_posterior_weighting as TESTFN,
    compute_rnn_likelihoods_torch)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _ckpt(rd, cfg):
    """The trained checkpoint.  --no_inner_cv writes cv_selected_epoch = --epochs,
    so this resolves to the final-epoch weights."""
    cdir = f"{rd}/checkpoints"
    ep = cfg.get("cv_selected_epoch")
    if ep and os.path.exists(f"{cdir}/epoch{ep:04d}.pt"):
        return f"{cdir}/epoch{ep:04d}.pt"
    av = sorted(f for f in os.listdir(cdir)
                if f.startswith("epoch") and f.endswith(".pt") and "pre_step25" not in f)
    if not av:
        raise FileNotFoundError(f"no checkpoint in {cdir}")
    return f"{cdir}/{av[-1]}"


def _load(rd, kind, tid, block_structure):
    cfg = json.load(open(f"{rd}/config.json")); mc = cfg["model_config"]
    if kind == "idrnn":
        enc = IDRNN(in_dim=mc["enc_in_dim"], z_dim=mc["z_dim"], hid=mc["enc_hidden"],
                    n_tasks=mc.get("n_tasks"), task_emb_dim=mc.get("task_emb_dim", 0),
                    continuous_encoder=mc.get("continuous_encoder", False))
        dec = Decoder(in_dim=mc["dec_in_dim"], z_dim=mc["z_dim"], hid=mc["hidden"], A=mc["A"])
        m = LatentRNN_secondstep(encoder=enc, hid=mc["hidden"], z_dim=mc["z_dim"],
                                 in_dim=mc["dec_in_dim"], A=mc["A"], decoder=dec,
                                 n_tasks=mc.get("n_tasks"), task_emb_dim=mc.get("task_emb_dim", 0),
                                 reinit_decoder_per_block=mc.get("reinit_decoder_per_block", False)
                                 ).to(DEV)
    else:
        m = AblatedRNN(hid=mc["hidden"], in_dim=mc["dec_in_dim"], A=mc["A"],
                       block_structure=block_structure,
                       n_tasks=mc.get("n_tasks"), task_emb_dim=mc.get("task_emb_dim", 0)).to(DEV)
    sd = torch.load(_ckpt(rd, cfg), map_location=DEV)
    if isinstance(sd, dict) and "model_state" in sd:
        sd = sd["model_state"]
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing:
        print(f"[warn] missing keys when loading {rd}: {list(missing)[:6]}")
    if tid is not None:
        m.set_task_ids(tid)
    m.eval()
    return m, cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--arch", required=True, choices=["idrnn", "vanilla"])
    ap.add_argument("--data", required=True, help="dataset root, e.g. data_dezfouli")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--N", type=int, default=200,
                    help="importance samples for the IDRNN causal posterior")
    ap.add_argument("--n_subj", type=int, default=-1,
                    help="evaluate only the first n held-out subjects (smoke tests only)")
    ap.add_argument("--split", default="test", choices=["test", "train"],
                    help="which split of the fold to score.  'test' (default) is the "
                         "held-out evaluation panel a reports.  'train' scores the "
                         "TRAINING subjects with the IDENTICAL estimator (same causal "
                         "posterior + marginalisation for IDRNN) — an in-sample "
                         "reference used to decompose the train->test degradation "
                         "while holding the estimator and the z source fixed.")
    a = ap.parse_args()

    fold_dir = f"{a.data}/fold{a.fold}"
    # Task IDs (thalmann only); absent for dezfouli / synthetic.
    tid = None
    for p in (f"{a.data}/task_ids_per_block.npy", f"{fold_dir}/task_ids_per_block.npy"):
        if os.path.exists(p):
            tid = torch.from_numpy(np.load(p)).long().to(DEV)
            break

    S = a.split                      # "test" (held-out, default) or "train" (in-sample ref)
    xin = torch.from_numpy(np.load(f"{fold_dir}/xin_{S}.npy", allow_pickle=True)).float().to(DEV)
    c_t = torch.from_numpy(np.load(f"{fold_dir}/c_{S}.npy", allow_pickle=True)).float().to(DEV)
    B = xin.shape[0]

    # Subject labels, so rows can be joined against the published panel-a CSVs.
    sub = np.arange(B)
    p_df = f"{fold_dir}/df_{S}.csv"
    if os.path.exists(p_df):
        df_test = pd.read_csv(p_df)
        col = next((c for c in ("subid", "session", "sub_across_groups", "ID")
                    if c in df_test.columns), None)
        if col is not None:
            u = df_test[col].unique()
            if len(u) == B:
                sub = u
            else:
                print(f"[warn] {col} has {len(u)} unique ids vs {B} test rows — using indices")

    if a.n_subj > 0:
        xin, c_t, sub, B = xin[:a.n_subj], c_t[:a.n_subj], sub[:a.n_subj], min(a.n_subj, B)
        print(f"[smoke] restricted to first {B} held-out subjects")

    block_structure = (xin.dim() == 4)
    m, cfg = _load(a.run_dir, a.arch, tid, block_structure)

    out = {"subid": sub, "fold": a.fold, "arch": a.arch, "split": S,
           "run_dir": a.run_dir, "seed": cfg.get("seed"),
           "hidden": cfg.get("hidden"), "z": cfg.get("z_dim"),
           "epochs": cfg.get("epochs"), "trained_epoch": cfg.get("cv_selected_epoch"),
           "no_inner_cv": cfg.get("no_inner_cv", False),
           "block_weight_mode": cfg.get("block_weight_mode")}

    if a.arch == "idrnn":
        d_id, *_ = compute_rnn_likelihoods_torch(TESTFN, m, xin, c_t, xin,
                                                 latent=True, N=a.N, id=True)
        d_cp, *_ = compute_rnn_likelihoods_torch(TESTFN, m, xin, c_t, xin,
                                                 latent=True, N=a.N, id=False)
        out["nll"] = d_id["normalized_likelihood"].values
        out["nll_cp_rnn"] = d_cp["normalized_likelihood"].values
    else:
        d_v, *_ = compute_rnn_likelihoods_torch(TESTFN, m, xin, c_t, xin,
                                               latent=False, N=a.N, id=False)
        out["nll"] = d_v["normalized_likelihood"].values
        out["nll_cp_rnn"] = np.nan

    out["nvalid"] = (c_t >= 0).reshape(B, -1).sum(dim=1).cpu().numpy().astype(int)
    df = pd.DataFrame(out)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    msg = (f"saved {a.out}\n  {a.arch} [{S}]: per-trial NLL = {df.nll.mean():.4f} "
           f"(n={B} subjects, {df.nvalid.sum()} scored trials)")
    if a.arch == "idrnn":
        msg += f"\n  CP-RNN (z=0): {df.nll_cp_rnn.mean():.4f}"
    print(msg)
