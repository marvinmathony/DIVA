"""Held-out evaluation of trained runs.

heldout   DIVA (causal posterior-weighted marginal likelihood, N draws), its CPRNN (z = 0) and optionally the RNN on the test participants of
          --data_dir. Without --taus: one row per participant (subid, fold, seed, diva, cprnn, rnn, nvalid).
          With --taus (e.g. 0,0.1,0.2,0.35,0.5,0.7,1): one row per participant and posterior temperature (subid, fold, seed, tau, diva, cprnn, rnn,
          nvalid), every pass seeded with 0; tau* is then chosen leave-one-fold-out
          (diva.evaluate.lofo_tau). --horizon_first_free scores only the first free choice of horizon blocks (task id >= --horizon_tid_min).
synthetic_fold  every seed_* run of one outer fold of the synthetic per-fold models: per seed
          rnn_results{latentmodel|vanilla}.csv (session, normalized_likelihood = NLL per trial, model), for DIVA also
          rnn_results_common_process.csv (CPRNN), and latents_tensor{latentmodel|vanilla}[_traindata].pt (causal posterior means / RNN hidden states;
          training participants first, as the original). Torch is seeded with --rng_seed once per seed (the original was unseeded).
NLL columns are per real (scored) trial. Data directories: see experiments/train.py.

Examples (run layout: experiments/README.md):
  python experiments/evaluate.py heldout --diva_run runs/dezfouli/heldout_z8_packed/diva/fold0/seed_200 --data_dir data/processed/dezfouli/fold0 \
      --fold 0 --seed 200 --taus 0,0.1,0.2,0.35,0.5,0.7,1 --out runs/eval/dezfouli/heldout/fold0_seed200.csv
  python experiments/evaluate.py synthetic_fold --kind diva --runs_root runs/synthetic/dataset100/heldout_z1/diva/fold0 \
      --data_dir data/processed/dataset100/fold0 --out runs/eval/synthetic/dataset100/heldout/fold0/diva
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diva.evaluate import N_DRAWS, diva_nll, rnn_nll, eval_tempered, load_run

__all__ = ["parser", "main"]


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="mode", required=True)
    h = sp.add_parser("heldout")
    h.add_argument("--diva_run", required=True); h.add_argument("--rnn_run", default=None); h.add_argument("--data_dir", required=True)
    h.add_argument("--fold", type=int, default=0); h.add_argument("--seed", type=int, default=0, help="seed label of the evaluated runs (output column)")
    h.add_argument("--out", required=True); h.add_argument("--N", type=int, default=N_DRAWS); h.add_argument("--taus", default=None)
    h.add_argument("--horizon_first_free", action="store_true"); h.add_argument("--horizon_tid_min", type=int, default=2)
    h.add_argument("--rng_seed", type=int, default=0)
    s = sp.add_parser("synthetic_fold")
    s.add_argument("--runs_root", required=True); s.add_argument("--kind", choices=["diva", "rnn"], required=True); s.add_argument("--data_dir", required=True)
    s.add_argument("--out", required=True); s.add_argument("--N", type=int, default=N_DRAWS); s.add_argument("--rng_seed", type=int, default=0)
    for p in (h, s): p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap


def _arr(d, name, dev): return torch.from_numpy(np.load(os.path.join(d, f"{name}.npy"), allow_pickle=True)).float().to(dev)


def heldout(a, dev):
    tid_p = os.path.join(a.data_dir, "task_ids_per_block.npy")
    tid = torch.from_numpy(np.load(tid_p)).long().to(dev) if os.path.exists(tid_p) else None
    X, y = _arr(a.data_dir, "xin_test", dev), _arr(a.data_dir, "c_test", dev)
    df = os.path.join(a.data_dir, "df_test.csv")
    sub = pd.read_csv(df)["subid"].values if os.path.exists(df) and "subid" in pd.read_csv(df, nrows=0).columns else np.arange(X.shape[0])
    if a.horizon_first_free:
        hz = torch.as_tensor(np.where((tid >= a.horizon_tid_min).cpu().numpy())[0], device=dev)
        y[:, hz, :4] = -100.0; y[:, hz, 5:] = -100.0
    nvalid = (y >= 0).reshape(y.shape[0], -1).sum(1).cpu().numpy().astype(int)
    m = load_run(a.diva_run, "diva", task_ids=tid, device=dev)
    rnn = rnn_nll(load_run(a.rnn_run, "rnn", task_ids=tid, device=dev), X, y)[0] if a.rnn_run else np.full(len(sub), np.nan)
    base = dict(subid=sub, fold=a.fold, seed=a.seed)
    if a.taus is None:
        torch.manual_seed(a.rng_seed); d = diva_nll(m, X, y, N=a.N)[0]; c = diva_nll(m, X, y, N=a.N, id_case=False)[0]
        out = pd.DataFrame({**base, "diva": d, "cprnn": c, "rnn": rnn, "nvalid": nvalid})
    else:
        res, c = eval_tempered(m, X, y, [float(t) for t in a.taus.split(",")], N=a.N)
        out = pd.concat([pd.DataFrame({**base, "tau": tau, "diva": v, "cprnn": c, "rnn": rnn, "nvalid": nvalid}) for tau, v in res.items()], ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); out.to_csv(a.out, index=False)


def synthetic_fold(a, dev):
    X, y, Xtr, ytr = _arr(a.data_dir, "xin_test", dev), _arr(a.data_dir, "c_test", dev), _arr(a.data_dir, "xin_train", dev), _arr(a.data_dir, "c_train", dev)
    tag = "latentmodel" if a.kind == "diva" else "vanilla"
    for sd in sorted(p for p in Path(a.runs_root).iterdir() if p.name.startswith("seed_") and (p / "config.json").exists()):
        od = Path(a.out) / sd.name; od.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.rng_seed)
        if a.kind == "diva":
            m = load_run(sd, "diva", device=dev)
            mu_tr = diva_nll(m, Xtr, ytr, N=a.N)[1]; nll, mu = diva_nll(m, X, y, N=a.N); cp = diva_nll(m, X, y, N=a.N, id_case=False)[0]
            pd.DataFrame(dict(session=np.arange(len(cp)), normalized_likelihood=cp, model="common_process_RNN")).to_csv(od / "rnn_results_common_process.csv", index=False)
            name = "IDRNN"
        else:
            m = load_run(sd, "rnn", device=dev); nll, mu = rnn_nll(m, X, y); mu_tr = rnn_nll(m, Xtr, ytr)[1]; name = "vanillaRNN"
        pd.DataFrame(dict(session=np.arange(len(nll)), normalized_likelihood=nll, model=name)).to_csv(od / f"rnn_results{tag}.csv", index=False)
        torch.save(mu.cpu(), od / f"latents_tensor{tag}.pt"); torch.save(mu_tr.cpu(), od / f"latents_tensor{tag}_traindata.pt")


def main(argv=None):
    a = parser().parse_args(argv); dev = torch.device(a.device)
    heldout(a, dev) if a.mode == "heldout" else synthetic_fold(a, dev)


if __name__ == "__main__":
    main()
