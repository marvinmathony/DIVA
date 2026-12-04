"""Held-out likelihoods of the Dezfouli et al. data (Fig. 3a): results/dezfouli/heldout_nll/{per_participant_nll.csv, diva_tau_sweep.csv}.

DIVA / CPRNN: the tau-sweep evaluations of the per-fold d_z = 8 pack_padding models (experiments/evaluate.py heldout --taus, 10 seeds per
fold) are averaged over seeds per participant and tau (diva_tau_sweep.csv); tau* of each outer fold is chosen leave-one-fold-out
(diva.evaluate.lofo_tau) and DIVA = seed mean at tau*, CPRNN = seed mean of the z = 0 read-out. RNN: NLL of each of the 30 per-fold RNN seeds
on the fold's test participants (diva.evaluate.rnn_nll on the inner-CV-selected checkpoint), averaged over seeds. Cognitive models: the
held-out CSVs of experiments/dezfouli/fit_cognitive.py.

Inputs:  runs/eval/dezfouli/heldout/fold{F}_seed{S}.csv, runs/dezfouli/heldout/rnn/fold{F}/seed_{S}, runs/dezfouli/cognitive/fold{F}/*.csv,
         data/processed/dezfouli/fold{F}/{xin,c,df}_test.
Compute: CPU, under a minute (90 RNN forward passes; float32, the published RNN column is reproduced to 1.2e-7, an H100 GPU to 2e-5).
Usage:   python analysis/dezfouli/heldout_nll.py [--out results/dezfouli/heldout_nll] [--device cpu]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch

from diva.evaluate import lofo_tau, load_run, rnn_nll
from diva.paths import DATA, RESULTS, RUNS
from diva.selection.config import FINAL_SEEDS

__all__ = ["tau_sweep", "diva_columns", "rnn_column", "cognitive_columns", "main"]

COG = dict(nll_simplified_cp="simplified_cp", nll_simplified_hier="simplified_hier", nll_best_cp="best_cp", nll_best_hier="best_hier")

def read_eval(pattern):
    """All evaluation CSVs matching pattern (columns subid, fold, seed, tau, diva, cprnn, rnn, nvalid) in one table."""
    return pd.concat([pd.read_csv(p) for p in sorted(Path(RUNS).glob(pattern))], ignore_index=True)

def tau_sweep(ev):
    """Seed-averaged NLL per participant, fold and tau.

    Args:
        ev (pd.DataFrame): evaluation rows (participant x seed x tau).

    Returns:
        pd.DataFrame: subid, fold, tau, nll_diva, nll_cprnn, n_seeds.
    """
    return ev.groupby(["subid", "fold", "tau"]).agg(nll_diva=("diva", "mean"), nll_cprnn=("cprnn", "mean"), n_seeds=("seed", "nunique")).reset_index()

def diva_columns(ev):
    """DIVA at the leave-one-fold-out tau* and the CPRNN, seed means per participant.

    Args:
        ev (pd.DataFrame): evaluation rows (participant x seed x tau).

    Returns:
        tuple: pd.DataFrame (subid, nll_cprnn, nll_diva) and {fold: tau*}.
    """
    tau = {k[0]: v for k, v in lofo_tau(ev.rename(columns=dict(diva="nll")), []).items()}
    sel = ev[np.isclose(ev.tau, ev.fold.map(tau))]
    return pd.DataFrame(dict(nll_cprnn=ev[ev.tau == 1.0].groupby("subid").cprnn.mean(), nll_diva=sel.groupby("subid").diva.mean())).reset_index(), tau

def rnn_column(seeds=FINAL_SEEDS, device="cpu"):
    """Per-fold RNN NLL per test participant, averaged over seeds (float32 as computed)."""
    out = []
    for F in range(3):
        d = DATA / "processed" / "dezfouli" / f"fold{F}"
        X, y = (torch.from_numpy(np.load(d / f"{n}_test.npy")).float().to(device) for n in ("xin", "c"))
        nll = np.mean(np.stack([rnn_nll(load_run(RUNS / "dezfouli" / "heldout" / "rnn" / f"fold{F}" / f"seed_{s}", "rnn", device=device), X, y)[0] for s in seeds]), axis=0)
        out.append(pd.DataFrame(dict(subid=pd.read_csv(d / "df_test.csv").subid, nll_rnn=nll.astype(float))))
    return pd.concat(out)

def cognitive_columns():
    """Held-out NLL per trial of the four cognitive models (outer-fold test participants)."""
    cols = [pd.concat([pd.read_csv(RUNS / "dezfouli" / "cognitive" / f"fold{F}" / f"{name}.csv") for F in range(3)])
            .set_index("subid").normalized_likelihood.rename(col) for col, name in COG.items()]
    return pd.concat(cols, axis=1).reset_index()

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--out", default=str(RESULTS / "dezfouli" / "heldout_nll"))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    ev = read_eval("eval/dezfouli/heldout/fold*_seed*.csv")
    tau_sweep(ev).to_csv(out / "diva_tau_sweep.csv", index=False)
    diag = pd.read_csv(DATA / "processed" / "dezfouli_all101_fix" / "df_train.csv")
    t = diag.merge(cognitive_columns(), on="subid").merge(rnn_column(device=a.device), on="subid").merge(diva_columns(ev)[0], on="subid")
    t.to_csv(out / "per_participant_nll.csv", index=False)

if __name__ == "__main__":
    main()
