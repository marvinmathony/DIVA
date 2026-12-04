"""Posterior-tempering sweep of the per-fold DIVA models (Methods: tau = 1 in 23 of 30 folds) -> results/synthetic/tempering/tau_sweep_nll.csv.

Aggregates the held-out NLL of `experiments/evaluate.py heldout --taus 0,0.1,0.2,0.35,0.5,0.7,1` (seeds 200, 300, 400 of every outer fold) to
the mean NLL per trial over the fold's held-out agents. The leave-one-fold-out choice of tau and its effect are computed from this file in
tables/stats/fig2.py.

Inputs: RUNS/eval/synthetic/dataset{D}/heldout_tau/fold{F}_seed{S}.csv (columns subid, fold, seed, tau, diva, ...). Columns of the output: dataset, fold, seed,
tau, n_agents, nll. Compute: seconds (the sweep itself: 90 GPU evaluations, see experiments/synthetic/README.md).

Usage: python analysis/synthetic/tempering.py [--runs RUNS] [--out results/synthetic/tempering/tau_sweep_nll.csv]
"""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd

from diva.data.synthetic import DATASETS_POP
from diva.paths import RESULTS, RUNS

__all__ = ["sweep"]


def sweep(runs, datasets):
    """Mean held-out NLL per (dataset, fold, seed, tau)."""
    t = pd.concat([pd.read_csv(p, float_precision="round_trip").assign(dataset=D) for D in datasets
                   for p in sorted((Path(runs) / "eval" / "synthetic" / f"dataset{D}" / "heldout_tau").glob("fold*_seed*.csv"))])
    return t.groupby(["dataset", "fold", "seed", "tau"]).agg(n_agents=("diva", "size"), nll=("diva", "mean")).reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(RUNS)); ap.add_argument("--datasets", type=int, nargs="+", default=DATASETS_POP)
    ap.add_argument("--out", default=str(RESULTS / "synthetic/tempering/tau_sweep_nll.csv")); a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); sweep(a.runs, a.datasets).to_csv(a.out, index=False)
