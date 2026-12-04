"""Held-out NLL per agent of every model of Fig. 2a -> results/synthetic/heldout_nll/per_agent_nll.csv.

Inputs (layout of experiments/synthetic/README.md):
  RUNS/eval/synthetic/dataset{D}/heldout/fold{F}/{diva,rnn}/seed_*/rnn_results{latentmodel,vanilla}.csv DIVA (causal marginal, N = 200) and RNN NLL per trial
      (experiments/evaluate.py synthetic_fold)
  RUNS/synthetic/dataset{D}/heldout_z1/diva/fold{F}/seed_*                                         per-fold DIVA runs: their CPRNN (z = 0) is scored here
  RUNS/synthetic/cognitive/ds{D}_fold{F}.csv                                             cognitive models (experiments/synthetic/fit_cognitive.py)
  data/processed/dataset{D}/{true_parameter_values.csv, fold{F}/{xin,c}_test.npy}
Output columns: dataset, fold, agent, alpha, simplified_CP, simplified_hier, best_CP, best_hier, true_model, CPRNN, DIVA, RNN (NLL summed over the
200 trials; DIVA, RNN, CPRNN averaged over the fold's 30 seeds). Compute: CPU, about 2 min (30 folds x 30 CPRNN forward passes).

Usage: python analysis/synthetic/heldout_nll.py [--runs RUNS] [--out results/synthetic/heldout_nll/per_agent_nll.csv]
"""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import numpy as np, pandas as pd, torch, torch.nn.functional as F

from diva.data.synthetic import DATASETS_POP
from diva.evaluate import load_run
from diva.paths import DATA, RESULTS, RUNS

__all__ = ["cprnn_nll", "seed_mean", "per_agent"]

COG = {"simplified CP": "simplified_CP", "simplified hier.": "simplified_hier", "best CP": "best_CP", "best hier.": "best_hier", "true model": "true_model"}
T = 200


@torch.no_grad()
def cprnn_nll(run_dir, X, y):
    """Summed NLL of DIVA's CPRNN with z = 0, one pass over the whole sequence [compute_cp_rnn_nll_nestedcv.cp_nll_for_fold].

    Args:
        run_dir (str): DIVA run directory (evaluated at its cv_selected_epoch).
        X (torch.Tensor): inputs (agent, trial, 4).
        y (torch.Tensor): choices (agent, trial).
    Returns:
        np.ndarray: summed NLL per agent (agent,), float32.
    """
    m = load_run(run_dir, "diva")
    logp = F.log_softmax(m.decoder(X, torch.zeros(X.shape[0], m.decoder.z2h0.in_features))[0], dim=-1).gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return -(logp * (y >= 0).float()).sum(1).numpy()


def seed_mean(eval_dir, name):
    """Per-trial NLL averaged over the seeds of one fold (rnn_results{name}.csv of every seed_* directory), indexed by test position."""
    v = pd.concat([pd.read_csv(p / f"rnn_results{name}.csv") for p in sorted(Path(eval_dir).glob("seed_*"))])
    return v.groupby("session").normalized_likelihood.mean().values


def per_agent(D, F, runs, data):
    """One row per held-out agent of dataset D, outer fold F (see module docstring)."""
    fd = Path(data) / f"dataset{D}" / f"fold{F}"
    cog = pd.read_csv(Path(runs) / "synthetic" / "cognitive" / f"ds{D}_fold{F}.csv")
    ids = np.sort(cog[cog.model == "best CP"].session.values)                      # fold test agents, rows of the dataset's training simulation
    alpha = pd.read_csv(Path(data) / f"dataset{D}" / "true_parameter_values.csv", float_precision="round_trip")["alphaP_list"].values
    t = pd.DataFrame(dict(dataset=D, fold=F, agent=ids, alpha=alpha[ids]))
    for name, col in COG.items(): t[col] = cog[cog.model == name].set_index("session").loc[ids, "nll_summed"].values
    X, y = torch.from_numpy(np.load(fd / "xin_test.npy")).float(), torch.from_numpy(np.load(fd / "c_test.npy")).long()
    rd = Path(runs) / "synthetic" / f"dataset{D}" / "heldout_z1" / "diva" / f"fold{F}"
    order = sorted(rd.glob("seed_*"), key=lambda p: -json.load(open(p / "config.json"))["step1_specificity"])   # the original averaged in this order
    t["CPRNN"] = np.mean([cprnn_nll(p, X, y) for p in order], axis=0)
    ev = Path(runs) / "eval" / "synthetic" / f"dataset{D}" / "heldout" / f"fold{F}"
    t["DIVA"], t["RNN"] = seed_mean(ev / "diva", "latentmodel") * T, seed_mean(ev / "rnn", "vanilla") * T
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(RUNS)); ap.add_argument("--data", default=str(DATA / "processed"))
    ap.add_argument("--datasets", type=int, nargs="+", default=DATASETS_POP); ap.add_argument("--out", default=str(RESULTS / "synthetic/heldout_nll/per_agent_nll.csv"))
    a = ap.parse_args(); torch.set_num_threads(1)
    out = pd.concat([per_agent(D, F, a.runs, a.data) for D in a.datasets for F in range(3)], ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); out.to_csv(a.out, index=False)
