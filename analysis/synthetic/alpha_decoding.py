"""Decoding the true learning rate of held-out agents (Fig. 2b) -> results/synthetic/alpha_decoding/{per_seed_r2.csv, seed_averaged_predictions_r2.csv}.

Per dataset, outer fold and seed: time-averaged representation of every agent (DIVA: causal posterior mean mu, d_z = 1; RNN: hidden state),
standardised and projected to 1 PC with scaler and PCA fitted on the fold's TRAINING agents, then leave-one-out ridge regression of alpha
over the fold's held-out agents (per-fold standardisation of features and target; RidgeCV penalty in {0.1, 1, 10, 100, 1000}).
r2 = R^2 of the LOO predictions of one seed; r2_seed_averaged_predictions = R^2 of the predictions averaged over the fold's 30 seeds.

Inputs: RUNS/eval/synthetic/dataset{D}/heldout/fold{F}/{diva,rnn}/seed_*/latents_tensor{latentmodel,vanilla}{,_traindata}.pt (experiments/evaluate.py
synthetic_fold), data/processed/dataset{D}/fold{F}/true_param_test.csv. Compute: CPU, about 5 min (1,800 read-outs of 66-67 LOO fits).

Usage: python analysis/synthetic/alpha_decoding.py [--runs RUNS] [--out results/synthetic/alpha_decoding]
"""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd, torch
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from diva.data.synthetic import DATASETS_POP
from diva.paths import DATA, RESULTS, RUNS

__all__ = ["ALPHAS", "loo_ridge", "tmean", "decode_fold"]

ALPHAS = [0.1, 1, 10, 100, 1000]
ARCH = {"DIVA": ("diva", "latentmodel"), "RNN": ("rnn", "vanilla")}


def loo_ridge(X, y, n_pc=None):
    """Leave-one-out ridge predictions with per-fold standardisation of X and y (and per-fold PCA to n_pc components when given)
    [analyze_synthetic_nested_cv._loo_ridge, compute_synthetic_latent_grid.loo_r2].

    Args:
        X (np.ndarray): features (n, d).
        y (np.ndarray): target (n,).
        n_pc (int, optional): PCA dimension, fitted on the n - 1 training rows of every split (only if d > n_pc).
    Returns:
        np.ndarray: out-of-sample predictions (n,).
    """
    n = len(y); yh = np.empty(n); idx = np.arange(n)
    for i in range(n):
        tr = idx != i; Xtr, Xte = X[tr], X[i:i + 1]
        if n_pc is not None and X.shape[1] > n_pc: p = PCA(n_pc).fit(Xtr); Xtr, Xte = p.transform(Xtr), p.transform(Xte)
        mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-8; my, sy = y[tr].mean(), y[tr].std() + 1e-8
        yh[i] = RidgeCV(alphas=ALPHAS).fit((Xtr - mx) / sx, (y[tr] - my) / sy).predict((Xte - mx) / sx)[0] * sy + my
    return yh


def tmean(path):
    """Time-averaged representation (agent, dim) of a saved (agent, trial, dim) tensor."""
    return torch.load(path, map_location="cpu").detach().numpy().mean(axis=1)


def decode_fold(eval_dir, arch, alpha, n_pc=1):
    """Per-seed R^2 and LOO predictions of one fold and architecture.

    Args:
        eval_dir (Path): RUNS/eval/synthetic/dataset{D}/heldout/fold{F}.
        arch (str): 'DIVA' or 'RNN'.
        alpha (np.ndarray): true alpha of the fold's held-out agents (n_test,).
    Returns:
        tuple: seeds (S,), R^2 per seed (S,), predictions (S, n_test).
    """
    sub, tag = ARCH[arch]; seeds, r2, preds = [], [], []
    for sd in sorted((eval_dir / sub).glob("seed_*")):
        Ztr, Zte = tmean(sd / f"latents_tensor{tag}_traindata.pt"), tmean(sd / f"latents_tensor{tag}.pt")
        sc = StandardScaler().fit(Ztr); p = PCA(n_components=min(n_pc, Ztr.shape[1], Ztr.shape[0] - 1)).fit(sc.transform(Ztr))
        yh = loo_ridge(p.transform(sc.transform(Zte)), alpha)
        seeds.append(int(sd.name.split("_")[1])); r2.append(float(r2_score(alpha, yh))); preds.append(yh)
    return np.array(seeds), np.array(r2), np.stack(preds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(RUNS)); ap.add_argument("--data", default=str(DATA / "processed"))
    ap.add_argument("--datasets", type=int, nargs="+", default=DATASETS_POP); ap.add_argument("--out", default=str(RESULTS / "synthetic/alpha_decoding"))
    a = ap.parse_args(); torch.set_num_threads(1); per_seed, ens = [], []
    for D in a.datasets:
        for F in range(3):
            alpha = pd.read_csv(Path(a.data) / f"dataset{D}/fold{F}/true_param_test.csv", float_precision="round_trip")["alphaP_list"].to_numpy()
            for model in ARCH:
                seeds, r2, preds = decode_fold(Path(a.runs) / "eval" / "synthetic" / f"dataset{D}" / "heldout" / f"fold{F}", model, alpha)
                per_seed.append(pd.DataFrame(dict(dataset=D, fold=F, model=model, seed=seeds, r2=r2)))
                ens.append(dict(dataset=D, fold=F, model=model, n_seeds=len(seeds), r2_seed_averaged_predictions=float(r2_score(alpha, preds.mean(0)))))
    os.makedirs(a.out, exist_ok=True)
    pd.concat(per_seed, ignore_index=True).to_csv(Path(a.out) / "per_seed_r2.csv", index=False)
    pd.DataFrame(ens).to_csv(Path(a.out) / "seed_averaged_predictions_r2.csv", index=False)
