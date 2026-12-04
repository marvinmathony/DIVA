"""Cognitive-model baselines of the Dezfouli data on one outer fold: best (QLP) and simplified (QL) model, each fitted hierarchically
(EM, 20 iterations; held-out score = 500-sample Monte-Carlo marginal likelihood) and as a common process (CP).

Writes RUNS/dezfouli/cognitive/fold{F}/{best,simplified}_{hier,cp}.csv (subid, normalized_likelihood = NLL per trial, total_nll, n_valid,
model) and {best,simplified}_em.npz (prior m, v; training MAPs and Laplace variances; CP theta). About 1-2 h per fold on one CPU core.

Usage: python experiments/dezfouli/fit_cognitive.py --fold F
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

from diva.cognitive.dezfouli import MODELS, participants
from diva.cognitive.em import fit_cp, marginal_ll, run_em
from diva.data.dezfouli import load_raw, outer_folds
from diva.paths import RUNS

__all__ = ["NAMES", "fit_fold"]
NAMES = {"qlp": "best", "ql": "simplified"}


def fit_fold(fold, n_iter=20, n_samples=500, seed=0, out_dir=None):
    raw = load_raw(); tr, te = outer_folds(np.arange(raw["ID"].nunique()))[fold]
    D_tr, D_te = participants(raw, tr), participants(raw, te); n_valid = np.array([d[2].sum() for d in D_te]).clip(min=1)
    out = Path(out_dir or RUNS / "dezfouli" / "cognitive" / f"fold{fold}"); out.mkdir(parents=True, exist_ok=True)
    for key, model in MODELS.items():
        m, v, h, s2 = run_em(model, D_tr, n_iter)
        ll_hier = np.array([marginal_ll(model, m, v, d, n_samples, seed + int(s)) for s, d in zip(te, D_te)])   # MC seed = seed + subid
        theta = fit_cp(model, D_tr, seed=seed); ll_cp = np.array([model.ll(theta, d) for d in D_te])
        for kind, ll in (("hier", ll_hier), ("cp", ll_cp)):
            pd.DataFrame(dict(subid=te, normalized_likelihood=-ll / n_valid, total_nll=-ll, n_valid=n_valid,
                              model=f"{NAMES[key]} {'hier.' if kind == 'hier' else 'CP'}")).to_csv(out / f"{NAMES[key]}_{kind}.csv", index=False)
        np.savez(out / f"{NAMES[key]}_em.npz", m=m, v=v, h_train=h, var_train=s2, theta_cp=theta, train_ids=tr, test_ids=te)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--out_dir", default=None)
    a = ap.parse_args(); fit_fold(a.fold, out_dir=a.out_dir)
