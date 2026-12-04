"""Cognitive-model baselines of the multi-task data on one outer fold, fitted independently per task: best model (Kalman / Kalman-UCB /
Wilson horizon model) and simplified model (Q-learning), each hierarchically (EM, 20 iterations; held-out score = 500-sample Monte-Carlo
marginal likelihood) and as a common process (CP). The horizon task is scored on the first free choice of each game.

Writes RUNS/multitask/cognitive/fold{F}/{best,simplified}_{hier,cp}_t{k}.csv (subid, normalized_likelihood = NLL per scored trial,
total_nll, n_valid, model) and {best,simplified}_em_t{k}.npz. About 35 min per fold on one CPU core.

Usage: python experiments/multitask/fit_cognitive.py --fold F
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

from diva.cognitive.em import fit_cp, marginal_ll, run_em
from diva.cognitive.multitask import MODELS, participants
from diva.data.multitask import cohort, load_raw, outer_folds
from diva.paths import RUNS

__all__ = ["fit_fold"]


def fit_fold(fold, n_iter=20, n_samples=500, seed=0, out_dir=None):
    raw = load_raw(); tr, te = outer_folds(cohort(raw)["subid"].values)[fold]
    P_tr, P_te = participants(tr, raw), participants(te, raw)
    out = Path(out_dir or RUNS / "multitask" / "cognitive" / f"fold{fold}"); out.mkdir(parents=True, exist_ok=True)
    for key, model in MODELS.items():
        name, k = ("best" if key.startswith("cog") else "simplified"), int(key[-1])
        pick = lambda P: P[k] if k < 2 else P[2]["cog" if name == "best" else "ill"]
        D_tr, D_te = pick(P_tr), pick(P_te)
        m, v, h, s2 = run_em(model, D_tr, n_iter)
        ll_hier = np.array([marginal_ll(model, m, v, d, n_samples, seed + p) for p, d in enumerate(D_te)])   # MC seed = seed + position
        theta = fit_cp(model, D_tr, seed=seed); ll_cp = np.array([model.ll(theta, d) for d in D_te])
        for kind, ll in (("hier", ll_hier), ("cp", ll_cp)):
            pd.DataFrame(dict(subid=te, normalized_likelihood=-ll / P_te["nvalid"][k], total_nll=-ll, n_valid=P_te["nvalid"][k],
                              model=f"{name} {'hier.' if kind == 'hier' else 'CP'}")).to_csv(out / f"{name}_{kind}_t{k}.csv", index=False)
        np.savez(out / f"{name}_em_t{k}.npz", m=m, v=v, h_train=h, var_train=s2, theta_cp=theta, train_ids=tr, test_ids=te)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--out_dir", default=None)
    a = ap.parse_args(); fit_fold(a.fold, out_dir=a.out_dir)
