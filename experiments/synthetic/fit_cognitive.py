"""Cognitive-model baselines of a simulated dataset: best (FQ, the generative model family) and simplified (Q) model with individual alpha
and beta, each fitted hierarchically (EM, 20 iterations; held-out score = 500-sample Monte-Carlo marginal likelihood) and as a common
process (CP), plus the NLL of the true generative probabilities. NLLs are summed over each session's 200 trials.

  --fold F: train on the fold's training agents, score its held-out agents (Fig. 2a; data/processed/dataset{D}/fold{F})
  --full:   train on all 200 training agents, score the 200 separately simulated test agents (Fig. S10a)
Writes RUNS/synthetic/cognitive/ds{D}_{fold{F}|full}.csv (dataset_id, fold, session, nll_summed, model) and ..._{best,simplified}_em.npz.
Requires experiments/synthetic/prepare_data.py. About 20 min per fold on one CPU core.

Usage: python experiments/synthetic/fit_cognitive.py --dataset 100 --fold 0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

from diva.cognitive.em import fit_cp, marginal_ll, run_em
from diva.cognitive.synthetic import FQ, Q, sessions, true_model_nll
from diva.paths import DATA, RUNS

__all__ = ["fit"]


def fit(D, fold=None, n_iter=20, n_samples=500, seed=0, out_dir=None):
    src = DATA / "processed" / f"dataset{D}" / ("" if fold is None else f"fold{fold}")
    df_tr, df_te = pd.read_csv(src / "df_train.csv"), pd.read_csv(src / "df_test.csv")
    (_, D_tr), (te_ids, D_te) = sessions(df_tr), sessions(df_te)
    out = Path(out_dir or RUNS / "synthetic" / "cognitive"); out.mkdir(parents=True, exist_ok=True)
    tag, rows = f"ds{D}_{'full' if fold is None else f'fold{fold}'}", []
    for name, model in (("simplified", Q), ("best", FQ)):
        theta = fit_cp(model, D_tr, seed=seed)
        rows += [dict(session=s, nll_summed=-float(model.ll(theta, d)), model=f"{name} CP") for s, d in zip(te_ids, D_te)]
        m, v, h, s2 = run_em(model, D_tr, n_iter)
        rows += [dict(session=s, nll_summed=-marginal_ll(model, m, v, d, n_samples, seed + p), model=f"{name} hier.")   # MC seed = seed + position
                 for p, (s, d) in enumerate(zip(te_ids, D_te))]
        np.savez(out / f"{tag}_{name}_em.npz", m=m, v=v, h_train=h, var_train=s2, theta_cp=theta)
    res = pd.concat([pd.DataFrame(rows), true_model_nll(df_te).replace({"True model": "true model"})], ignore_index=True)
    res.insert(0, "fold", "full" if fold is None else fold); res.insert(0, "dataset_id", D); res.to_csv(out / f"{tag}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", type=int, required=True); ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--full", action="store_true"); ap.add_argument("--out_dir", default=None)
    a = ap.parse_args(); fit(a.dataset, None if a.full else a.fold, out_dir=a.out_dir)
