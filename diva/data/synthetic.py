"""Simulated datasets. The reward schedules cannot be regenerated (see diva.simulate.synthetic), so the choices and rewards of the published
datasets are shipped in data/synthetic/dataset{D}.npz (uint8: c_train, c_test (200, 200), r_test (200, 200), rewards_train (200, 2, 200)).
Everything else is rebuilt from them: the true parameters from their seed, the choice probabilities by replaying the agents. Datasets 0
and 2 also ship p_train / p_test and the true-model NLL nll_test (float64): their stored values differ from any replay by up to 1 ulp (they
were computed on a machine with different exp / log implementations).

Datasets 100-109 (main text) use parameter seed 100000 + 10 D for the 200 training agents and seed + 1 for the 200 test agents; the
original cohort 0-17 (Figs. S1, S3a) used the generator's default seed 42 for both, so its training and test agents share alpha.
"""
import io

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from diva.paths import ROOT
from diva.simulate.synthetic import parameters, simulate_fq, inputs, session_table

__all__ = ["SHIPPED", "DATASETS_POP", "DATASETS_ORIG", "param_seeds", "load", "folds"]

SHIPPED = ROOT / "data" / "synthetic"
DATASETS_POP, DATASETS_ORIG = list(range(100, 110)), [0, 1, 2, 3, 5, 7, 10, 12, 15, 17]


def param_seeds(D): return (100000 + 10 * D, 100000 + 10 * D + 1) if D >= 100 else (42, 42)


def load(D):
    """All root-level files of dataset D (the layout of the original data_dataset{D}/ directory).

    Returns:
        dict: {xin,choice_one_hot,c,pA}_{train,test}: (200, 200, 4) float64, (200, 200, 2) float32, (200, 200) int64, (200, 200) float64;
            rewards_train (200, 2, 200) float64; df_train, df_test, session_ll_df_test, true_parameter_values, true_test_parameter_values (DataFrames).
    """
    z = np.load(SHIPPED / f"dataset{D}.npz"); out = {}
    rewards = z["rewards_train"].astype(np.float64)
    rw_test = np.zeros_like(rewards); rw_test[np.arange(200)[:, None], z["c_test"], np.arange(200)] = z["r_test"]   # only the chosen arm is read
    for split, seed, rw in (("train", param_seeds(D)[0], rewards), ("test", param_seeds(D)[1], rw_test)):
        par = parameters(seed); c, r, p = simulate_fq(rw, par["alphaP_list"].tolist(), par["beta_list"].tolist(), choices=z[f"c_{split}"].astype(np.int64))
        out[f"xin_{split}"], out[f"choice_one_hot_{split}"] = inputs(c, r)
        if f"p_{split}" in z: p = z[f"p_{split}"]
        out[f"c_{split}"], out[f"pA_{split}"] = c, p
        out[f"df_{split}"], sll = session_table(c, r, p)
        out["true_parameter_values" if split == "train" else "true_test_parameter_values"] = par
    if "nll_test" in z: sll["normalized_likelihood"] = z["nll_test"]
    out["rewards_train"], out["session_ll_df_test"] = rewards, sll
    return out


def folds(d, n_splits=3, seed=42):
    """Outer cross-validation over the 200 training agents of a dataset (dict from `load`); the held-out agents of each fold are a
    subset of the training simulation. Returns a list of dicts with the original fold-directory files. pA_train and pA_test hold the
    probabilities of ALL 200 agents, as in the original fold directories. The original fold tables were cut from the root CSV files after
    reading them back with pandas' default float parser, which is not round-trip exact (last digit); this is reproduced here."""
    reread = lambda df: pd.read_csv(io.StringIO(df.to_csv(index=False)))
    df, par, out = reread(d["df_train"]), reread(d["true_parameter_values"]), []
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(np.arange(200)):
        f = {}
        for split, idx in (("train", tr), ("test", te)):
            for k in ("xin", "choice_one_hot", "c"): f[f"{k}_{split}"] = d[f"{k}_train"][idx]
            f[f"rewards_{split}"], f[f"pA_{split}"] = d["rewards_train"][idx], d["pA_train"]
            f[f"df_{split}"] = df[df["session"].isin(idx)].reset_index(drop=True)
            f[f"true_param_{split}"] = par.iloc[sorted(idx.tolist())].reset_index(drop=True)
        out.append(f)
    return out
