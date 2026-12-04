"""Dezfouli et al. (2019, PLoS Comput Biol 15:e1006903) two-armed bandit: 101 participants (healthy, depression, bipolar), 12 blocks of
6-202 trials with binary rewards. Raw file: data/raw/for_plos.csv.

Arrays (one row per participant in subid order; subid = rank of the raw ID in sorted order):
  xin (P, 12, 202, 2) float32: (previous choice, previous reward), 0 on a block's first trial; c (P, 12, 202) float32: choice (R1 -> 0,
  R2 -> 1); choice_one_hot (P, 12, 202, 2) float32 (zeros on padding). Padding = -100 in xin and c.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from diva.paths import RAW

__all__ = ["load_raw", "build", "outer_folds"]


def load_raw(raw=RAW): return pd.read_csv(f"{raw}/for_plos.csv")


def build(df):
    """Participant arrays of the raw table.

    Returns:
        dict: xin (101, 12, 202, 2), c (101, 12, 202), choice_one_hot (101, 12, 202, 2), df_all (subid, diag).
    """
    df = df.assign(choice=df["key"].map({"R1": 0, "R2": 1}).astype(int), subid=df["ID"].astype("category").cat.codes)
    subids, blocks = sorted(df["subid"].unique()), sorted(df["block"].unique())
    T = int(df.groupby(["subid", "block"]).size().max())
    xin = np.full((len(subids), len(blocks), T, 2), -100.0, np.float32); c = np.full((len(subids), len(blocks), T), -100.0, np.float32)
    oh = np.zeros((len(subids), len(blocks), T, 2), np.float32); diag = []
    for i, s in enumerate(subids):
        d = df[df["subid"] == s]; diag.append(d["diag"].iloc[0])
        for j, b in enumerate(blocks):
            g = d[d["block"] == b]; L = len(g); ch, rw = g["choice"].values, g["reward"].values
            if L == 0: continue
            xin[i, j, 0] = 0.0; xin[i, j, 1:L, 0] = ch[:-1]; xin[i, j, 1:L, 1] = rw[:-1]
            c[i, j, :L] = ch; oh[i, j, :L, 0] = ch == 0; oh[i, j, :L, 1] = ch == 1
    return dict(xin=xin, c=c, choice_one_hot=oh, df_all=pd.DataFrame(dict(subid=subids, diag=diag)))


def outer_folds(subids, n_splits=3, seed=42):
    """Outer cross-validation split over the sorted subids: [(train subids, test subids), ...] (test sizes 34/34/33)."""
    subids = np.sort(subids); return [(subids[tr], subids[te]) for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(subids)]
