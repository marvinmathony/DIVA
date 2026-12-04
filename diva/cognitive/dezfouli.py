"""Cognitive models of the Dezfouli et al. (2019) two-armed bandit (12 blocks with binary rewards; Q values reset to 0.5 in every block).

QLP (best model; theta = logit phi, log beta, kappa):  Q(a_t) <- (1 - phi) Q(a_t) + phi r_t,  pi_t(a) ~ exp(beta Q_t(a) + kappa [a = a_{t-1}])
QL  (simplified model; theta = logit phi, log beta): the same without the perseveration bonus kappa.
"""
from math import exp, log

import numpy as np

from diva.cognitive.em import Model

__all__ = ["ll_qlp", "ll_ql", "QLP", "QL", "MODELS", "participants"]

Q_INIT = 0.5


def ll_qlp(theta, d, perseveration=True):
    """Log-likelihood of one participant.

    Args:
        theta (np.ndarray): [logit phi, log beta, kappa] (3,) or [logit phi, log beta] (2,) without perseveration.
        d (tuple): choices (12, T_max) int, rewards (12, T_max) float (-100 = padding), valid-trial count per block (12,).
        perseveration (bool): QLP if True, QL otherwise.
    """
    c_p, r_p, valid_p = d; theta = np.asarray(theta, dtype=float)
    phi, beta = 1.0 / (1.0 + np.exp(-np.clip(theta[0], -15, 15))), np.exp(np.clip(theta[1], -10, 10))
    kappa = float(theta[2]) if perseveration else 0.0
    ll = 0.0
    for b in range(len(valid_p)):
        Q = np.full(2, Q_INIT); prev = -1
        for t in range(int(valid_p[b])):
            u = beta * Q.copy()
            if perseveration and prev >= 0: u[prev] += kappa
            um = u.max(); c = int(c_p[b, t])
            ll += u[c] - (um + log(exp(u[0] - um) + exp(u[1] - um)))
            Q[c] = Q[c] + phi * (float(r_p[b, t]) - Q[c]); prev = c
    return ll

def ll_ql(theta, d): return ll_qlp(theta, d, perseveration=False)

QLP = Model("qlp", ll_qlp, [0.0, 0.0, 0.0], [4.0, 4.0, 4.0])
QL  = Model("ql",  ll_ql,  [0.0, 0.0],      [4.0, 4.0])
MODELS = {"qlp": QLP, "ql": QL}


def participants(df_raw, subids, n_blocks=12):
    """Per-participant model data from the raw table (data/raw/for_plos.csv).

    Args:
        df_raw (pd.DataFrame): Raw trials (ID, block 1..12, key R1/R2, reward), in file order.
        subids (array-like): Integer participant ids (category codes of ID, i.e. rank in sorted ID order).

    Returns:
        list: [(choices (12, T_max) int64, rewards (12, T_max) float64, valid (12,) int64), ...], -100 = padding.
    """
    raw_ids = np.sort(df_raw["ID"].unique()); T_max = int(df_raw.groupby(["ID", "block"]).size().max()); out = []
    for sid in subids:
        c = np.full((n_blocks, T_max), -100, np.int64); r = np.full((n_blocks, T_max), -100.0); valid = np.zeros(n_blocks, np.int64)
        for blk, g in df_raw[df_raw["ID"] == raw_ids[int(sid)]].groupby("block"):
            L = len(g); valid[blk - 1] = L
            c[blk - 1, :L] = g["key"].map({"R1": 0, "R2": 1}).astype(int).values; r[blk - 1, :L] = g["reward"].astype(float).values
        out.append((c, r, valid))
    return out
