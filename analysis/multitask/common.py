"""Shared pieces of the multi-task analyses: run / data locations, the cohort, switch rates, representation stacks and the leave-one-out
ridge read-out of the Methods (decoding). Imported by the scripts in this directory; not run on its own.

Leave-one-out read-out (Methods, decoding): for every held-out participant i, a representation wider than d_z = 3 is projected on its first
3 principal components, features and target are standardised and a ridge penalty is chosen from {1e-3, ..., 1e3} (RidgeCV, efficient LOO),
all fitted on the other participants only; the seeds' predictions are averaged and scored once (R^2, one-sided JZS BF10 of r(y_hat, y) > 0,
permutation p with 10,000 permutations of y from numpy default_rng(0)). Bootstrap (training-set resampling): row i of T (n, n - 1) resamples
the participants other than i with replacement; one T per replicate is shared by all seeds.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from pingouin import bayesfactor_pearson
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV

from diva.data.multitask import cohort, load_raw
from diva.paths import DATA, RESULTS, RUNS
from diva.selection.config import FINAL_SEEDS

__all__ = ["SEEDS", "SUBSETS", "TRAITS", "PROC", "REP", "MT", "pool_dir", "participants", "switch_rate", "switch_rates", "s1_blocks", "load_rep",
           "loo_yhat", "r2", "draw_T", "canonical_unit", "boot_unit"]

SEEDS   = FINAL_SEEDS[:10]                                    # full-cohort pools: 10 seeds
SUBSETS = ["t0", "t1", "t2", "t01", "t02", "t12", "t012"]     # training-task constellations (t0 two-armed, t1 restless, t2 horizon)
TRAITS  = ["PANAS_PA", "PANAS_NA", "STICSA", "PHQ", "CEI", "BIG5_open", "AxDep", "posMood", "negMood", "Exp", "WM_composite", "WM_OS", "WM_SS", "WM_WMU"]
PROC    = DATA / "processed" / "multitask"
REP     = RUNS / "multitask" / "representations"              # written by representations.py
MT      = RESULTS / "multitask"
ALPHAS, EPS, ZD = (0.001, 0.01, 0.1, 1, 10, 100, 1000), 1e-8, 3

def pool_dir(sub, arch):
    """Run directory of a full-cohort pool: runs/multitask/<sub>/{full_z3/diva, full/rnn}; t012 = the 3-task pool (Fig. 4b-d, S6, S7), else data scaling (Fig. 4e, S8)."""
    return RUNS / "multitask" / sub / ("full_z3" if arch == "diva" else "full") / arch

def participants():
    """Cohort of 238 (subid, has_s1, has_s2) in the row order of every multi-task array and results file."""
    return cohort(load_raw())

def switch_rate(blocks):
    """Fraction of consecutive valid choices within a block that differ, pooled over blocks.

    Args:
        blocks (np.ndarray): choices of one participant (block, trial), < 0 = no scored choice.
    """
    s = p = 0
    for ch in blocks:
        ch = ch[ch >= 0]
        if len(ch) < 2: continue
        s += int((ch[1:] != ch[:-1]).sum()); p += len(ch) - 1
    return s / p if p else np.nan

def switch_rates(data=PROC):
    """Overall and horizon-task switch rate per participant from sub_t012_full/c_train.npy (238,) each."""
    c, tid = np.load(Path(data) / "sub_t012_full" / "c_train.npy"), np.load(Path(data) / "sub_t012_full" / "task_ids_per_block.npy")
    return np.array([switch_rate(x) for x in c]), np.array([switch_rate(x[tid == 2]) for x in c])

def s1_blocks(task_ids):
    """Session-1 blocks: the first half of every task's blocks (sessions 1 and 2 contribute equally many blocks per task)."""
    m = np.zeros(len(task_ids), bool)
    for k in np.unique(task_ids): pos = np.where(task_ids == k)[0]; m[pos[:len(pos) // 2]] = True
    return m

def load_rep(sub, kind, rep=REP):
    """Representation stack of a pool written by representations.py.

    Args:
        sub (str): task constellation, e.g. 't012'.
        kind (str): 'diva_z' (step-1 embeddings), 'rnn_h_all' (hidden state averaged over all of a participant's trials, incl. the all-zero
            input rows of a missing session), 'rnn_h_s1' (session-1 blocks only) or 'rnn_h_clean' (all available data: rnn_h_all, with the
            session-1 average for participants without session 2).
    Returns:
        np.ndarray: (seed, participant, dim) float32.
    """
    if kind != "rnn_h_clean": return np.load(Path(rep) / f"{sub}_{kind}.npy")
    p = participants(); s1_only = ((p.has_s1 == 1) & (p.has_s2 == 0)).values
    h = load_rep(sub, "rnn_h_all", rep); h[:, s1_only] = load_rep(sub, "rnn_h_s1", rep)[:, s1_only]
    return h

def loo_yhat(Z, y, T=None, zd=ZD):
    """Leave-one-out predictions of y from Z.

    Args:
        Z (np.ndarray): representation (participant, dim).
        y (np.ndarray): target (participant,).
        T (np.ndarray, optional): bootstrap training rows (participant, participant - 1); default all other participants.
        zd (int): read-out dimensionality; wider representations are projected on their first zd principal components (d_z = 3).
    Returns:
        np.ndarray: y_hat (participant,).
    """
    n = len(y); yhat = np.empty(n); idx = np.arange(n)
    for i in range(n):
        tr = idx[idx != i] if T is None else T[i]; Ztr, ytr, zte = Z[tr], y[tr], Z[i]
        if Ztr.shape[1] > zd: p = PCA(n_components=zd).fit(Ztr); Ztr = p.transform(Ztr); zte = p.transform(zte[None])[0]
        mz, sz = Ztr.mean(0), Ztr.std(0) + EPS; my, sy = ytr.mean(), ytr.std() + EPS
        yhat[i] = RidgeCV(alphas=list(ALPHAS)).fit((Ztr - mz) / sz, (ytr - my) / sy).predict(((zte - mz) / sz)[None])[0] * sy + my
    return yhat

def r2(y, yh): return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)

def draw_T(n, rng):
    """Bootstrap training rows: row i resamples {0..n-1} without i, with replacement (n, n - 1)."""
    raw = rng.integers(0, n - 1, size=(n, n - 1)); return raw + (raw >= np.arange(n)[:, None])

def canonical_unit(Zs, y, n_perm=10000, zd=ZD):
    """Seed-averaged LOO read-out of one target.

    Args:
        Zs (list): representations of the seeds, each (participant, dim).
        y (np.ndarray): target (participant,).
        n_perm (int): permutations of y; zd (int): read-out dimensionality (loo_yhat).
    Returns:
        dict: n, r2, r (of y_hat and y), bf10_greater, bf10_twosided, perm_p, yhat.
    """
    yhat = np.mean([loo_yhat(Z, y, zd=zd) for Z in Zs], axis=0); r = float(np.corrcoef(yhat, y)[0, 1]); rng = np.random.default_rng(0)
    perm = np.array([np.corrcoef(rng.permutation(y), yhat)[0, 1] for _ in range(n_perm)])
    return dict(n=len(y), r2=float(r2(y, yhat)), r=r, bf10_greater=float(bayesfactor_pearson(r, len(y), alternative="greater")),
                bf10_twosided=float(bayesfactor_pearson(r, len(y))), perm_p=float((np.sum(perm >= r) + 1) / (n_perm + 1)), yhat=yhat)

def boot_unit(Zs, y, seed, B=500, first=None, zd=ZD):
    """Training-set bootstrap of the seed-averaged LOO R^2 (ensemble order: average the seeds' y_hat, then score).

    Args:
        Zs (list): representations of the seeds, each (participant, dim).
        y (np.ndarray): target (participant,).
        seed (np.random.SeedSequence or int): generator seed of this unit.
        B (int): number of replicates in the stream; first (int, optional): compute only replicates 0..first-1 (prefix check).
        zd (int): read-out dimensionality (loo_yhat).
    Returns:
        np.ndarray: R^2 per replicate (first or B,); the error bar is its np.nanstd.
    """
    rng, n = np.random.default_rng(seed), len(y)
    return np.array([r2(y, np.mean([loo_yhat(Z, y, T, zd) for Z in Zs], axis=0)) for T in (draw_T(n, rng) for _ in range(first or B))])
