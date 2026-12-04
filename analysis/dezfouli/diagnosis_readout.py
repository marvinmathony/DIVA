"""Diagnosis read-out of the Dezfouli et al. data (Fig. 3b, Fig. S9d): results/dezfouli/diagnosis_readout/{auc_bootstrap.npz, auc_permutation_null.npz}.

Representations (100 seeds per architecture, full-cohort models of all 101 participants): DIVA's step-1 embedding z (d_z = k) and the RNN's
hidden state averaged over each participant's trials (15 units). Read-out (Methods, decoding): leave-one-participant-out balanced
multinomial logistic regression of the diagnosis; inside every LOO fold the RNN state is projected to k principal components fitted on the
training participants (DIVA's z is only centred); the class probabilities of the 100 seeds are averaged and scored as one-vs-rest AUC per
class. Uncertainty: B = 1,000 bootstrap resamples of the regression's training set (indices numpy default_rng(2026).integers(0, 101,
(1000, 101)), shared by both architectures): within a resample, participant i is predicted by models trained on all resampled copies of the
other participants. The macro-AUC is the mean over classes.

Subcommands
  readout --dz k [--first m] [--n_jobs J]  per-class AUCs of resamples 0..m-1 (default all 1,000) -> PARTS/dz{k}.npz (--parts)
                                           compute: CPU, about 8 h on 32 cores per d_z for all 1,000 resamples (about 1 core-minute per resample)
  merge                                    PARTS/dz{1,2,3,5,8,10,12}.npz -> OUT/auc_bootstrap.npz (seconds)
  null --dz 8 [--n_perm 200] [--first m]   label-permutation null of the LOO macro-AUC (no resampling; permutations from default_rng(7))
                                           -> OUT/auc_permutation_null.npz; compute: about 1.5 h on 32 cores
Inputs:  runs/dezfouli/full_z{k}/diva/seed_{S}/step1_z_lookup.npy, runs/dezfouli/full/rnn/seed_{S} (inner-CV-selected checkpoint),
         data/processed/dezfouli_all101_fix/{xin_train.npy, df_train.csv}; S = FINAL_SEEDS followed by 420-489.
Usage:   python analysis/dezfouli/diagnosis_readout.py readout --dz 8 --n_jobs 32 [--out results/dezfouli/diagnosis_readout]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from diva.evaluate import load_run
from diva.paths import DATA, RESULTS, RUNS
from diva.selection.config import FINAL_SEEDS

__all__ = ["SEEDS", "DZ", "DIAG_ORDER", "labels", "z_stack", "h_stack", "replicate", "main"]

SEEDS = FINAL_SEEDS + list(range(420, 490))   # 100 seeds per architecture
DZ = [1, 2, 3, 5, 8, 10, 12]
DIAG_ORDER = ["Healthy", "Depression", "Bipolar"]
D = DATA / "processed" / "dezfouli_all101_fix"

def labels(): return np.array([DIAG_ORDER.index(d) for d in pd.read_csv(D / "df_train.csv").diag])

def z_stack(k):
    """Step-1 embeddings of the d_z = k pool (seed, participant, k), float32."""
    return np.stack([np.load(RUNS / "dezfouli" / f"full_z{k}" / "diva" / f"seed_{s}" / "step1_z_lookup.npy") for s in SEEDS])

@torch.no_grad()
def h_stack():
    """Trial-averaged RNN hidden state (seed, participant, hidden) over each participant's real trials, float32."""
    X = torch.from_numpy(np.load(D / "xin_train.npy")).float(); valid = (X[..., 0] != -100).reshape(len(X), -1).numpy()
    out = []
    for s in SEEDS:
        h = load_run(RUNS / "dezfouli" / "full" / "rnn" / f"seed_{s}", "rnn")(X)[2].reshape(len(X), valid.shape[1], -1).numpy()
        out.append(np.stack([h[i, valid[i]].mean(0) for i in range(len(X))]))
    return np.stack(out)

def replicate(R, k, y, boot):
    """Per-class one-vs-rest AUC of one (resampled) LOO read-out [z_ablation_dezfouli.replicate].

    Args:
        R (np.ndarray): representations (seed, participant, dim).
        k (int): read-out dimensionality (PCA to k components inside every fold when dim > k).
        y (np.ndarray): class per participant (participant,).
        boot (np.ndarray): training-set resample (participant indices, with repetition); np.arange(n) = plain LOO.

    Returns:
        np.ndarray: AUC per class (3,).
    """
    S, n, Dm = R.shape; P = np.zeros((n, 3))
    for i in range(n):
        tr = boot[boot != i]
        if len(tr) < 4: P[i] = 1 / 3; continue
        preds = np.zeros((S, 3)); ytr = y[tr]
        for s in range(S):
            Xtr, Xte = R[s, tr], R[s, i:i + 1]
            if Dm > k: pca = PCA(n_components=k).fit(Xtr); Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)
            else: mu = Xtr.mean(0, keepdims=True); Ztr, Zte = Xtr - mu, Xte - mu
            if len(np.unique(ytr)) < 2: preds[s] = 1 / 3; continue
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Ztr, ytr)
            preds[s, clf.classes_.astype(int)] = clf.predict_proba(Zte)[0]
        P[i] = preds.mean(0)
    try: return np.array([roc_auc_score((y == c).astype(int), P[:, c]) for c in range(3)])
    except ValueError: return np.full(3, np.nan)

def both(z, h, k, y, idx): return replicate(z, k, y, idx), replicate(h, k, y, idx)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("cmd", choices=["readout", "merge", "null"])
    ap.add_argument("--dz", type=int, default=8); ap.add_argument("--first", type=int, default=None); ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--n_perm", type=int, default=200); ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--out", default=str(RESULTS / "dezfouli" / "diagnosis_readout"))
    ap.add_argument("--parts", default=str(RUNS / "dezfouli" / "diagnosis_readout_parts")); a = ap.parse_args(argv); out, parts = Path(a.out), Path(a.parts)
    if a.cmd == "merge":
        P = [np.load(parts / f"dz{k}.npz") for k in DZ]; out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "auc_bootstrap.npz", dz=np.array(DZ), diag_order=np.array(DIAG_ORDER), auc_diva=np.stack([p["auc_diva"] for p in P]),
                            auc_rnn=np.stack([p["auc_rnn"] for p in P]), n_seeds=np.int64(len(SEEDS)))
        return
    torch.set_num_threads(1); y, z, h = labels(), z_stack(a.dz), h_stack(); n = len(y)
    if a.cmd == "readout":
        idx = np.random.default_rng(2026).integers(0, n, size=(a.B, n))[:a.first]
        res = Parallel(n_jobs=a.n_jobs)(delayed(both)(z, h, a.dz, y, b) for b in idx)
        parts.mkdir(parents=True, exist_ok=True)
        np.savez(parts / f"dz{a.dz}.npz", auc_diva=np.array([r[0] for r in res]), auc_rnn=np.array([r[1] for r in res]))
    else:
        rng = np.random.default_rng(7); perms = [rng.permutation(y) for _ in range(a.n_perm)][:a.first]
        obs = both(z, h, a.dz, y, np.arange(n))
        res = Parallel(n_jobs=a.n_jobs)(delayed(both)(z, h, a.dz, yp, np.arange(n)) for yp in perms)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "auc_permutation_null.npz", z=np.array([r[0] for r in res]), h=np.array([r[1] for r in res]), obs_z=obs[0], obs_h=obs[1],
                 class_counts=np.bincount(y))

if __name__ == "__main__":
    main()
