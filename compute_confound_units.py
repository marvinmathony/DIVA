#!/usr/bin/env python3
"""Statistics for the coverage-confound supplement that the existing archives lack: canonical LOO R²,
one-sided JZS BF10 on r(ŷ, y) and a B=500 train-resample bootstrap SD (ensemble order) for every
readout unit the causal panels compare — same machinery as compute_s1extract_panel.py.
Units: both-session cohort regime (vanilla / IDRNN), coverage-direction ablation on the clean-extraction
summary, session-specific extraction (S1-only / S2-only / Δ, n=175) and the has-S2 decode per representation.
  python compute_confound_units.py --stage canon   -> final_plots/supplementary_plots/confound_data/confound_units_canonical.csv
  python compute_confound_units.py --stage boot    -> .../confound_units_boot.csv   (joblib over units; N_JOBS env)"""
import argparse, os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_v] = "1"
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from scipy.stats import pearsonr
from pingouin import bayesfactor_pearson
from joblib import Parallel, delayed

FULL = "final_plots/thalmann_z3_s2_3task_full"; OUT = "final_plots/supplementary_plots/confound_data"
ALPHAS = (0.001, 0.01, 0.1, 1, 10, 100, 1000); EPS = 1e-8; ZD = 3; B = int(os.environ.get("B_BOOT", "500"))
TRAITS = ["PANAS_PA", "PANAS_NA", "CEI", "BIG5_open", "WM_composite"]

Zi   = np.load("final_plots/thalmann_z3_ds_t012/decoding/_bootreps_idrnn.npy")
Hall = np.load("final_plots/thalmann_z3_ds_t012/decoding/_bootreps_vanilla_rawh.npy")
Hs1  = np.load(f"{FULL}/decoding/_bootreps_vanilla_rawh_s1extract.npy")
tg   = pd.read_csv(f"{FULL}/decoding/trait_targets.csv")
meta = pd.read_csv("data_thalmann_s2/df_all.csv").set_index("subid").loc[tg["subid"]]
has_s1 = (meta["has_s1"] == 1).values; s2 = (meta["has_s2"] == 1).values.astype(float); both = has_s1 & (s2 == 1)
Hcorr = Hall.copy(); Hcorr[:, has_s1 & (s2 == 0)] = Hs1[:, has_s1 & (s2 == 0)]          # clean extraction (exclude-only average)
xin = np.load("data_sub_t012_full/xin_train.npy", mmap_mode="r"); valid = np.asarray(xin[..., 0]) != -100.0
S1B = np.zeros(222, bool); S1B[0:30] = True; S1B[60] = True; S1B[62:142] = True
n_all = valid.reshape(238, -1).sum(1).astype(float); n_s1 = valid[:, S1B].reshape(238, -1).sum(1).astype(float); n_s2 = n_all - n_s1
Hs2 = np.zeros_like(Hs1); ok = n_s2 > 0
for s in range(Hall.shape[0]): Hs2[s][ok] = (Hall[s][ok] * n_all[ok, None] - Hs1[s][ok] * n_s1[ok, None]) / n_s2[ok, None]
Hdelta = Hs2 - Hs1

def loo_yhat(Z, y, T=None, cov=None):
    """LOO ridge readout (per-fold PCA->3, standardisation, RidgeCV). T = (n, n-1) bootstrap train rows.
    cov: remove the returners-vs-non mean-difference direction inside the per-fold PCA score space."""
    n = len(y); yhat = np.empty(n); idx = np.arange(n)
    for i in range(n):
        tr = idx[idx != i] if T is None else T[i]; Ztr, ytr, zte = Z[tr], y[tr], Z[i]
        if Ztr.shape[1] > ZD: p = PCA(n_components=ZD).fit(Ztr); Ztr = p.transform(Ztr); zte = p.transform(zte[None])[0]
        if cov is not None and (cov[tr] == 1).any() and (cov[tr] == 0).any():
            c = cov[tr]; w = Ztr[c == 1].mean(0) - Ztr[c == 0].mean(0); w /= (np.linalg.norm(w) + EPS)
            Ztr = Ztr - np.outer(Ztr @ w, w); zte = zte - (zte @ w) * w
        mz, sz = Ztr.mean(0), Ztr.std(0) + EPS; my, sy = ytr.mean(), ytr.std() + EPS
        yhat[i] = RidgeCV(alphas=list(ALPHAS)).fit((Ztr - mz) / sz, (ytr - my) / sy).predict(((zte - mz) / sz)[None])[0] * sy + my
    return yhat
def r2(y, yh): return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
def draw_T(n, rng):
    raw = rng.integers(0, n - 1, size=(n, n - 1)); return raw + (raw >= np.arange(n)[:, None])

UNITS = []   # (name, arch, condition, trait, reps, cohort mask, cov flag)
for k in TRAITS[:4]:                                                                     # WM: both-session == clean-extraction sample
    UNITS += [("regime_both_full", "vanilla", "both-session cohort, sessions 1+2", k, Hall, both, False),
              ("regime_both_full", "idrnn", "both-session cohort", k, Zi, both, False),
              ("ablation", "vanilla", "clean extraction, coverage direction removed", k, Hcorr, has_s1, True)]
for k in TRAITS:
    UNITS += [("test3_S1only", "vanilla", "session-1 blocks only (n=175)", k, Hs1, both, False),
              ("test3_S2only", "vanilla", "session-2 blocks only (n=175)", k, Hs2, both, False),
              ("test3_delta", "vanilla", "Δh S2−S1 (n=175)", k, Hdelta, both, False)]
DECODE = [("cov_decode", "vanilla", "clean extraction", Hcorr), ("cov_decode", "idrnn", "trained z", Zi), ("cov_decode", "vanilla", "session-1 data only", Hs1)]

def canon(u):
    name, arch, cond, k, R, sel0, cov = u; y = tg[k].values.astype(float); sel = sel0 & np.isfinite(y); yv = y[sel]
    yh = np.mean([loo_yhat(R[s][sel], yv, cov=s2[sel] if cov else None) for s in range(R.shape[0])], axis=0); r = float(np.corrcoef(yh, yv)[0, 1])
    rng = np.random.default_rng(0); perm = np.array([np.corrcoef(rng.permutation(yv), yh)[0, 1] for _ in range(10000)])
    return dict(unit=name, arch=arch, condition=cond, trait=k, n=int(sel.sum()), r2=float(r2(yv, yh)), pearson_r=r,
                bf10_greater=float(bayesfactor_pearson(r, int(sel.sum()), alternative="greater")), bf10_twosided=float(bayesfactor_pearson(r, int(sel.sum()))),
                perm_p=float((np.sum(perm >= r) + 1) / (len(perm) + 1)))
def boot(u, seed):
    name, arch, cond, k, R, sel0, cov = u; y = tg[k].values.astype(float); sel = sel0 & np.isfinite(y); yv = y[sel]; n = len(yv)
    rng = np.random.default_rng(seed); ens = np.empty(B)
    for b in range(B):
        T = draw_T(n, rng); ens[b] = r2(yv, np.mean([loo_yhat(R[s][sel], yv, T=T, cov=s2[sel] if cov else None) for s in range(R.shape[0])], axis=0))
    return dict(unit=name, arch=arch, condition=cond, trait=k, n=n, boot_sd=float(np.nanstd(ens)), B=B)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["canon", "boot"], required=True); a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    nj = int(os.environ.get("N_JOBS", os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    if a.stage == "canon":
        rows = Parallel(n_jobs=nj)(delayed(canon)(u) for u in UNITS)
        for name, arch, cond, R in DECODE:                                                 # has-S2 decodability (binary target)
            yh = np.mean([loo_yhat(R[s][has_s1], s2[has_s1]) for s in range(R.shape[0])], axis=0); r = float(pearsonr(s2[has_s1], yh)[0]); n = int(has_s1.sum())
            rows.append(dict(unit=name, arch=arch, condition=cond, trait="has_s2", n=n, r2=float(r2(s2[has_s1], yh)), pearson_r=r,
                             bf10_greater=float(bayesfactor_pearson(r, n, alternative="greater")), bf10_twosided=float(bayesfactor_pearson(r, n)), perm_p=np.nan))
        df = pd.DataFrame(rows); df.to_csv(f"{OUT}/confound_units_canonical.csv", index=False); print(df.round(4).to_string())
    else:
        seeds = np.random.SeedSequence(1).spawn(len(UNITS))
        rows = Parallel(n_jobs=nj, verbose=5)(delayed(boot)(u, sq) for u, sq in zip(UNITS, seeds))
        df = pd.DataFrame(rows); df.to_csv(f"{OUT}/confound_units_boot.csv", index=False); print(df.round(4).to_string())
