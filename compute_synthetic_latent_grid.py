#!/usr/bin/env python3
"""Synthetic alpha-decoding across {same participants, sampled participants} x {step-2 posterior mean, step-1 embedding},
plus the two checks the grid cannot answer on its own, both recomputed on identical rows:
  (B) cohort-controlled contrast on the TRAINING participants of every outer fold (step-1 z exists only there):
      IDRNN step-1 z | IDRNN step-2 mu | RNN h (1 PC, dim-matched) | RNN h (full dimension)
  (C) held-out capacity check on the TEST participants of every outer fold:
      IDRNN step-2 mu | RNN h (1 PC) | RNN h (full dimension)
Readout everywhere = leave-one-out ridge (per-fold standardisation, per-fold PCA for the 1-PC variant, RidgeCV alphas as
in analyze_synthetic_nested_cv.py); R^2 = 1 - SSE/SST; averaged over 30 seeds x 3 folds per dataset; unit for BFs = dataset.
Outputs: final_plots/supplementary_plots/synthetic_latent_grid/{grid.csv, contrast_per_dataset.csv, contrast_raw.csv, summary.md}"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
import glob, json, numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from scipy import stats
from pingouin import bayesfactor_ttest
OUT = "final_plots/supplementary_plots/synthetic_latent_grid"; os.makedirs(OUT, exist_ok=True)
COHORTS = {"same":    dict(datasets=[0, 1, 2, 3, 5, 7, 10, 12, 15, 17], summ="final_plots/synthetic/nested_cv_z1_allseeds", step1="final_plots/synthetic/canonical_step1_decoding_orig.csv"),
           "sampled": dict(datasets=list(range(100, 110)),               summ="final_plots/synthetic/nested_cv_z1_pop",      step1="final_plots/synthetic/canonical_step1_decoding_pop.csv")}
ALPHAS = [0.1, 1, 10, 100, 1000]
def fold_mean(rec, arch, key):
    v = [fv[arch][key] for fv in rec["folds"].values() if "error" not in fv.get(arch, {})]; return float(np.mean(v)) if v else np.nan
def loo_r2(X, y, n_pc=None):
    """Leave-one-out ridge with per-fold standardisation (+ PCA to n_pc when given); returns R^2."""
    n = len(y); yh = np.empty(n); idx = np.arange(n)
    for i in range(n):
        tr = idx != i; Xtr, Xte = X[tr], X[i:i + 1]
        if n_pc is not None and X.shape[1] > n_pc: p = PCA(n_pc).fit(Xtr); Xtr, Xte = p.transform(Xtr), p.transform(Xte)
        mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-8; my, sy = y[tr].mean(), y[tr].std() + 1e-8
        yh[i] = RidgeCV(alphas=ALPHAS).fit((Xtr - mx) / sx, (y[tr] - my) / sy).predict((Xte - mx) / sx)[0] * sy + my
    return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
def tmean(p): return torch.load(p, map_location="cpu").detach().numpy().mean(axis=1)          # (n, T, d) -> (n, d) time-average
def unit(cohort, D, F):
    rows = []; y_tr = pd.read_csv(f"data_dataset{D}/fold{F}/true_param_train.csv")["alphaP_list"].to_numpy(); y_te = pd.read_csv(f"data_dataset{D}/fold{F}/true_param_test.csv")["alphaP_list"].to_numpy()
    for zp in sorted(glob.glob(f"runs_dataset{D}_nested_cv_z1/fold{F}/seed_*/step1_z_lookup.npy")):
        S = int(zp.split("seed_")[1].split("/")[0]); base = f"data_dataset{D}/fold{F}/seed_{S}"
        need = [f"{base}/nested_cv_z1/latents_tensorlatentmodel_traindata.pt", f"{base}/nested_cv/latents_tensorvanilla_traindata.pt", f"{base}/nested_cv_z1/latents_tensorlatentmodel.pt", f"{base}/nested_cv/latents_tensorvanilla.pt"]
        if not all(os.path.exists(p) for p in need): continue
        z1 = np.load(zp); mu_tr, h_tr, mu_te, h_te = (tmean(p) for p in need)
        for split, y, res in (("train", y_tr, {"idrnn_step1": loo_r2(z1, y_tr), "idrnn_step2": loo_r2(mu_tr, y_tr), "rnn_pc1": loo_r2(h_tr, y_tr, n_pc=1), "rnn_full": loo_r2(h_tr, y_tr)}),
                              ("heldout", y_te, {"idrnn_step2": loo_r2(mu_te, y_te), "rnn_pc1": loo_r2(h_te, y_te, n_pc=1), "rnn_full": loo_r2(h_te, y_te)})):
            for k, v in res.items(): rows.append(dict(cohort=cohort, dataset=D, fold=F, seed=S, split=split, variant=k, n=len(y), r2=v))
    return rows
if __name__ == "__main__":
    # A: grid from existing artefacts
    grid = []
    for c, spec in COHORTS.items():
        s1 = pd.read_csv(spec["step1"]); s1 = s1[s1.seed >= 0].groupby(["dataset_id", "arch"]).r2.mean().unstack()
        for D in spec["datasets"]:
            rec = json.load(open(f"{spec['summ']}/dataset{D}/nested_cv_summary.json"))
            grid.append(dict(cohort=c, condition="step2_heldout", dataset=D, idrnn=fold_mean(rec, "idrnn", "decode_r2_mean_across_seeds"), rnn=fold_mean(rec, "vanilla", "decode_r2_mean_across_seeds")))
            grid.append(dict(cohort=c, condition="step1_train", dataset=D, idrnn=float(s1.loc[D, "idrnn"]), rnn=float(s1.loc[D, "rnn"])))
    grid = pd.DataFrame(grid); grid.to_csv(f"{OUT}/grid.csv", index=False)
    # B + C: recomputed on identical rows
    nj = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    raw = pd.DataFrame(sum(Parallel(n_jobs=nj, verbose=2)(delayed(unit)(c, D, F) for c, spec in COHORTS.items() for D in spec["datasets"] for F in range(3)), []))
    raw.to_csv(f"{OUT}/contrast_raw.csv", index=False)
    per = raw.groupby(["cohort", "dataset", "split", "variant"]).r2.mean().reset_index(); per.to_csv(f"{OUT}/contrast_per_dataset.csv", index=False)
    def bf(a, b): return float(bayesfactor_ttest(stats.ttest_rel(a, b).statistic, len(a), paired=True))
    L = ["# Synthetic alpha decoding: latent type x cohort", "", "## A. Grid (from published artefacts; mean R^2 over 10 datasets, paired BF10 IDRNN vs RNN)", "", "| cohort | condition | IDRNN | RNN | BF10 |", "|---|---|---|---|---|"]
    for (c, cond), g in grid.groupby(["cohort", "condition"], sort=False): L.append(f"| {c} | {cond} | {g.idrnn.mean():.3f} | {g.rnn.mean():.3f} | {bf(g.idrnn.values, g.rnn.values):.3g} |")
    L += ["", "## B/C. Recomputed on identical rows (mean R^2 over 30 seeds x 3 folds, then over datasets)", ""]
    for split in ("train", "heldout"):
        P = per[per.split == split].pivot_table(index=["cohort", "dataset"], columns="variant", values="r2")
        L += [f"### {split} rows", "", "| cohort | " + " | ".join(P.columns) + " |", "|---|" + "---|" * len(P.columns)]
        for c in list(COHORTS) + ["pooled"]:
            Q = P if c == "pooled" else P.loc[c]; L.append(f"| {c} (n={len(Q)}) | " + " | ".join(f"{Q[v].mean():.3f}" for v in P.columns) + " |")
        pairs = [("idrnn_step2", "idrnn_step1"), ("idrnn_step1", "rnn_pc1"), ("idrnn_step2", "rnn_pc1"), ("idrnn_step2", "rnn_full"), ("rnn_full", "rnn_pc1")] if split == "train" else [("idrnn_step2", "rnn_pc1"), ("idrnn_step2", "rnn_full"), ("rnn_full", "rnn_pc1")]
        L += ["", "| contrast | " + " | ".join(f"{c} BF10 (Δ)" for c in list(COHORTS) + ["pooled"]) + " |", "|---|" + "---|" * 3]
        for a, b in pairs:
            cells = []
            for c in list(COHORTS) + ["pooled"]:
                Q = P if c == "pooled" else P.loc[c]; cells.append(f"{bf(Q[a].values, Q[b].values):.3g} ({(Q[a] - Q[b]).mean():+.3f})")
            L.append(f"| {a} vs {b} | " + " | ".join(cells) + " |")
        L.append("")
    open(f"{OUT}/summary.md", "w").write("\n".join(L)); print("\n".join(L))
