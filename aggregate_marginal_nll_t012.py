"""Aggregate the t012 (ALL THREE TASKS) per-(fold,seed) marginalized held-out NLL CSVs
into the new panel-a inputs. Port of aggregate_marginal_nll.py with two changes:
  1. cog columns come from the 3-task cognitive fits (thalmann_cog_model_3task.py CSVs
     in data_sub_t012/fold*/), fold-concatenated (each subject in exactly one test set);
  2. DENOMINATOR GUARD: the RNN eval's per-subject valid-trial count (nvalid column,
     written under the --horizon_first_free convention) must EXACTLY equal the cognitive
     side's NVALID (recovered as round(total_nll / normalized_likelihood)); otherwise the
     seven panel columns are in different units and every cross-model comparison is
     invalid. Hard assert per subject.

Outputs (final_plots/thalmann_z3_t012_pooled/):
  per_participant_nll_marginal.csv — seed-averaged IDRNN/CP-RNN/Vanilla + cog3/illspec3 EM/CP
  per_seed_nll_marginal.csv        — per-seed pooled means (seed-robustness panel)
"""
import glob, os
import numpy as np, pandas as pd

# env-parameterised so campaign variants (e.g. uniform block weighting) aggregate
# to their own locations; defaults = the canonical task0_zero campaign paths
D = os.environ.get("T012_AGG_OUT", "final_plots/thalmann_z3_t012_pooled")
MG = os.environ.get("T012_AGG_MARG", "runs_pooled/t012/marginal_nll")
FOLD_DIR = os.environ.get("T012_AGG_FOLDS", "data_sub_t012")
os.makedirs(D, exist_ok=True)

frames = [pd.read_csv(p) for p in sorted(glob.glob(f"{MG}/fold*_seed*.csv"))]
if not frames:
    raise SystemExit(f"no marginal CSVs in {MG} yet")
mg = pd.concat(frames, ignore_index=True)
seeds = sorted(mg["seed"].unique()); folds = sorted(mg["fold"].unique())
print(f"loaded {len(frames)} CSVs: folds={folds} seeds={seeds} rows={len(mg)}")

# per-subject seed-average (each subject is in exactly one fold)
psub = mg.groupby("subid")[["idrnn", "cp_rnn", "vanilla", "nvalid"]].mean().reset_index()
assert (mg.groupby("subid")["nvalid"].nunique() == 1).all(), "nvalid differs across seeds?!"
psub = psub.rename(columns={"idrnn": "nll_idrnn_all", "cp_rnn": "nll_cp_rnn_all",
                            "vanilla": "nll_vanilla_all", "nvalid": "nvalid_rnn"})

# 3-task cognitive columns: fold-concatenate the per-fold test CSVs
def cog_col(basename, col):
    rows = []
    for f in folds:
        d = pd.read_csv(f"{FOLD_DIR}/fold{int(f)}/{basename}.csv")
        d["nvalid_cog"] = np.round(d["total_nll"] / d["normalized_likelihood"]).astype(int)
        rows.append(d[["subid", "normalized_likelihood", "nvalid_cog"]]
                    .rename(columns={"normalized_likelihood": col}))
    return pd.concat(rows, ignore_index=True)

cog = cog_col("cog3_model_results", "nll_cog_em")
for base, col in (("cog3_model_cp_results", "nll_cog_cp"),
                  ("illspec3_em_results", "nll_ill_em"),
                  ("illspec3_cp_results", "nll_ill_cp")):
    cog = cog.merge(cog_col(base, col).drop(columns="nvalid_cog"), on="subid")

out = psub.merge(cog, on="subid", how="inner")
assert len(out) == len(psub) == len(cog), "subject sets differ between RNN and cog sides"

# ── DENOMINATOR GUARD ──────────────────────────────────────────────────────────
mismatch = out[np.round(out["nvalid_rnn"]).astype(int) != out["nvalid_cog"]]
if len(mismatch):
    print(mismatch[["subid", "nvalid_rnn", "nvalid_cog"]].head(20).to_string())
    raise SystemExit(f"DENOMINATOR MISMATCH for {len(mismatch)} subjects — "
                     "RNN eval-set != cog eval-set; panel columns not comparable.")
print(f"denominator guard passed: nvalid identical for all {len(out)} subjects "
      f"(median {int(out['nvalid_cog'].median())})")

out = out.drop(columns=["nvalid_rnn", "nvalid_cog"])
out.to_csv(f"{D}/per_participant_nll_marginal.csv", index=False)

# per-seed pooled means (robustness panel)
rows = []
for s in seeds:
    sub = mg[mg["seed"] == s]
    rows.append(dict(seed=s, idrnn=sub["idrnn"].mean(), cp_rnn=sub["cp_rnn"].mean(),
                     vanilla=sub["vanilla"].mean(),
                     cp_minus_idrnn=sub["cp_rnn"].mean() - sub["idrnn"].mean()))
pd.DataFrame(rows).to_csv(f"{D}/per_seed_nll_marginal.csv", index=False)

print(f"\n=== t012 MARGINALIZED held-out NLL (seed-avg over {len(seeds)} seeds, "
      f"{len(out)} participants; horizon = first free choice only) ===")
for k in ["nll_idrnn_all", "nll_cp_rnn_all", "nll_vanilla_all",
          "nll_cog_em", "nll_cog_cp", "nll_ill_em", "nll_ill_cp"]:
    print(f"  {k:18s} {out[k].mean():.4f}")
g = out["nll_cp_rnn_all"] - out["nll_idrnn_all"]
print(f"  latent gap (CP-RNN − IDRNN): {g.mean():+.4f}   (positive = latent helps)")
print(f"\nWrote {D}/per_participant_nll_marginal.csv + per_seed_nll_marginal.csv")
