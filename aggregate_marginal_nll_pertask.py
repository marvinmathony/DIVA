"""Aggregate the PER-TASK panel-a arm: single-task IDRNN / CP-RNN / Vanilla models
(runs_pooled/t{0,1,2}, trained on one task each) evaluated on their own task's held-out
subjects, then combined across tasks EXACTLY like the per-task cognitive fits: sum of
per-task total NLL over valid trials / sum of valid trials (horizon = first free choice only).
Cog columns are rebuilt the same way from the per-task cog CSVs (data_sub_t012/fold*/
cog3pt_t{k}_*.csv, illpt_t{k}_*.csv) and cross-checked against the combined CSVs the
3-task panel uses. Denominators are hard-checked per subject AND per task.

Outputs (final_plots/thalmann_z3_pertask_pooled/):
  per_participant_nll_marginal.csv — nll_{idrnn,cp_rnn,vanilla}_all + cog columns + per-task columns
  per_seed_nll_marginal.csv        — per-seed pooled means (seeds present in all three tasks)
  nll_means.json                   — headline means, gaps, paired JZS BFs, success criterion
"""
import glob, json, os
import numpy as np, pandas as pd
from scipy import stats
try:
    from pingouin import bayesfactor_ttest
except Exception:
    bayesfactor_ttest = None

D = os.environ.get("PT_AGG_OUT", "final_plots/thalmann_z3_pertask_pooled")
RUNS = os.environ.get("PT_AGG_RUNS", "runs_pooled")          # root holding {t}/marginal_nll/fold*_seed*.csv
FOLD_DIR = os.environ.get("PT_AGG_FOLDS", "data_sub_t012")
TASKS = ["t0", "t1", "t2"]; N_ACT = {"t0": 2, "t1": 4, "t2": 2}
os.makedirs(D, exist_ok=True)

def paired_bf(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if bayesfactor_ttest is None or m.sum() < 3: return float("nan")
    return float(bayesfactor_ttest(stats.ttest_rel(a[m], b[m]).statistic, int(m.sum()), paired=True))

def cog_task(t, base):
    """Fold-concatenated per-task cognitive CSV -> subid, total_nll, nvalid (each subject in one test set)."""
    rows = []
    for f in range(3):
        d = pd.read_csv(f"{FOLD_DIR}/fold{f}/{base.format(k=t[-1])}.csv")
        d["nvalid"] = np.round(d["total_nll"] / d["normalized_likelihood"]).astype(int)
        rows.append(d[["subid", "total_nll", "nvalid"]])
    return pd.concat(rows, ignore_index=True).set_index("subid")

COG = {"cog_em": "cog3pt_t{k}_em", "cog_cp": "cog3pt_t{k}_cp", "ill_em": "illpt_t{k}_em", "ill_cp": "illpt_t{k}_cp"}
per_task, per_seed_rows, n_seeds = {}, {}, {}
for t in TASKS:
    frames = [pd.read_csv(p) for p in sorted(glob.glob(f"{RUNS}/{t}/marginal_nll/fold*_seed*.csv"))]
    if not frames: raise SystemExit(f"no marginal CSVs for {t} yet")
    mg = pd.concat(frames, ignore_index=True)
    assert (mg.groupby("subid")["nvalid"].nunique() == 1).all(), f"{t}: nvalid differs across seeds"
    n_seeds[t] = {int(f): int(mg[mg.fold == f]["seed"].nunique()) for f in sorted(mg.fold.unique())}
    ps = mg.groupby("subid")[["idrnn", "cp_rnn", "vanilla", "nvalid"]].mean()
    cog = cog_task(t, COG["cog_em"])
    ps = ps.join(cog[["nvalid"]].rename(columns={"nvalid": "nvalid_cog"}), how="inner")
    bad = ps[np.round(ps["nvalid"]).astype(int) != ps["nvalid_cog"]]
    if len(bad):
        print(bad.head(10).to_string()); raise SystemExit(f"{t}: DENOMINATOR MISMATCH for {len(bad)} subjects (RNN eval set != cog eval set)")
    for key, base in COG.items():
        c = cog_task(t, base); ps[f"{key}"] = (c["total_nll"] / c["nvalid"]).reindex(ps.index)
    per_task[t] = ps.drop(columns="nvalid_cog")
    for s in sorted(mg.seed.unique()):
        sub = mg[mg.seed == s].set_index("subid")
        per_seed_rows.setdefault(int(s), {})[t] = sub[["idrnn", "cp_rnn", "vanilla", "nvalid"]]
    print(f"{t}: {len(frames)} CSVs, seeds/fold {n_seeds[t]}, {len(ps)} subjects, "
          f"IDRNN {ps.idrnn.mean():.4f} CP {ps.cp_rnn.mean():.4f} Van {ps.vanilla.mean():.4f} "
          f"cogEM {ps.cog_em.mean():.4f} cogCP {ps.cog_cp.mean():.4f} illEM {ps.ill_em.mean():.4f} illCP {ps.ill_cp.mean():.4f}")

subs = sorted(set.intersection(*[set(per_task[t].index) for t in TASKS]))
out = pd.DataFrame(index=pd.Index(subs, name="subid"))
tot_n = sum(per_task[t].loc[subs, "nvalid"] for t in TASKS)
for col, src in [("idrnn", "idrnn"), ("cp_rnn", "cp_rnn"), ("vanilla", "vanilla"),
                 ("cog_em", "cog_em"), ("cog_cp", "cog_cp"), ("ill_em", "ill_em"), ("ill_cp", "ill_cp")]:
    out[f"nll_{col}_all"] = sum(per_task[t].loc[subs, src] * per_task[t].loc[subs, "nvalid"] for t in TASKS) / tot_n
out = out.rename(columns={f"nll_{c}_all": f"nll_{c}" for c in ("cog_em", "cog_cp", "ill_em", "ill_cp")})
for t in TASKS:
    for src in ("idrnn", "cp_rnn", "vanilla", "cog_em", "cog_cp", "ill_em", "ill_cp"):
        out[f"nll_{src}_{t}"] = per_task[t].loc[subs, src]
    out[f"nvalid_{t}"] = per_task[t].loc[subs, "nvalid"].astype(int)
out["nvalid_all"] = tot_n.astype(int)

# cross-check the combined cog columns against the 3-task panel's combined CSVs
for key, base in [("nll_cog_em", "cog3_model_results"), ("nll_cog_cp", "cog3_model_cp_results"),
                  ("nll_ill_em", "illspec3_em_results"), ("nll_ill_cp", "illspec3_cp_results")]:
    ref = pd.concat([pd.read_csv(f"{FOLD_DIR}/fold{f}/{base}.csv") for f in range(3)]).set_index("subid")["normalized_likelihood"].reindex(subs)
    print(f"  cross-check {key}: max |rebuilt - combined CSV| = {np.abs(out[key].values - ref.values).max():.2e}")

# chance: trial-weighted uniform over the three tasks' action counts
chance = float(sum(np.log(N_ACT[t]) * out[f"nvalid_{t}"].sum() for t in TASKS) / out["nvalid_all"].sum())
out.reset_index().to_csv(f"{D}/per_participant_nll_marginal.csv", index=False)

# per-seed pooled means over seeds present in all three tasks (same subjects)
rows = []
for s, dd in sorted(per_seed_rows.items()):
    if set(dd) != set(TASKS): continue
    common = sorted(set.intersection(*[set(v.index) for v in dd.values()]))
    n = sum(dd[t].loc[common, "nvalid"] for t in TASKS)
    r = {"seed": s, "n_subj": len(common)}
    for c in ("idrnn", "cp_rnn", "vanilla"):
        r[c] = float((sum(dd[t].loc[common, c] * dd[t].loc[common, "nvalid"] for t in TASKS) / n).mean())
    r["cp_minus_idrnn"] = r["cp_rnn"] - r["idrnn"]; r["vanilla_minus_idrnn"] = r["vanilla"] - r["idrnn"]
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{D}/per_seed_nll_marginal.csv", index=False)

keys = ["nll_ill_cp", "nll_ill_em", "nll_cog_cp", "nll_cog_em", "nll_cp_rnn_all", "nll_idrnn_all", "nll_vanilla_all"]
means = {k: float(out[k].mean()) for k in keys}
bfs = {"ill_cp_vs_em": paired_bf(out.nll_ill_cp.values, out.nll_ill_em.values),
       "cog_cp_vs_em": paired_bf(out.nll_cog_cp.values, out.nll_cog_em.values),
       "cp_rnn_vs_idrnn": paired_bf(out.nll_cp_rnn_all.values, out.nll_idrnn_all.values),
       "vanilla_vs_idrnn": paired_bf(out.nll_vanilla_all.values, out.nll_idrnn_all.values),
       "cog_em_vs_idrnn": paired_bf(out.nll_cog_em.values, out.nll_idrnn_all.values)}
success = bool(means["nll_vanilla_all"] < means["nll_idrnn_all"] < means["nll_cog_em"])
summary = {"means": means, "chance": chance, "paired_bf10": bfs, "n_participants": len(out),
           "n_seeds_per_task_fold": n_seeds,
           "latent_gap_cp_minus_idrnn": means["nll_cp_rnn_all"] - means["nll_idrnn_all"],
           "vanilla_minus_idrnn": means["nll_vanilla_all"] - means["nll_idrnn_all"],
           "cog_em_minus_idrnn": means["nll_cog_em"] - means["nll_idrnn_all"],
           "success_idrnn_between_cogEM_and_vanilla": success,
           "per_task_means": {t: {c: float(per_task[t][c].mean()) for c in ("idrnn", "cp_rnn", "vanilla", "cog_em", "cog_cp", "ill_em", "ill_cp")} for t in TASKS}}
json.dump(summary, open(f"{D}/nll_means.json", "w"), indent=2)
print(f"\n=== PER-TASK arm: marginalized held-out NLL, {len(out)} participants, chance {chance:.4f} ===")
for k in keys: print(f"  {k:18s} {means[k]:.4f}")
print(f"  latent gap (CP-RNN − IDRNN) {summary['latent_gap_cp_minus_idrnn']:+.4f}   vanilla − IDRNN {summary['vanilla_minus_idrnn']:+.4f}   cogEM − IDRNN {summary['cog_em_minus_idrnn']:+.4f}")
print("  paired BF10:", {k: f"{v:.3g}" for k, v in bfs.items()})
print(f"  SUCCESS (vanilla < IDRNN < cog EM): {success}")
print(f"Wrote {D}/per_participant_nll_marginal.csv, per_seed_nll_marginal.csv, nll_means.json")
