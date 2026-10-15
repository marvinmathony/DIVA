"""Aggregate per-(fold, seed) Dezfouli held-out CSVs (eval_matched_pair_heldout.py) into the published
panel-a schema: subid, diag, nll_ill_cp, nll_ill_em, nll_cog_cp, nll_cog_em, nll_vanilla, nll_idrnn, nll_cp_rnn.
RNN columns = seed-averaged per subject (each subject in exactly one fold's test set); diag, cognitive
and vanilla columns are carried over from --ref (they do not depend on the IDRNN).
  python aggregate_dezfouli_marginal.py --marg <dir with fold*_seed*.csv> --out <dir> [--ref <published csv>]"""
import argparse, glob, os
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--marg", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ref", default="final_plots/dezfouli_z3_full/per_participant_nll.csv"); a = ap.parse_args()
frames = [pd.read_csv(p) for p in sorted(glob.glob(f"{a.marg}/fold*_seed*.csv"))]
if not frames: raise SystemExit(f"no CSVs in {a.marg}")
mg = pd.concat(frames, ignore_index=True); seeds = sorted(mg.seed.unique())
ps = mg.groupby("subid")[["nll", "nll_cp_rnn"]].mean().rename(columns={"nll": "nll_idrnn"}).reset_index()
ref = pd.read_csv(a.ref)
out = ref[["subid", "diag", "nll_ill_cp", "nll_ill_em", "nll_cog_cp", "nll_cog_em", "nll_vanilla"]].merge(ps, on="subid", how="inner")
assert len(out) == len(ref) == len(ps), f"subject sets differ: ref {len(ref)} vs new {len(ps)}"
os.makedirs(a.out, exist_ok=True); out.to_csv(f"{a.out}/per_participant_nll.csv", index=False)
rows = [dict(seed=s, n_folds=mg[mg.seed == s].fold.nunique(), idrnn=mg[mg.seed == s].nll.mean(), cp_rnn=mg[mg.seed == s].nll_cp_rnn.mean()) for s in seeds]
pd.DataFrame(rows).to_csv(f"{a.out}/per_seed_nll.csv", index=False)
print(f"{len(frames)} CSVs, seeds {len(seeds)}, folds {sorted(mg.fold.unique())}, {len(out)} subjects")
for k in ("nll_ill_cp", "nll_ill_em", "nll_cog_cp", "nll_cog_em", "nll_cp_rnn", "nll_idrnn", "nll_vanilla"): print(f"  {k:12s} {out[k].mean():.4f}")
print(f"  latent gap CP−IDRNN {out.nll_cp_rnn.mean()-out.nll_idrnn.mean():+.4f}; vanilla−IDRNN {out.nll_vanilla.mean()-out.nll_idrnn.mean():+.4f}\nwrote {a.out}/per_participant_nll.csv")
