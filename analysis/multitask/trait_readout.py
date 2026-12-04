"""Leave-one-out read-out of the 14 trait measures (Fig. 4b, S6d; Tables S3 4b, S4 S6d; SI coverage section):
results/multitask/trait_readout/{loo_r2_session1_extraction.csv, loo_r2_all_available_data.csv, loo_r2_returners_both_sessions.csv}.

Representations of the full-cohort 3-task pool (10 seeds): DIVA's step-1 embedding z and the RNN hidden state averaged over session-1 blocks
(session1_extraction, Fig. 4b) or over all available data (all_available_data, Fig. S6d; the DIVA columns are the same units as in the
session-1 file). Cohort per measure: session-1 participants with a finite score. Per unit: seed-averaged LOO R^2, one-sided JZS BF10, permutation
p (common.canonical_unit) and the SD of a B = 500 training-set bootstrap (common.boot_unit). Bootstrap generator seeds as in the original runs:
numpy SeedSequence(0).spawn(28) over (measure, DIVA / RNN) for the session-1 file and SeedSequence(7).spawn(14) over the measures for the
RNN all-available-data columns. Returners file: PANAS+, PANAS-, curiosity and openness among the 175 participants with both sessions, RNN averaged
over both sessions and DIVA (no bootstrap). The trait CSV is read with the pandas default parser, as originally.

Inputs:  runs/multitask/representations/t012_{diva_z,rnn_h_all,rnn_h_s1}.npy (representations.py), results/multitask/traits/trait_targets.csv.
Compute: CPU. Point estimates and permutation tests: about 5 min. Bootstrap: about 70 core-minutes per unit (42 units; 1.5 h with
         --n_jobs 32). --first k computes only bootstrap replicates 0..k-1 and writes them to OUT/trait_readout/bootstrap_prefix.npz
         instead of the CSVs (check of the generator stream).
Usage:   python analysis/multitask/trait_readout.py [--n_jobs 32] [--out results/multitask] [--rep runs/multitask/representations] [--first k]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.multitask.common import MT, REP, TRAITS, boot_unit, canonical_unit, load_rep, participants

__all__ = ["RETURNERS", "units", "main"]

RETURNERS = ["PANAS_PA", "PANAS_NA", "CEI", "BIG5_open"]   # the coverage-related measures (SI coverage section)

def units(tg, Z, Hs1, Hclean, Hall, has_s1, both):
    """Read-out units: list of (file, arch, measure, representation stack, cohort mask, bootstrap seed or None)."""
    sel = lambda k, m: m & np.isfinite(tg[k].values.astype(float))
    ss0, ss7 = iter(np.random.SeedSequence(0).spawn(2 * len(TRAITS))), iter(np.random.SeedSequence(7).spawn(len(TRAITS)))
    out = [("s1x", a, k, R, sel(k, has_s1), next(ss0)) for k in TRAITS for a, R in (("diva", Z), ("rnn", Hs1))]
    out += [("all", "rnn", k, Hclean, sel(k, has_s1), next(ss7)) for k in TRAITS]
    out += [("both", a, k, R, sel(k, both), None) for k in RETURNERS for a, R in (("rnn", Hall), ("diva", Z))]
    return out

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(MT)); ap.add_argument("--rep", default=str(REP))
    ap.add_argument("--traits", default=str(MT / "traits" / "trait_targets.csv")); ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--B", type=int, default=500); ap.add_argument("--first", type=int, default=None); a = ap.parse_args(argv)
    p, tg = participants(), pd.read_csv(a.traits); has_s1 = (p.has_s1 == 1).values; both = has_s1 & (p.has_s2 == 1).values
    U = units(tg, *(load_rep("t012", k, a.rep) for k in ("diva_z", "rnn_h_s1", "rnn_h_clean", "rnn_h_all")), has_s1, both)
    out = Path(a.out) / "trait_readout"; out.mkdir(parents=True, exist_ok=True); y = lambda k, m: tg[k].values.astype(float)[m]
    boots = Parallel(n_jobs=a.n_jobs)(delayed(boot_unit)([Zs[m] for Zs in R], y(k, m), ss, a.B, a.first) for f, arch, k, R, m, ss in U if ss is not None)
    if a.first:
        np.savez(out / "bootstrap_prefix.npz", **{f"{f}_{arch}_{k}": b for (f, arch, k, *_), b in zip([u for u in U if u[5] is not None], boots)}); return
    sd = {(f, arch, k): float(np.nanstd(b)) for (f, arch, k, *_), b in zip([u for u in U if u[5] is not None], boots)}
    can = dict(zip([u[:3] for u in U], Parallel(n_jobs=a.n_jobs)(delayed(canonical_unit)([Zs[m] for Zs in R], y(k, m)) for f, arch, k, R, m, ss in U)))
    row = lambda k, rf: dict(target=k, n=can[("s1x", "diva", k)]["n"], diva_r2=can[("s1x", "diva", k)]["r2"], rnn_r2=can[(rf, "rnn", k)]["r2"],
                             diva_sd=sd[("s1x", "diva", k)], rnn_sd=sd[(rf, "rnn", k)], diva_bf10=can[("s1x", "diva", k)]["bf10_greater"],
                             rnn_bf10=can[(rf, "rnn", k)]["bf10_greater"], diva_perm_p=can[("s1x", "diva", k)]["perm_p"], rnn_perm_p=can[(rf, "rnn", k)]["perm_p"])
    for rf, name in (("s1x", "loo_r2_session1_extraction.csv"), ("all", "loo_r2_all_available_data.csv")): pd.DataFrame([row(k, rf) for k in TRAITS]).to_csv(out / name, index=False)
    pd.DataFrame([dict(arch=arch, trait=k, n=c["n"], r2=c["r2"], pearson_r=c["r"], bf10_greater=c["bf10_greater"], perm_p=c["perm_p"])
                  for (f, arch, k), c in can.items() if f == "both"]).to_csv(out / "loo_r2_returners_both_sessions.csv", index=False)

if __name__ == "__main__":
    main()
