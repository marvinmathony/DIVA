"""Working-memory read-out by number of training tasks (Fig. 4e, S8; SI task-scaling paragraph):
results/multitask/datascaling/{wm_readout_session1_extraction.csv, wm_readout_both_sessions.csv}.

For each task constellation (t0, t1, t2, t01, t02, t12, t012; 10 seeds per architecture) the WM composite is read out with the LOO ridge
read-out of common.py from DIVA's step-1 embedding and from the RNN hidden state averaged over session-1 blocks (Fig. 4e) or over all available
data (Fig. S8; returners: both sessions). Cohort: session-1 participants with all three span scores and finite representations in every pool
(n = 175). Point = seed-averaged LOO R^2; error bar = SD of B = 500 training-set bootstrap replicates. Bootstrap generator seeds as in the
original run: numpy SeedSequence(0).spawn(28) over (group, architecture, constellation) for the groups (openness, wm), of which the wm half is
used. Targets from diva.data.multitask.load_traits (computed in memory, as originally).

Inputs:  runs/multitask/representations/{sub}_{diva_z,rnn_h_all,rnn_h_s1}.npy for the 7 constellations (representations.py), data/raw.
Compute: CPU. Point estimates: about 3 min. Bootstrap: about 80 core-minutes per (architecture, constellation, extraction) unit (28 units;
         1.5 h with --n_jobs 28). --first k computes only bootstrap replicates 0..k-1 and writes them to OUT/datascaling/bootstrap_prefix.npz
         instead of the CSVs.
Usage:   python analysis/multitask/datascaling.py [--n_jobs 32] [--out results/multitask] [--rep runs/multitask/representations] [--first k]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from diva.data.multitask import load_traits
from analysis.multitask.common import MT, REP, SUBSETS, boot_unit, canonical_unit, load_rep, participants

__all__ = ["NTASK", "WM", "main"]

NTASK = {"t0": 1, "t1": 1, "t2": 1, "t01": 2, "t02": 2, "t12": 2, "t012": 3}
WM    = ["WM_composite", "WM_WMU", "WM_SS"]   # cohort: all three spans scored

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(MT)); ap.add_argument("--rep", default=str(REP)); ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--B", type=int, default=500); ap.add_argument("--first", type=int, default=None); a = ap.parse_args(argv)
    p = participants(); tg = load_traits(p.subid.values); out = Path(a.out) / "datascaling"; out.mkdir(parents=True, exist_ok=True)
    seeds = dict(zip([(g, ar, s) for g in ("openness", "wm") for ar in ("diva", "rnn") for s in SUBSETS], np.random.SeedSequence(0).spawn(28)))
    for ext, rnn_kind in (("session1_extraction", "rnn_h_s1"), ("both_sessions", "rnn_h_clean")):
        reps = {(ar, s): load_rep(s, k, a.rep) for s in SUBSETS for ar, k in (("diva", "diva_z"), ("rnn", rnn_kind))}
        m = (p.has_s1 == 1).values & np.isfinite(tg[WM].values).all(1) & np.all([np.isfinite(R).all(2).all(0) for R in reps.values()], axis=0)
        y = tg.WM_composite.values[m]; keys = [(ar, s) for ar in ("diva", "rnn") for s in SUBSETS]
        boots = Parallel(n_jobs=a.n_jobs)(delayed(boot_unit)([Z[m] for Z in reps[k]], y, seeds[("wm", *k)], a.B, a.first) for k in keys)
        if a.first: np.savez(out / f"bootstrap_prefix_{ext}.npz", **{f"{ar}_{s}": b for (ar, s), b in zip(keys, boots)}); continue
        can = Parallel(n_jobs=a.n_jobs)(delayed(canonical_unit)([Z[m] for Z in reps[k]], y) for k in keys)
        pd.DataFrame([dict(arch=ar, subset=s, ntasks=NTASK[s], n=int(m.sum()), canonical_r2=c["r2"], boot_sd=float(np.nanstd(b)))
                      for (ar, s), c, b in zip(keys, can, boots)]).to_csv(out / f"wm_readout_{ext}.csv", index=False)

if __name__ == "__main__":
    main()
