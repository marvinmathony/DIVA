"""Exploration / working-memory axis (Fig. 4c, 4d, S7; Methods "The exploration/exploitation principal component axis"):
results/multitask/pc1_axis/{diva_pc1_switch_rates.csv, pc1_scenarios.csv}.

Axis = PC1 of the pooled representations: every seed's representation is standardised per dimension across the participants of a scenario,
the 10 seeds are concatenated (participant x seed*dim) and PCA'd (10 components); the sign is fixed so that r(PC1, horizon switch rate) >= 0.
diva_pc1 = the axis of DIVA's step-1 embeddings over all 238 participants (Fig. 4c, d). Switch rate = fraction of consecutive scored choices
within a block that differ, pooled over all blocks (overall) or horizon blocks. pc1_scenarios: the same axis for DIVA z (session-1
participants, returners) and the RNN hidden state (all available data, session 1 only, returners with both sessions), with r against the
overall / horizon switch rates and the working-memory composite (two-sided JZS BF10). Trait CSV read with the pandas default parser, as originally.

Inputs:  runs/multitask/representations/t012_{diva_z,rnn_h_all,rnn_h_s1}.npy (representations.py), data/processed/multitask/sub_t012_full/
         {c_train,task_ids_per_block}.npy, results/multitask/traits/trait_targets.csv, data/raw (cohort).
Compute: CPU, seconds.
Usage:   python analysis/multitask/pc1_axis.py [--out results/multitask] [--rep runs/multitask/representations] [--traits ...] [--data ...]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from pingouin import bayesfactor_pearson
from scipy.stats import pearsonr
from sklearn.decomposition import PCA

from analysis.multitask.common import MT, PROC, REP, load_rep, participants, switch_rates

__all__ = ["rr", "pc1", "main"]

def rr(a, b):
    """Pearson r and n over the finite pairs."""
    m = np.isfinite(a) & np.isfinite(b); return float(pearsonr(a[m], b[m])[0]), int(m.sum())

def pc1(reps, sel, sw_hor):
    """Sign-anchored PC1 of the pooled, per-seed standardised representations.

    Args:
        reps (np.ndarray): (seed, participant, dim).
        sel (np.ndarray): participants of the scenario (participant,) bool.
        sw_hor (np.ndarray): horizon switch rate (participant,).
    Returns:
        tuple: PC1 scores (n_sel,) and its explained-variance ratio.
    """
    X = np.hstack([(Z[sel] - Z[sel].mean(0)) / (Z[sel].std(0) + 1e-9) for Z in reps]); pca = PCA(n_components=min(10, X.shape[1])).fit(X)
    v = pca.transform(X)[:, 0]
    return (-v if rr(v, sw_hor[sel])[0] < 0 else v), pca.explained_variance_ratio_[0]

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(MT)); ap.add_argument("--rep", default=str(REP))
    ap.add_argument("--traits", default=str(MT / "traits" / "trait_targets.csv")); ap.add_argument("--data", default=str(PROC)); a = ap.parse_args(argv)
    p, tg = participants(), pd.read_csv(a.traits); sw_all, sw_hor = switch_rates(a.data)
    has_s1 = (p.has_s1 == 1).values; both = has_s1 & (p.has_s2 == 1).values; everyone = np.ones(len(p), bool)
    Z, Hall, Hs1, Hclean = (load_rep("t012", k, a.rep) for k in ("diva_z", "rnn_h_all", "rnn_h_s1", "rnn_h_clean"))
    out = Path(a.out) / "pc1_axis"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(subid=p.subid, diva_pc1=pc1(Z, everyone, sw_hor)[0].astype(float), switch_rate_all=sw_all, switch_rate_horizon=sw_hor)).to_csv(
        out / "diva_pc1_switch_rates.csv", index=False)
    rows = []
    for arch, regime, R, sel in (("diva", "has_s1_236", Z, has_s1), ("diva", "both_175", Z, both), ("rnn", "mixed_corr_236", Hclean, has_s1),
                                 ("rnn", "s1_extract_236", Hs1, has_s1), ("rnn", "both_full_175", Hall, both)):
        v, var = pc1(R, sel, sw_hor); r_wm, n_wm = rr(v, tg.WM_composite.values.astype(float)[sel])
        rows.append(dict(arch=arch, regime=regime, n=int(sel.sum()), var_ratio=float(var), r_sw_hor=rr(v, sw_hor[sel])[0], r_sw_all=rr(v, sw_all[sel])[0],
                         r_WM_composite=r_wm, bf_WM_composite=float(bayesfactor_pearson(r_wm, n_wm))))
    pd.DataFrame(rows).to_csv(out / "pc1_scenarios.csv", index=False)

if __name__ == "__main__":
    main()
