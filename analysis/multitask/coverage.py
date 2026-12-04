"""Session-coverage confound (Fig. S6a, b; Table S4 S6a/b): results/multitask/coverage/{pc_has_s2_spectrum.npz, has_s2_decoding.csv}.

Spectrum (S6a): per seed, PCA of the centred representation and |r(PC score, has-S2)| for the first components: the RNN hidden state averaged
over all available data (session-1 participants, n = 236, 5 PCs) and DIVA's step-1 embedding (all 238 participants, 3 PCs). This reproduces the
published values bit-exactly; the step that originally wrote the RNN part no longer existed. Decoding (S6b): LOO ridge read-out of has-S2 (as a
0/1 target) among the session-1 participants from the seed-averaged predictions of each representation; r = point-biserial correlation of
prediction and label, with one- and two-sided JZS BF10.

Inputs:  runs/multitask/representations/t012_{diva_z,rnn_h_all,rnn_h_s1}.npy (representations.py), data/raw (cohort).
Compute: CPU, about a minute.
Usage:   python analysis/multitask/coverage.py [--out results/multitask] [--rep runs/multitask/representations]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from pingouin import bayesfactor_pearson
from scipy.stats import pearsonr
from sklearn.decomposition import PCA

from analysis.multitask.common import MT, REP, load_rep, loo_yhat, participants, r2

__all__ = ["spectrum", "has_s2_decoding", "main"]

def spectrum(R, sel, s2, k):
    """|r(PC score, has-S2)| and explained-variance ratio of the first k PCs, per seed: two arrays (seed, k)."""
    rc, vr = [], []
    for Z in R:
        X = Z[sel] - Z[sel].mean(0); p = PCA(n_components=k).fit(X); sc = p.transform(X)
        vr.append(p.explained_variance_ratio_); rc.append([abs(pearsonr(sc[:, j], s2[sel])[0]) for j in range(k)])
    return np.array(rc), np.array(vr)

def has_s2_decoding(R, s1, s2):
    """LOO decodability of has-S2 among the session-1 participants: dict n, pearson_r, r2, bf10_greater, bf10_twosided."""
    y = s2[s1]; yh = np.mean([loo_yhat(Z[s1], y) for Z in R], axis=0); r = float(pearsonr(y, yh)[0]); n = int(s1.sum())
    return dict(n=n, pearson_r=r, r2=float(r2(y, yh)), bf10_greater=float(bayesfactor_pearson(r, n, alternative="greater")),
                bf10_twosided=float(bayesfactor_pearson(r, n)))

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(MT)); ap.add_argument("--rep", default=str(REP)); a = ap.parse_args(argv)
    p = participants(); s1, s2 = (p.has_s1 == 1).values, p.has_s2.values.astype(float)
    Z, Hs1, Hclean = (load_rep("t012", k, a.rep) for k in ("diva_z", "rnn_h_s1", "rnn_h_clean"))
    out = Path(a.out) / "coverage"; out.mkdir(parents=True, exist_ok=True)
    (rr, vr), (rd, vd) = spectrum(Hclean, s1, s2, 5), spectrum(Z, np.ones(len(p), bool), s2, 3)
    np.savez(out / "pc_has_s2_spectrum.npz", abs_r_rnn=rr, var_ratio_rnn=vr, abs_r_diva=rd, var_ratio_diva=vd)
    reps = (("rnn_all_available_data", Hclean), ("diva_z", Z), ("rnn_session1_only", Hs1))
    pd.DataFrame([dict(representation=k, **has_s2_decoding(R, s1, s2)) for k, R in reps]).to_csv(out / "has_s2_decoding.csv", index=False)

if __name__ == "__main__":
    main()
