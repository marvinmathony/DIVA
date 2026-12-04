"""Fig. S10: held-out predictive performance (Figs 2a, 3a, 4a) as a function of the latent dimensionality d_z (grey band: published d_z).

DIVA and its CPRNN (z = 0) are retrained at every d_z; the RNN and the best hierarchical cognitive model do not depend on d_z (horizontal lines).
Points: mean ± s.e.m. over datasets (a) or participants (b, c); numbers below the DIVA points: paired JZS BF10 of DIVA at that d_z vs. DIVA at
the published d_z.
a  simulated data: NLL summed over 200 trials on the 200 held-out agents (5 seeds per dataset)  (results/synthetic/dz_ablation/heldout_nll_dz.csv)
b  Dezfouli et al.: NLL per trial of held-out participants (10 seeds per fold)                 (results/dezfouli/dz_ablation/heldout_nll_dz.csv)
c  multi-task data: NLL per trial of held-out participants, pooled over the three tasks        (results/multitask/dz_ablation/heldout_nll_dz.csv)
Usage: python figures/figS10.py  ->  figures/output/figS10.{pdf,png}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from diva.paths import RESULTS, FIGURES
from diva.plotting import MM, lighten, COL_DIVA, COL_RNN, COL_BEST_HIER, COL_OBSERVED
from diva.stats import paired_ttest

__all__ = []

PUB = dict(synthetic=1, dezfouli=8, multitask=3)
ZS  = dict(synthetic=[1, 2, 3, 5, 8], dezfouli=[1, 2, 3, 5, 8, 10, 12], multitask=[1, 2, 3, 5, 8])
FS_BASE, FS_ANNOT, FS_LETTER = 6, 5, 8
COL_CP = lighten(COL_DIVA, 0.45)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"], "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 1, "legend.frameon": False, "figure.constrained_layout.use": True, "font.size": FS_BASE,
                     "axes.titlesize": FS_BASE, "axes.labelsize": FS_BASE, "xtick.labelsize": FS_BASE, "ytick.labelsize": FS_BASE, "legend.fontsize": FS_ANNOT,
                     "mathtext.default": "regular"})

def fmt_bf(bf): return f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}")   # figure style (e.g. 4.4e+04)

TITLES = dict(synthetic=("a", "Simulated data", "Held-out NLL (sum over 200 trials)"), dezfouli=("b", "Dezfouli et al.", "Held-out NLL per trial"),
              multitask=("c", "Multi-task data", "Held-out NLL per trial"))
fig = plt.figure(figsize=(180 * MM, 2.7)); axs = fig.subplots(1, 3, width_ratios=[len(ZS[ds]) for ds in TITLES])   # equal d_z tick spacing across panels
for ax, ds in zip(axs, TITLES):
    t = pd.read_csv(RESULTS / f"{ds}/dz_ablation/heldout_nll_dz.csv")
    zs = ZS[ds]; X = np.arange(len(zs)); letter, title, ylab = TITLES[ds]
    idrnn, idrnn_sem = np.array([t[f"nll_diva_dz{z}"].mean() for z in zs]), np.array([t[f"nll_diva_dz{z}"].sem() for z in zs])
    cp_rnn, cp_rnn_sem = np.array([t[f"nll_cprnn_dz{z}"].mean() for z in zs]), np.array([t[f"nll_cprnn_dz{z}"].sem() for z in zs])
    ref = t[f"nll_diva_dz{PUB[ds]}"]
    bf_pub = {z: paired_ttest(ref, t[f"nll_diva_dz{z}"])["bf10"] for z in zs if z != PUB[ds]}
    ax.axvspan(X[zs.index(PUB[ds])] - 0.3, X[zs.index(PUB[ds])] + 0.3, color="#eeeeee", zorder=0)
    ax.errorbar(X, idrnn, yerr=idrnn_sem, fmt="o-", color=COL_DIVA, ms=3, lw=1.1, elinewidth=0.7, capsize=1.5, label="DIVA", zorder=4)
    ax.errorbar(X, cp_rnn, yerr=cp_rnn_sem, fmt="^:", color=COL_CP, ms=3, lw=1.1, elinewidth=0.7, capsize=1.5, label="CPRNN", zorder=3)
    ax.axhline(t.nll_rnn.mean(), color=COL_RNN, lw=1.2, ls="--", label="RNN", zorder=2)
    ax.axhline(t.nll_best_hier.mean(), color=COL_BEST_HIER, lw=1.0, ls="-.", label="Best hier.", zorder=2)
    if ds == "synthetic": ax.axhline(t.nll_true_model.mean(), color=COL_OBSERVED, lw=0.8, ls=":", label="true model", zorder=1)
    top = np.max(np.r_[idrnn + idrnn_sem, cp_rnn + cp_rnn_sem]); rng = top - min(np.min(idrnn - idrnn_sem), t.nll_rnn.mean())
    for i, z in enumerate(zs):
        if z in bf_pub: ax.text(X[i], idrnn[i] - idrnn_sem[i] - 0.04 * rng, fmt_bf(bf_pub[z]), ha="center", va="top", fontsize=FS_ANNOT, color="#333333")
    ax.set_xticks(X); ax.set_xticklabels([str(z) for z in zs]); ax.set_xlabel("$d_z$"); ax.set_ylabel(ylab, labelpad=2); ax.set_xlim(-0.5, len(zs) - 0.5)
    ax.set_title(title, loc="center", fontweight="normal", fontsize=FS_BASE)
    ax.text(-0.28, 1.08, letter, transform=ax.transAxes, fontsize=FS_LETTER, fontweight="bold", va="top")
H, L = {}, []
for ax in axs:
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in H: H[l] = h; L.append(l)
fig.legend([H[l] for l in L], L, loc="lower center", ncol=len(L), bbox_to_anchor=(0.5, 0.0), fontsize=FS_ANNOT, frameon=False)
fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.94))   # keep the panels above the shared legend and below the panel letters

FIGURES.mkdir(parents=True, exist_ok=True)
fig.canvas.draw()   # same sequence of constrained-layout passes as the published figure (relabel draw, then pdf, then png)
fig.savefig(FIGURES / "figS10.pdf", bbox_inches=None)
fig.savefig(FIGURES / "figS10.png", bbox_inches=None, dpi=600)
