"""Fig. S7: the exploration axis is DIVA's first principal component in every cohort / extraction scenario and never the RNN's.

PC1 of the pooled, per-seed standardised representations (10 seeds; sign: r >= 0 with the horizon switch rate) correlated with
a  the overall switch rate and  b  the working-memory composite (numbers: two-sided BF10); grey labels: variance explained by PC1.
Input: results/multitask/pc1_axis/pc1_scenarios.csv
Usage: python figures/figS7.py  ->  figures/output/figS7.{pdf,png}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler

from diva.paths import RESULTS, FIGURES
from diva.plotting import MM, relabel, COL_DIVA, COL_RNN, COL_OBSERVED

__all__ = []

plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"], "font.size": 7,
                     "axes.titlesize": 8, "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.prop_cycle": cycler("color", ["#dd9e9e", "#D04C4C", "#f59e57", "#6f6484", "#101e41", "#fccc9b", "#666666"]),
                     "figure.constrained_layout.use": True})
FS_BASE, FS_LABEL, FS_TICK, FS_ANNOT, FS_LETTER, FS_BFNUM = 7, 7, 7, 6, 9, 6
JOURNAL_RC = {"font.size": FS_BASE, "axes.titlesize": FS_BASE, "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
              "legend.fontsize": FS_ANNOT, "mathtext.default": "regular"}
W_FULL = 180 * MM
BAR = dict(edgecolor="black", linewidth=0.4, zorder=2)

def fmt_bf(bf): return f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}")   # figure style (e.g. 7.4e+04)

sc = pd.read_csv(RESULTS / "multitask/pc1_axis/pc1_scenarios.csv", float_precision="round_trip")
# DIVA labels are drawn under the internal name and renamed by relabel() before saving, as in the original: constrained layout keeps the
# margins it computed for the longer first-drawn tick labels, so drawing "DIVA" directly shifts the layout.
ORDER = [("diva", "has_s1_236", "IDRNN z, n = 236", COL_DIVA, 1.0), ("diva", "both_175", "IDRNN z, returners (n = 175)", COL_DIVA, 0.6),
         ("rnn", "mixed_corr_236", "RNN h, all available data (n = 236)", COL_RNN, 1.0), ("rnn", "s1_extract_236", "RNN h, session 1 only (n = 236)", COL_RNN, 0.65),
         ("rnn", "both_full_175", "RNN h, returners, sessions 1+2 (n = 175)", COL_RNN, 0.35)]
rows = [sc[(sc.arch == a) & (sc.regime == r)].iloc[0] for a, r, *_ in ORDER]
PANELS = [("r_sw_all", None, "r (PC1, overall switch rate)"), ("r_WM_composite", "bf_WM_composite", "r (PC1, WM composite)")]

with plt.rc_context(JOURNAL_RC):
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL * 2 / 3, 2.65)); x = np.arange(len(ORDER))
    for ax, (col, bfcol, ylab) in zip(axes, PANELS):
        vals = [float(r[col]) for r in rows]
        for i, ((a, rg, lbl, c, al), v) in enumerate(zip(ORDER, vals)):
            ax.bar(i, v, 0.62, color=c, alpha=al, **BAR)
            if bfcol: ax.text(i, v + 0.012 if v >= 0 else v - 0.012, fmt_bf(float(rows[i][bfcol])), ha="center", va="bottom" if v >= 0 else "top", fontsize=FS_ANNOT,
                              rotation=0, color="#222222")
        ax.axhline(0, color=COL_OBSERVED, lw=0.8); ax.set_xticks(x); ax.set_xticklabels([o[2] for o in ORDER], rotation=30, ha="right"); ax.set_ylabel(ylab)
        lo, hi = min(vals + [0]), max(vals + [0]); ax.set_ylim(lo - 0.16, hi + 0.16)
        for i, r in enumerate(rows): ax.text(i, lo - 0.15, f"{r['var_ratio']:.0%}", ha="center", va="bottom", fontsize=FS_BFNUM, color="#444444")
    axes[0].text(0.98, 0.98, "sign anchor: r ≥ 0 with\nhorizon switching", transform=axes[0].transAxes, ha="right", va="top", fontsize=FS_ANNOT, color="#444444")
    for ax, lett in zip(axes, "ab"): ax.set_title(lett, loc="left", fontweight="bold", fontsize=FS_LETTER)
    relabel(fig)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(FIGURES / f"figS7.{ext}", dpi=600)
