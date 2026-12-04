"""Fig. S8: task scaling of the working-memory read-out (as Fig. 4e) with the RNN hidden state averaged over both sessions (returners, n = 175).

Small symbols: seed-averaged LOO R² of the WM composite per task constellation, error bars: SD over 500 train-resample bootstraps;
lines / large symbols: mean over constellations.
Input: results/multitask/datascaling/wm_readout_both_sessions.csv
Usage: python figures/figS8.py  ->  figures/output/figS8.{pdf,png}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler

from diva.paths import RESULTS, FIGURES
from diva.plotting import MM, COL_DIVA, COL_RNN, COL_OBSERVED

__all__ = []

plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"], "font.size": 7,
                     "axes.titlesize": 8, "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.prop_cycle": cycler("color", ["#dd9e9e", "#D04C4C", "#f59e57", "#6f6484", "#101e41", "#fccc9b", "#666666"]),
                     "figure.constrained_layout.use": True})
FS_BASE, FS_LABEL, FS_TICK, FS_ANNOT = 7, 7, 7, 6
JOURNAL_RC = {"font.size": FS_BASE, "axes.titlesize": FS_BASE, "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
              "legend.fontsize": FS_ANNOT, "mathtext.default": "regular"}

ds = pd.read_csv(RESULTS / "multitask/datascaling/wm_readout_both_sessions.csv", float_precision="round_trip")

with plt.rc_context(JOURNAL_RC):
    fig, ax = plt.subplots(1, 1, figsize=(180 * MM / 3, 2.3))
    for a, col, off, ls, mk, lab in (("diva", COL_DIVA, -0.12, "-", "o", "DIVA z"), ("rnn", COL_RNN, +0.12, "--", "s", "RNN h (dim-matched)")):
        da = ds[ds.arch == a]; mx, my = [], []
        for K in (1, 2, 3):
            ck = da[da.ntasks == K].reset_index(drop=True); m = len(ck)
            for j in range(m):
                ax.errorbar(K + off + (j - (m - 1) / 2) * 0.06, ck.canonical_r2[j], yerr=ck.boot_sd[j], fmt=mk, ms=3, color=col, alpha=0.45, elinewidth=0.6,
                            capsize=1.2, zorder=2)
            mx.append(K + off); my.append(float(ck.canonical_r2.mean()))
        ax.plot(mx, my, ls=ls, color=col, lw=1.5, zorder=3); ax.plot(mx[:2], my[:2], ls="none", marker=mk, color=col, ms=5, zorder=4, label=lab)
    ax.axhline(0, color=COL_OBSERVED, lw=.6, ls=":"); ax.set_xticks([1, 2, 3]); ax.set_xlabel("# training tasks"); ax.set_ylabel("WM composite LOO R²")
    ax.set_title("RNN h from both sessions (returners, n = 175)", loc="center", fontweight="normal", fontsize=FS_ANNOT, color="#444444")
    ax.set_ylim(top=0.32); ax.legend(loc="upper left", handlelength=1.0)
    fig.canvas.draw()   # the original drew once before saving (model relabelling); constrained layout differs sub-pixel with the number of passes
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(FIGURES / f"figS8.{ext}", dpi=600)
