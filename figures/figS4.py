"""Fig. S4: the eight dimensions of the canonical DIVA step-1 embedding (d_z = 8, seed 412) of the Dezfouli et al. participants by diagnostic group.

Each dimension is z-scored across participants; bars = group mean ± s.e.m., dots = participants (|value| > 3.4 not drawn).
Input: results/dezfouli/latents/diva_step1_z_dz8.csv. Usage: python figures/figS4.py  ->  figures/output/figS4.{pdf,png}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from diva.paths import RESULTS, FIGURES
from diva.plotting import nature_colors, MM

__all__ = []

plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans', 'DejaVu Sans'], 'font.size': 8,
                     'axes.titlesize': 8, 'axes.titleweight': 'bold', 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'legend.frameon': False, 'axes.linewidth': 1, 'xtick.major.width': 1, 'ytick.major.width': 1,
                     'axes.spines.top': False, 'axes.spines.right': False})
FS_BASE, FS_LETTER = 7, 9
JOURNAL_RC = {"font.size": FS_BASE, "axes.titlesize": FS_BASE, "axes.labelsize": FS_BASE, "xtick.labelsize": FS_BASE, "ytick.labelsize": FS_BASE,
              "mathtext.default": "regular"}
DIAG_ORDER = ["Healthy", "Depression", "Bipolar"]
COL_GROUP  = {"Healthy": nature_colors["Teal"][3], "Depression": nature_colors["Purple"][3], "Bipolar": nature_colors["Olive"][3]}   # hues unused by model colours
YLIM = 3.4

lat = pd.read_csv(RESULTS / "dezfouli/latents/diva_step1_z_dz8.csv")
M = lat.filter(regex=r"^z\d+$").values.astype(np.float32)   # (participant, d_z); stored as float32 by the model
K = M.shape[1]
g_idx = np.array([DIAG_ORDER.index(d) for d in lat.diag])

with plt.rc_context(JOURNAL_RC):
    NC = -(-K // 2)
    fig, axes = plt.subplots(2, NC, figsize=(180 * MM, 2.15 * 2), layout="constrained", squeeze=False, sharey=True)
    fig.get_layout_engine().set(w_pad=0.02)
    rng_j = np.random.default_rng(7)   # jitter of the participant dots
    axes = axes.ravel()
    for k in range(K):
        ax = axes[k]
        v = (M[:, k] - M[:, k].mean()) / (M[:, k].std() + 1e-12)
        means, sems, xs = [v[g_idx == j].mean() for j in range(3)], [stats.sem(v[g_idx == j]) for j in range(3)], np.arange(3)
        ax.bar(xs, means, color=[COL_GROUP[d] for d in DIAG_ORDER], alpha=0.92, edgecolor="black", linewidth=0.4, zorder=2)
        ax.errorbar(xs, means, yerr=sems, fmt="none", ecolor="#444444", elinewidth=0.6, capsize=0, zorder=3)
        for j in range(3):
            vj = v[g_idx == j]
            ax.scatter(j + rng_j.normal(0, 0.07, len(vj)), vj, s=3, c="black", alpha=0.35, edgecolors="none", zorder=4)
        ax.axhline(0, color="grey", lw=0.4, zorder=1)
        ax.set_title(f"$z_{{{k + 1}}}$", fontsize=FS_BASE, bbox=dict(boxstyle="square,pad=0.25", fc="#e8e8e8", ec="none"))
        ax.set_ylim(-YLIM, YLIM)
        ax.set_xticks(xs); ax.set_xticklabels(DIAG_ORDER, rotation=35, ha="right")
        ax.tick_params(length=2)
        ax.annotate("abcdefghij"[k], xy=(-0.10, 1.14), xycoords="axes fraction", fontweight="bold", fontsize=FS_LETTER)
        if k % NC == 0: ax.set_ylabel("DIVA embedding\n(z-scored)", fontsize=FS_BASE, labelpad=2)
    fig.canvas.draw()   # extra constrained-layout pass: the published figure was drawn once (name relabelling) before saving
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "figS4.png", dpi=600)
    fig.savefig(FIGURES / "figS4.pdf")
