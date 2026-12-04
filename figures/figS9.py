"""Fig. S9: every decoding analysis of the main text as a function of the latent dimensionality d_z (grey band: published d_z).

Full-cohort models retrained with only d_z changed; the RNN is not retrained and its hidden state is projected to d_z principal components
inside every read-out fold (dim-matched).
a  simulated data: LOO R^2 of the learning rate on 200 held-out agents (per dataset: mean over 5 seeds), mean ± s.e.m. over 10 datasets;
   numbers: paired JZS BF10 DIVA vs. RNN                                              (results/synthetic/dz_ablation/alpha_decoding.csv)
b  simulated data: |r| between the learning rate and PC1 of DIVA's latent             (same file)
c  simulated data: environment decoding accuracy (canonical seed per dataset; chance 1/3)   (results/synthetic/dz_ablation/env_decoding.csv)
d  Dezfouli et al.: diagnosis macro-AUC, mean ± s.d. over 1,000 training-set resamples; numbers: P(ΔAUC > 0)
                                                                                       (results/dezfouli/diagnosis_readout/auc_bootstrap.npz)
e  multi-task data: LOO R^2 of the working-memory composite ± training-set bootstrap s.d.   (results/multitask/dz_ablation/wm_readout.csv)
f  multi-task data: Pearson r of the cross-seed PC1 of DIVA's latent with working memory and switch rate; RNN h PC1 as horizontal lines
                                                       (results/multitask/dz_ablation/{pc1_correlations.csv, rnn_pc1_reference.csv})
Usage: python figures/figS9.py  ->  figures/output/figS9.{pdf,png}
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
from diva.plotting import nature_colors, MM, COL_DIVA, COL_RNN, COL_OBSERVED
from diva.stats import paired_ttest

__all__ = []

Z, ZD, ZE = [1, 2, 3, 5, 8], [1, 2, 3, 5, 8, 10, 12], [1, 2, 3, 5, 8, 10, 12, 15]   # d_z grids: simulated + multi-task PC1, Dezfouli, multi-task read-out
X = np.arange(len(Z)); PUB = dict(synthetic=1, dezfouli=8, multitask=3)
COL_CP = "#132551"; FS_BASE, FS_ANNOT, FS_LETTER = 6, 5, 8
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1, "legend.frameon": False,
                     "figure.constrained_layout.use": True, "font.size": FS_BASE, "axes.titlesize": FS_BASE, "axes.labelsize": FS_BASE,
                     "xtick.labelsize": FS_BASE, "ytick.labelsize": FS_BASE, "legend.fontsize": FS_ANNOT, "mathtext.default": "regular"})

def fmt_bf(bf): return f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}")   # figure style (e.g. 1.0e+03)

def line(ax, y, sd, col, label, ls="-", mk="o", dx=0.0):
    y, sd = np.asarray(y, float), np.asarray(sd, float); X = np.arange(len(y))
    ax.errorbar(X + dx, y, yerr=sd, fmt=mk, ls=ls, color=col, ms=3, lw=1.1, elinewidth=0.7, capsize=1.5, label=label, zorder=3)

def frame(ax, letter, title, ylabel, pub, zs=Z):
    X = np.arange(len(zs)); ax.axvspan(X[zs.index(pub)] - 0.3, X[zs.index(pub)] + 0.3, color="#eeeeee", zorder=0)
    ax.set_xticks(X); ax.set_xticklabels([str(z) for z in zs]); ax.set_xlabel("$d_z$"); ax.set_ylabel(ylabel, labelpad=2)
    ax.set_title(title, loc="center", fontweight="normal", fontsize=FS_BASE); ax.set_xlim(-0.5, len(zs) - 0.5)
    ax.text(-0.28, 1.08, letter, transform=ax.transAxes, fontsize=FS_LETTER, fontweight="bold", va="top")

fig = plt.figure(figsize=(180 * MM, 4.2)); axs = fig.subplots(2, 3).ravel()

# ---------------------------------------------------------------- a, b: simulated learning-rate decoding
per = pd.read_csv(RESULTS / "synthetic/dz_ablation/alpha_decoding.csv").groupby(["dz", "arch", "dataset"]).agg(
    r2=("r2", "mean"), r_pc1=("r_pc1", lambda v: np.abs(v).mean())).reset_index()
q = {z: per[per.dz == z].pivot(index="dataset", columns="arch", values="r2") for z in Z}
ia, isd = [q[z].diva.mean() for z in Z], [q[z].diva.sem() for z in Z]
va, vsd = [q[z].rnn.mean() for z in Z], [q[z].rnn.sem() for z in Z]
bfs = [paired_ttest(q[z].diva.values, q[z].rnn.values)["bf10"] for z in Z]
pr  = [per[(per.dz == z) & (per.arch == "diva")].r_pc1.mean() for z in Z]
prsd = [per[(per.dz == z) & (per.arch == "diva")].r_pc1.sem() for z in Z]
ax = axs[0]; frame(ax, "a", "Simulated data: learning rate", "LOO $R^2$ (α)", PUB["synthetic"])
line(ax, ia, isd, COL_DIVA, "DIVA z"); line(ax, va, vsd, COL_RNN, "RNN h (dim-matched)", ls="--", mk="s")
top = np.max(np.asarray(ia) + np.asarray(isd))
for i in range(len(Z)): ax.text(X[i], top + 0.04, fmt_bf(bfs[i]), ha="center", fontsize=FS_ANNOT, color="#333333")
ax.axhline(0, color=COL_OBSERVED, lw=0.6, ls=":"); ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.1))
ax.set_ylim(min(-0.05, np.min(np.asarray(va) - np.asarray(vsd)) - 0.05), top + 0.14)
ax = axs[1]; frame(ax, "b", "Simulated data: latent–α correlation", "|r| (PC1 of z, α)", PUB["synthetic"])
line(ax, pr, prsd, COL_DIVA, "DIVA z"); ax.set_ylim(0, 1)

# ---------------------------------------------------------------- c: simulated environment decoding
env = pd.read_csv(RESULTS / "synthetic/dz_ablation/env_decoding.csv")
e = {z: env[env.dz == z].pivot_table(index="dataset", columns="model", values="accuracy") for z in Z}
ax = axs[2]; frame(ax, "c", "Simulated data: environment", "Decoding accuracy", PUB["synthetic"])
line(ax, [e[z].diva_z.mean() for z in Z], [e[z].diva_z.sem() for z in Z], COL_DIVA, "DIVA z")
line(ax, [e[z].cprnn_h.mean() for z in Z], [e[z].cprnn_h.sem() for z in Z], COL_CP, "CPRNN h (dim-matched)", ls=":", mk="^")
line(ax, [e[z].rnn_h.mean() for z in Z], [e[z].rnn_h.sem() for z in Z], COL_RNN, "RNN h (dim-matched)", ls="--", mk="s")
ax.axhline(1 / 3, color=COL_OBSERVED, lw=0.6, ls=":"); ax.legend(loc="lower right"); ax.set_ylim(0.0, 0.95)

# ---------------------------------------------------------------- d: Dezfouli diagnosis read-out
c = np.load(RESULTS / "dezfouli/diagnosis_readout/auc_bootstrap.npz")
a_, v_ = c["auc_diva"].mean(-1), c["auc_rnn"].mean(-1)   # macro-AUC (d_z, resample)
di, dv = np.nanmean(a_, 1), np.nanmean(v_, 1)
dis, dvs = np.nanstd(a_, 1, ddof=1), np.nanstd(v_, 1, ddof=1)
pd_ = np.nanmean(a_ - v_ > 0, 1)
assert list(c["dz"]) == ZD
ax = axs[3]; frame(ax, "d", "Dezfouli et al.: diagnosis (numbers: P(ΔAUC > 0))", "Macro-AUC", PUB["dezfouli"], ZD)
line(ax, di, dis, COL_DIVA, "DIVA z"); line(ax, dv, dvs, COL_RNN, "RNN h (dim-matched)", ls="--", mk="s")
top = np.max(di + dis)
for i in range(len(ZD)): ax.text(i, top + 0.012, f"{pd_[i]:.2f}", ha="center", fontsize=FS_ANNOT, color="#333333")
ax.legend(loc="lower left"); ax.set_ylim(0.45, top + 0.05)

# ---------------------------------------------------------------- e: multi-task working-memory read-out
w = pd.read_csv(RESULTS / "multitask/dz_ablation/wm_readout.csv").set_index("dz").loc[ZE]
ax = axs[4]; frame(ax, "e", "Multi-task data: working-memory read-out", "LOO $R^2$ (WM composite)", PUB["multitask"], ZE)
line(ax, w.diva_r2, w.diva_sd, COL_DIVA, "DIVA z")
line(ax, w.rnn_r2, w.rnn_sd, COL_RNN, "RNN h (dim-matched)", ls="--", mk="s")
ax.axhline(0, color=COL_OBSERVED, lw=0.6, ls=":"); ax.set_ylim(-0.085, 0.17); ax.legend(loc="lower right")

# ---------------------------------------------------------------- f: multi-task PC1 axis
pc = pd.read_csv(RESULTS / "multitask/dz_ablation/pc1_correlations.csv").pivot(index="dz", columns="target", values="r").loc[Z]
ref = pd.read_csv(RESULTS / "multitask/dz_ablation/rnn_pc1_reference.csv").iloc[0]
ax = axs[5]; frame(ax, "f", "Multi-task data: PC1 axis", "Pearson r with PC1", PUB["multitask"])
line(ax, pc.WM_composite, [0] * len(Z), COL_DIVA, "WM, DIVA z", mk="^")
line(ax, pc.switch_rate, [0] * len(Z), nature_colors["Grey"][3], "switch rate, DIVA z", ls=":", mk="s")
ax.axhline(ref.r_wm_composite, color=COL_RNN, lw=1.1, ls="--", label="WM, RNN h", zorder=2)   # RNN not retrained: independent of d_z
ax.axhline(ref.r_switch_rate, color=COL_RNN, lw=1.1, ls=":", label="switch rate, RNN h", zorder=2)
ax.axhline(0, color=COL_OBSERVED, lw=0.6, ls=":"); ax.set_ylim(-0.6, 1.35)
hl = dict(zip(*ax.get_legend_handles_labels()[::-1])); order = ["WM, DIVA z", "switch rate, DIVA z", "WM, RNN h", "switch rate, RNN h"]
ax.legend([hl[k] for k in order], order, loc="upper center", ncol=2, columnspacing=0.6, handlelength=1.3, borderaxespad=0.2)

FIGURES.mkdir(parents=True, exist_ok=True)
fig.canvas.draw()   # same sequence of constrained-layout passes as the published figure (relabel draw, then pdf, then png)
fig.savefig(FIGURES / "figS9.pdf")
fig.savefig(FIGURES / "figS9.png", dpi=600)
