"""Fig. S6: session coverage is encoded in the RNN's hidden-state average and shapes its read-outs (multi-task data).

a  |r(PC score, has-S2)| per principal component, RNN h averaged over all available data (n = 236) and DIVA z (n = 238); mean ± SD over
   10 seeds, labels: variance explained                                                    (results/multitask/coverage/pc_has_s2_spectrum.npz)
b  LOO decodability of has-S2 (ridge; r between prediction and label, n = 236); numbers: one-sided BF10   (results/multitask/coverage/has_s2_decoding.csv)
c  point-biserial r(trait, has-S2) among session-1 participants; numbers: BF10 of a Welch t-test returners vs non-returners
                                                                                            (results/multitask/traits/trait_targets.csv, demographics/participants.csv)
d  LOO R² of the working-memory composite under two RNN-h extraction regimes, DIVA z as diamonds (n = 175); error bars: SD over 500
   train-resample bootstraps                                         (results/multitask/trait_readout/loo_r2_{all_available_data,session1_extraction}.csv)
Usage: python figures/figS6.py  ->  figures/output/figS6.{pdf,png}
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
from scipy.stats import pearsonr

from diva.paths import RESULTS, FIGURES
from diva.plotting import nature_colors, MM, COL_DIVA, COL_RNN, COL_OBSERVED
from diva.stats import welch_ttest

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
GREY = nature_colors["Grey"][3]
BAR = dict(edgecolor="black", linewidth=0.4, zorder=2)
LBL = {"PANAS_PA": "PANAS +", "BIG5_open": "Openness"}

def fmt_bf(bf): return f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}")   # figure style (e.g. 3.0e+36)
def bf_txt(ax, x, v, bf, dy, fs=FS_BFNUM):
    """BF10 label just beyond the bar, above positive and below negative values."""
    ax.text(x, v + dy if v >= 0 else v - dy, fmt_bf(bf), ha="center", va="bottom" if v >= 0 else "top", fontsize=fs, rotation=0, color="#222222")

MT    = RESULTS / "multitask"
RT    = dict(float_precision="round_trip")
spec  = np.load(MT / "coverage/pc_has_s2_spectrum.npz")
dec   = pd.read_csv(MT / "coverage/has_s2_decoding.csv", **RT).set_index("representation")
tg    = pd.read_csv(MT / "traits/trait_targets.csv", **RT)
part  = pd.read_csv(MT / "demographics/participants.csv")
mixed = pd.read_csv(MT / "trait_readout/loo_r2_all_available_data.csv", **RT).set_index("target")
s1x   = pd.read_csv(MT / "trait_readout/loo_r2_session1_extraction.csv", **RT).set_index("target")
HAS_S1, HAS_S2 = (part.has_s1 == 1).values, (part.has_s2 == 1).values

with plt.rc_context(JOURNAL_RC):
    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 4.95)); (ax_a, ax_b), (ax_c, ax_d) = axes
    # a: coverage content of the principal components
    xa = np.arange(5); w = 0.38; ERR = dict(elinewidth=0.6, ecolor="#444444")
    for a, off, n, col, lab in (("rnn", w / 2, 5, COL_RNN, "RNN h (all available data)"), ("diva", -w / 2, 3, COL_DIVA, "DIVA z")):
        r, s, v = spec[f"abs_r_{a}"].mean(0), spec[f"abs_r_{a}"].std(0), spec[f"var_ratio_{a}"].mean(0)
        ax_a.bar(xa[:n] + off, r, w, yerr=s, color=col, label=lab, error_kw=ERR, capsize=1.2, **BAR)
        for xi, ri, si, vi in zip(xa[:n] + off, r, s, v): ax_a.text(xi, ri + si + 0.02, f"{vi:.0%}", ha="center", va="bottom", rotation=90, fontsize=FS_BFNUM, color="#444444")
    ax_a.set_xticks(xa); ax_a.set_xticklabels([f"PC{j+1}" for j in xa]); ax_a.set_ylabel("|r| (PC score, has-S2)"); ax_a.set_ylim(0, 0.95)
    ax_a.legend(loc="upper right", handlelength=1.0, title="% = variance explained", title_fontsize=FS_ANNOT)
    # b: LOO decodability of the return indicator
    BARS_B = [("RNN h\nall available data", "rnn_all_available_data", COL_RNN, 1.0), ("DIVA z", "diva_z", COL_DIVA, 1.0),
              ("RNN h\nsession 1 only", "rnn_session1_only", COL_RNN, 0.45)]
    for i, (lbl, rep, c, al) in enumerate(BARS_B):
        ax_b.bar(i, dec.pearson_r[rep], 0.6, color=c, alpha=al, **BAR); bf_txt(ax_b, i, dec.pearson_r[rep], dec.bf10_greater[rep], 0.03, fs=FS_ANNOT)
    ax_b.axhline(0, color=COL_OBSERVED, lw=0.8); ax_b.set_xticks(range(3)); ax_b.set_xticklabels([b[0] for b in BARS_B])
    ax_b.set_ylabel("LOO decode of has-S2 (r)"); ax_b.set_ylim(-0.25, 0.95)
    ax_b.text(0.98, 0.98, "has-S2 = returned for session 2\nn = 236; numbers: BF$_{10}$", transform=ax_b.transAxes, ha="right", va="top", fontsize=FS_ANNOT, color="#444444")
    # c: attrition is trait-selective
    T4 = ["PANAS_PA", "BIG5_open"]; rs_c, bf_c = [], []
    for k in T4:
        y = tg[k].values; m = np.isfinite(y) & HAS_S1
        rs_c.append(float(pearsonr(y[m], HAS_S2[m].astype(float))[0])); bf_c.append(welch_ttest(y[m & HAS_S2], y[m & ~HAS_S2])["bf10"])
    xc = np.arange(len(T4)); ax_c.set_xlim(-1, 2); ax_c.bar(xc, rs_c, 0.5, color=GREY, **BAR)
    for xi, v, b in zip(xc, rs_c, bf_c): bf_txt(ax_c, xi, v, b, 0.012, fs=FS_ANNOT)
    ax_c.axhline(0, color=COL_OBSERVED, lw=0.8); ax_c.set_xticks(xc); ax_c.set_xticklabels([LBL[k] for k in T4], rotation=35, ha="right")
    ax_c.set_ylabel("r (trait, has-S2)"); ax_c.set_ylim(-0.36, 0.24)
    ax_c.text(0.02, 0.04, "n = 236: 175 returned, 61 did not\nnumbers: BF$_{10}$, two-sample JZS t", transform=ax_c.transAxes, ha="left", va="bottom", fontsize=FS_ANNOT, color="#444444")
    # d: working-memory read-out under two extraction regimes (WM measured in returners only: all available data = sessions 1+2)
    REG = [(mixed, "sessions 1+2", 1.0), (s1x, "session 1 only", 0.35)]
    for j, (tbl, lbl, al) in enumerate(REG):
        ax_d.bar(j, tbl.rnn_r2["WM_composite"], 0.5, yerr=tbl.rnn_sd["WM_composite"], color=COL_RNN, alpha=al, label=f"RNN h, {lbl}", error_kw=ERR, capsize=1.2, **BAR)
        ax_d.errorbar(j, tbl.diva_r2["WM_composite"], yerr=tbl.diva_sd["WM_composite"], fmt="D", ms=3.0, color=COL_DIVA, elinewidth=0.6, capsize=0, zorder=4,
                      label="DIVA z" if j == 0 else None)
    ax_d.axhline(0, color=COL_OBSERVED, lw=0.8); ax_d.set_xticks(range(len(REG))); ax_d.set_xticklabels([r[1] for r in REG]); ax_d.set_xlim(-0.8, len(REG) - 0.2)
    ax_d.set_ylabel("LOO R² (WM composite)"); ax_d.set_ylim(-0.01, 0.23)
    h, l = ax_d.get_legend_handles_labels(); o = [l.index(f"RNN h, {r[1]}") for r in REG] + [l.index("DIVA z")]
    ax_d.legend([h[i] for i in o], [l[i] for i in o], loc="upper left", ncol=3, handlelength=1.0, columnspacing=0.8,
                title="n = 175 (working memory measured in returners only)", title_fontsize=FS_ANNOT, alignment="left")
    for ax, lett in zip(axes.ravel(), "abcd"): ax.set_title(lett, loc="left", fontweight="bold", fontsize=FS_LETTER)
    fig.canvas.draw()   # the original drew once before saving (model relabelling); constrained layout differs sub-pixel with the number of passes
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(FIGURES / f"figS6.{ext}", dpi=600)
