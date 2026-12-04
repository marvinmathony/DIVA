"""Fig. 4: by accumulating evidence across tasks, DIVA discovers dimensions of individual differences (multi-task data, 238 participants).

a  held-out NLL per trial of models fitted per task, mean ± s.e.m.; brackets: paired JZS BF10       (results/multitask/heldout_nll/per_participant_nll_pertask.csv)
b  LOO R² of 14 questionnaire / working-memory measures from DIVA z and dimension-matched RNN h       (results/multitask/trait_readout/loo_r2_session1_extraction.csv)
c  Pearson r of each measure with PC1 of the pooled DIVA representations; numbers: two-sided BF10    (results/multitask/pc1_axis/diva_pc1_switch_rates.csv,
d  PC1 against the overall switch rate                                                                 results/multitask/traits/trait_targets.csv)
e  working-memory composite LOO R² against the number of training tasks                             (results/multitask/datascaling/wm_readout_session1_extraction.csv)
f  r(2-armed regret, horizon first-free-choice regret): observed and DIVA roll-outs marginalised over environments and noise; error bars:
   s.d. of a subject bootstrap (B = 2,000); bracket: paired JZS t-test on z-score products            (results/multitask/generative/regret_per_participant.csv)
Usage: python figures/fig4.py  ->  figures/output/fig4.{pdf,png}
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
from scipy import stats

from diva.paths import RESULTS, FIGURES
from diva.plotting import MM, COL_DIVA, COL_CPRNN, COL_RNN, COL_BEST_HIER, COL_BEST_CP, COL_SIMPLIFIED_HIER, COL_SIMPLIFIED_CP, COL_OBSERVED
from diva.stats import paired_ttest, pearson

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


def fmt_bf(bf): return f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}")   # figure style (e.g. 1.2e+14)

def bracket(ax, x1, x2, y, h, txt, fs=FS_ANNOT):
    ax.plot([x1, x2], [y + h, y + h], lw=0.6, c="black")
    ax.text((x1 + x2) / 2, y + h * 1.1, txt, ha="center", va="bottom", fontsize=fs)

PERSONALITY = ["PANAS_PA", "PANAS_NA", "STICSA", "PHQ", "CEI", "BIG5_open"]
COMPOSITE   = ["AxDep", "posMood", "negMood", "Exp"]
WM_KEYS     = ["WM_composite", "WM_OS", "WM_SS", "WM_WMU"]
ALL_KEYS    = PERSONALITY + COMPOSITE + WM_KEYS
LBL = {"PANAS_PA": "PANAS +", "PANAS_NA": "PANAS −", "STICSA": "STICSA", "PHQ": "PHQ", "CEI": "CEI", "BIG5_open": "Openness", "AxDep": "Anx/Dep",
       "posMood": "pos mood", "negMood": "neg mood", "Exp": "Exploration", "WM_composite": "WM comp", "WM_OS": "WM OS", "WM_SS": "WM SS", "WM_WMU": "WM upd"}

MT  = RESULTS / "multitask"
RT  = dict(float_precision="round_trip")
nll = pd.read_csv(MT / "heldout_nll/per_participant_nll_pertask.csv", **RT)
tg  = pd.read_csv(MT / "traits/trait_targets.csv", **RT)
pcs = pd.read_csv(MT / "pc1_axis/diva_pc1_switch_rates.csv", **RT)
loo = pd.read_csv(MT / "trait_readout/loo_r2_session1_extraction.csv", **RT).set_index("target").reindex(ALL_KEYS)
ds  = pd.read_csv(MT / "datascaling/wm_readout_session1_extraction.csv", **RT)
reg = pd.read_csv(MT / "generative/regret_per_participant.csv", **RT)
zc  = pcs.diva_pc1.values.astype(np.float32)   # the PCA scores were computed (and fitted below) in float32
sw  = pcs.switch_rate_all.values
def corr_n(y): m = np.isfinite(zc) & np.isfinite(y); r = pearson(zc[m], y[m]); return r["r"], r["n"], r["bf10"]

with plt.rc_context(JOURNAL_RC):
    fig = plt.figure(figsize=(W_FULL, 3.9))
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0])
    gs0 = outer[0].subgridspec(1, 100, wspace=0.0)
    ax_nll = fig.add_subplot(gs0[0, 0:45])
    ax_loo = fig.add_subplot(gs0[0, 48:100])
    gs1 = outer[1].subgridspec(1, 100, wspace=0.0)
    ax_trait = fig.add_subplot(gs1[0, 0:32])
    ax_sw    = fig.add_subplot(gs1[0, 33:51])
    ax_scale = fig.add_subplot(gs1[0, 52:76])
    ax_reg   = fig.add_subplot(gs1[0, 77:100])

    # -------- a: held-out NLL; chance = trial-weighted log(#actions): 2-armed 2, restless 4, horizon 2 --------
    chance = float(sum(np.log(k) * nll[f"nvalid_{t}"].sum() for t, k in (("t0", 2), ("t1", 4), ("t2", 2))) / nll["nvalid_all"].sum())
    MODELS = [("nll_simplified_cp", "Simplified CP", COL_SIMPLIFIED_CP), ("nll_simplified_hier", "Simplified hier.", COL_SIMPLIFIED_HIER), ("nll_best_cp", "Best CP", COL_BEST_CP),
              ("nll_best_hier", "Best hier.", COL_BEST_HIER), ("nll_cprnn", "CPRNN", COL_CPRNN), ("nll_diva", "DIVA", COL_DIVA), ("nll_rnn", "RNN", COL_RNN)]
    keys = [k for k, _, _ in MODELS]
    means = [nll[k].mean() for k in keys]; sems = [stats.sem(nll[k]) for k in keys]; xs = np.arange(len(MODELS))
    bf = lambda a, b: paired_ttest(nll[a], nll[b])["bf10"]
    ax_nll.bar(xs, means, color=[c for _, _, c in MODELS], alpha=0.92, edgecolor="black", linewidth=0.5, zorder=2)
    ax_nll.errorbar(xs, means, yerr=sems, fmt="none", ecolor="#444444", elinewidth=0.7, capsize=0, zorder=3)
    ax_nll.axhline(chance, ls=":", color=COL_OBSERVED, lw=1.2, zorder=1)
    ymax = max(means) + max(sems); h_step = 0.05 * (chance - min(means)); yb = ymax + h_step
    bracket(ax_nll, 0, 1, yb - 0.02, h_step * 0.3, fmt_bf(bf("nll_simplified_cp", "nll_simplified_hier")))
    bracket(ax_nll, 2, 3, yb - 0.02, h_step * 0.3, fmt_bf(bf("nll_best_cp", "nll_best_hier")))
    bracket(ax_nll, 4, 5, yb - 3 * h_step - 0.02, h_step * 0.3, fmt_bf(bf("nll_cprnn", "nll_diva")))
    bracket(ax_nll, 5, 6, yb - h_step * 1.8 - 0.02, h_step * 0.3, fmt_bf(bf("nll_rnn", "nll_diva")))
    bracket(ax_nll, 3, 5, yb - 0.85 * h_step - 0.02, h_step * 0.3, fmt_bf(bf("nll_best_hier", "nll_diva")))
    ax_nll.set_xticks(xs); ax_nll.set_xticklabels([l for _, l, _ in MODELS], rotation=35, ha="right")
    ax_nll.set_ylabel("Avg. NLL"); ax_nll.set_ylim(bottom=0.5, top=0.76)

    # -------- f: generative cross-task regret; target = horizon regret on the first free choice, both horizon conditions pooled --------
    yv_ = reg.regret_horizon.values; R1 = reg.regret_2armed_observed.values; R4 = reg.regret_2armed_diva.values
    recs = []; rng = np.random.default_rng(1)
    for xx, col in ((R1, COL_OBSERVED), (R4, COL_DIVA)):
        m = np.isfinite(xx) & np.isfinite(yv_); xv, yv = xx[m], yv_[m]; nbt = len(xv)
        r = pearson(xv, yv); boots = np.empty(2000)
        for i in range(2000):
            idx = rng.integers(0, nbt, nbt); boots[i] = np.corrcoef(xv[idx], yv[idx])[0, 1]
        recs.append(dict(color=col, r=r["r"], boots=boots, bf=r["bf10"]))
    xs = np.arange(len(recs)); heights = [r["r"] for r in recs]; sd_err = [float(np.std(r["boots"])) for r in recs]
    for xi, r in zip(xs, recs): ax_reg.bar(xi, r["r"], 0.6, color=r["color"], alpha=1.0, edgecolor="black", linewidth=0.5, zorder=2)
    ax_reg.errorbar(xs, heights, yerr=sd_err, fmt="none", ecolor="#444444", elinewidth=0.7, capsize=0, zorder=3)
    y_top = float(np.nanpercentile(np.concatenate([r["boots"] for r in recs]), 99)) + 0.04
    for xi, r in zip(xs, recs): ax_reg.text(xi, y_top, fmt_bf(r["bf"]), ha="center", fontsize=FS_ANNOT, color="#333333")
    mm = np.isfinite(R1) & np.isfinite(yv_) & np.isfinite(R4)
    zs = lambda a: (a - a.mean()) / (a.std() + 1e-12)
    bf_cmp = paired_ttest(zs(R1[mm]) * zs(yv_[mm]), zs(R4[mm]) * zs(yv_[mm]))["bf10"]
    bracket(ax_reg, 0, len(recs) - 1, y_top + 0.06, 0.03, fmt_bf(bf_cmp))
    ax_reg.axhline(0, color="grey", lw=0.5, zorder=1); ax_reg.set_xticks(xs)
    ax_reg.set_xticklabels(["Observed", "Env.+Noise Marg."], rotation=25, ha="right")
    ax_reg.set_ylabel("Pearson r (bandit → horizon)", labelpad=2)
    ax_reg.set_ylim(min(0, min(heights)) - 0.05, y_top + 0.26)

    # -------- b: LOO R² (RNN h averaged over session-1 blocks only) --------
    x = np.arange(len(ALL_KEYS)); w = 0.38
    for off, a, col, lab in ((-w / 2, "diva", COL_DIVA, "DIVA z (3-dim)"), (w / 2, "rnn", COL_RNN, "RNN h (dim-matched)")):
        ax_loo.bar(x + off, loo[f"{a}_r2"].values, w, yerr=loo[f"{a}_sd"].values, color=col, edgecolor="black", linewidth=0.4, capsize=1.5,
                   error_kw=dict(elinewidth=0.7, ecolor="#444444"), label=lab, zorder=2)
    ax_loo.axhline(0, color=COL_OBSERVED, lw=0.8, zorder=1)
    for xb in (len(PERSONALITY) - .5, len(PERSONALITY) + len(COMPOSITE) - .5): ax_loo.axvline(xb, color="grey", lw=.5, ls=":", alpha=.5)
    ax_loo.set_xticks(x); ax_loo.set_xticklabels([LBL[k] for k in ALL_KEYS], rotation=45, ha="right")
    ax_loo.set_ylabel("LOO $R^2$"); ax_loo.legend(loc="upper left")

    # -------- c: r(PC1, measure) for the 14 measures --------
    ce = [corr_n(tg[k].values) for k in ALL_KEYS]; r_e = np.array([c[0] for c in ce])
    ax_trait.bar(x, r_e, 0.6, color=COL_DIVA, edgecolor="black", linewidth=0.4, zorder=2)
    ax_trait.axhline(0, color=COL_OBSERVED, lw=0.8)
    for i, (v, c) in enumerate(zip(r_e, ce)):
        ax_trait.text(x[i], v + (0.02 if v >= 0 else -0.02), fmt_bf(c[2]), ha="center", rotation=90, va="bottom" if v >= 0 else "top", fontsize=FS_BFNUM,
                      color="#222222")
    for xb in (len(PERSONALITY) - .5, len(PERSONALITY) + len(COMPOSITE) - .5): ax_trait.axvline(xb, color="grey", lw=.5, ls=":", alpha=.5)
    ax_trait.set_xticks(x); ax_trait.set_xticklabels([LBL[k] for k in ALL_KEYS], rotation=60, ha="right")
    ax_trait.set_ylim(min(r_e) - 0.46, max(r_e) + 0.24); ax_trait.set_ylabel("Pearson r with PC1")

    # -------- d: PC1 against the overall switch rate --------
    rd = pearson(zc, sw)
    ax_sw.scatter(zc, sw, s=8, color=COL_DIVA, alpha=0.5, edgecolors="none", zorder=2)
    bb = np.polyfit(zc, sw, 1); xs2 = np.linspace(zc.min(), zc.max(), 50)
    ax_sw.plot(xs2, bb[0] * xs2 + bb[1], "r:", lw=1.2, zorder=3)
    ax_sw.text(0.04, 0.96, f"r = {rd['r']:.2f}\n{fmt_bf(rd['bf10'])}", transform=ax_sw.transAxes, va="top", ha="left", fontsize=FS_ANNOT)
    ax_sw.set_xlabel("PC1"); ax_sw.set_ylabel("Switch rate")

    # -------- e: WM-composite read-out by number of training tasks (small: task constellations, large: mean over constellations) --------
    for a, col, off, ls, mk, lab in (("diva", COL_DIVA, -0.12, "-", "o", "DIVA z"), ("rnn", COL_RNN, +0.12, "--", "s", "RNN h\n(dim-matched)")):
        da = ds[ds.arch == a]; mx, my = [], []
        for K in (1, 2, 3):
            ck = da[da.ntasks == K].reset_index(drop=True); m = len(ck)
            for j in range(m):
                ax_scale.errorbar(K + off + (j - (m - 1) / 2) * 0.06, ck.canonical_r2[j], yerr=ck.boot_sd[j], fmt=mk, ms=3, color=col, alpha=0.45,
                                  elinewidth=0.6, capsize=1.2, zorder=2)
            mx.append(K + off); my.append(float(ck.canonical_r2.mean()))
        ax_scale.plot(mx, my, ls=ls, color=col, lw=1.5, zorder=3)
        ax_scale.plot(mx[:2], my[:2], ls="none", marker=mk, color=col, ms=5, zorder=4, label=lab)
    ax_scale.axhline(0, color=COL_OBSERVED, lw=.6, ls=":")
    ax_scale.set_xticks([1, 2, 3]); ax_scale.set_xlabel("# training tasks")
    ax_scale.set_ylabel("WM composite LOO $R^2$"); ax_scale.set_ylim(top=0.32)
    ax_scale.legend(loc="upper left", fontsize=FS_ANNOT)

    for ax, lett in ((ax_nll, "a"), (ax_loo, "b"), (ax_trait, "c"), (ax_sw, "d"), (ax_scale, "e"), (ax_reg, "f")):
        ax.set_title(lett, loc="left", fontweight="bold", fontsize=FS_LETTER)
    fig.canvas.draw()   # the original drew once before saving (model relabelling); constrained layout differs sub-pixel with the number of passes
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig4.png", dpi=600)
    fig.savefig(FIGURES / "fig4.pdf")
