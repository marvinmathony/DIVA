"""Fig. 3: DIVA representations capture diagnostic structure in the Dezfouli et al. bandit data (101 participants, d_z = 8).

a  held-out NLL per trial, mean ± s.e.m. over participants; brackets: paired JZS BF10    (results/dezfouli/heldout_nll/per_participant_nll.csv)
b  diagnosis macro-AUC of DIVA z and dimension-matched RNN h, mean ± s.d. over 1,000 training-set bootstrap resamples; grey markers:
   per-class one-vs-rest AUC; bracket: P(ΔAUC > 0) of the paired resamples                (results/dezfouli/diagnosis_readout/auc_bootstrap.npz)
c  omnibus BF10 (BIC approximation of the one-way ANOVA) of diagnosis -> perseveration, observed and in DIVA roll-outs marginalised over
   environments and decision noise                                                         (results/dezfouli/generative/perseveration.csv)
Usage: python figures/fig3.py  ->  figures/output/fig3.{pdf,png}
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
from diva.plotting import MM, COL_DIVA, COL_CPRNN, COL_RNN, COL_BEST_HIER, COL_BEST_CP, COL_SIMPLIFIED_HIER, COL_SIMPLIFIED_CP, COL_OBSERVED
from diva.stats import paired_ttest, anova

__all__ = []

plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans', 'DejaVu Sans'], 'font.size': 8,
                     'axes.titlesize': 8, 'axes.titleweight': 'bold', 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'legend.frameon': False, 'axes.linewidth': 1, 'xtick.major.width': 1, 'ytick.major.width': 1,
                     'axes.spines.top': False, 'axes.spines.right': False})
FS_BASE, FS_LABEL, FS_TICK, FS_ANNOT, FS_LETTER = 7, 7, 7, 6, 9
JOURNAL_RC = {"font.size": FS_BASE, "axes.titlesize": FS_BASE, "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
              "legend.fontsize": FS_ANNOT, "mathtext.default": "regular"}

DIAG_ORDER  = ['Healthy', 'Depression', 'Bipolar']

def fmt_bf(bf): return f'{bf:.1e}' if bf >= 1000 else (f'{bf:.1f}' if bf >= 10 else f'{bf:.2f}')   # figure style (e.g. 7.5e+05)

def bracket(ax, x1, x2, y, h, txt, fs=FS_ANNOT):
    ax.plot([x1, x2], [y + h, y + h], lw=0.6, c="black")
    ax.text((x1 + x2) / 2, y + h * 1.1, txt, ha="center", va="bottom", fontsize=fs)

df_a = pd.read_csv(RESULTS / "dezfouli/heldout_nll/per_participant_nll.csv")
KEYS_COLS_a = [("nll_simplified_cp", "Simplified CP", COL_SIMPLIFIED_CP), ("nll_simplified_hier", "Simplified hier.", COL_SIMPLIFIED_HIER), ("nll_best_cp", "Best CP", COL_BEST_CP),
               ("nll_best_hier", "Best hier.", COL_BEST_HIER), ("nll_cprnn", "CPRNN", COL_CPRNN), ("nll_diva", "DIVA", COL_DIVA), ("nll_rnn", "RNN", COL_RNN)]

zb = np.load(RESULTS / "dezfouli/diagnosis_readout/auc_bootstrap.npz")
i8 = list(zb["dz"]).index(8)
aucs_i_cls, aucs_v_cls = zb["auc_diva"][i8], zb["auc_rnn"][i8]          # (resample, class) one-vs-rest AUCs
aucs_i_boot, aucs_v_boot = aucs_i_cls.mean(1), aucs_v_cls.mean(1)         # macro-AUC per resample
delta_boot = aucs_i_boot - aucs_v_boot

pers = pd.read_csv(RESULTS / "dezfouli/generative/perseveration.csv")
g_idx = np.array([DIAG_ORDER.index(d) for d in pers.diag])
BARS_C = [("Observed",   anova(pers.perseveration_observed.values.astype(np.float32).astype(float), g_idx)["bf10"],       COL_OBSERVED,  1.00),
          ("Env.+Noise", anova(pers.perseveration_env_noise_marg.values.astype(np.float32).astype(float), g_idx)["bf10"], COL_DIVA, 1.00)]

with plt.rc_context(JOURNAL_RC):
    fig = plt.figure(figsize=(180 * MM, 2.8), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.02, hspace=0, wspace=0)
    gs = fig.add_gridspec(1, 100, wspace=0.0)
    ax_a = fig.add_subplot(gs[0, 0:49])
    ax_b = fig.add_subplot(gs[0, 50:74])
    ax_c = fig.add_subplot(gs[0, 75:100])

    # ---------------------------------------------------------------- a: held-out NLL
    labels_a = [l for _, l, _ in KEYS_COLS_a]
    cols_a   = [c for _, _, c in KEYS_COLS_a]
    means_a  = [df_a[k].mean() for k, _, _ in KEYS_COLS_a]
    sems_a   = [stats.sem(df_a[k].dropna()) for k, _, _ in KEYS_COLS_a]
    xs_a     = np.arange(len(labels_a))
    chance_a = float(np.log(2))
    bf_a = {pair: paired_ttest(df_a[pair[0]], df_a[pair[1]])["bf10"] for pair in [("nll_simplified_cp", "nll_simplified_hier"), ("nll_best_cp", "nll_best_hier"),
                                                                                  ("nll_cprnn", "nll_diva"), ("nll_rnn", "nll_diva"), ("nll_best_hier", "nll_diva")]}
    ax_a.bar(xs_a, means_a, color=cols_a, alpha=0.92, edgecolor="black", linewidth=0.4, zorder=2)
    ax_a.errorbar(xs_a, means_a, yerr=sems_a, fmt="none", ecolor="#444444", elinewidth=0.5, capsize=0, zorder=3)
    h_step_a = 0.05 * (chance_a - min(means_a))
    yb_a = max(means_a) + max(sems_a) + h_step_a
    bracket(ax_a, 0, 1, yb_a - 0.02,                h_step_a * 0.3, fmt_bf(bf_a[("nll_simplified_cp", "nll_simplified_hier")]))
    bracket(ax_a, 2, 3, yb_a - 0.02,                h_step_a * 0.3, fmt_bf(bf_a[("nll_best_cp", "nll_best_hier")]))
    bracket(ax_a, 4, 5, yb_a - 5 * h_step_a - 0.02, h_step_a * 0.3, fmt_bf(bf_a[("nll_cprnn", "nll_diva")]))
    bracket(ax_a, 5, 6, yb_a - 7 * h_step_a - 0.02, h_step_a * 0.3, fmt_bf(bf_a[("nll_rnn", "nll_diva")]))
    bracket(ax_a, 3, 5, yb_a - 9 * h_step_a - 0.02, h_step_a * 0.3, fmt_bf(bf_a[("nll_best_hier", "nll_diva")]))
    ax_a.set_xticks(xs_a); ax_a.set_xticklabels(labels_a, rotation=35, ha="right")
    ax_a.set_ylabel("Avg. NLL")
    ax_a.set_ylim(bottom=min(means_a) - 0.02, top=chance_a + 2 * h_step_a)
    ax_a.tick_params(length=2)

    # ---------------------------------------------------------------- b: diagnosis read-out
    mean_i_b, sd_i_b = float(np.nanmean(aucs_i_boot)), float(np.nanstd(aucs_i_boot, ddof=1))
    mean_v_b, sd_v_b = float(np.nanmean(aucs_v_boot)), float(np.nanstd(aucs_v_boot, ddof=1))
    per_class_mean_i, per_class_mean_v = np.nanmean(aucs_i_cls, axis=0), np.nanmean(aucs_v_cls, axis=0)
    per_class_sd_i,   per_class_sd_v   = np.nanstd(aucs_i_cls, axis=0, ddof=1), np.nanstd(aucs_v_cls, axis=0, ddof=1)
    p_pos_b = float((delta_boot > 0).mean())
    xs_b = np.array([0.0, 1.0])
    ax_b.bar(xs_b, [mean_i_b, mean_v_b], 0.6, color=[COL_DIVA, COL_RNN], edgecolor="black", linewidth=0.4, alpha=0.85, zorder=2)
    ax_b.errorbar(xs_b, [mean_i_b, mean_v_b], yerr=[sd_i_b, sd_v_b], fmt="none", ecolor="#444444", elinewidth=0.5, capsize=1.5, zorder=3)
    for c_, (lab, mk) in enumerate(zip(DIAG_ORDER, ["o", "s", "^"])):
        yv = [per_class_mean_i[c_], per_class_mean_v[c_]]
        ax_b.plot(xs_b, yv, color="#666666", lw=0.8, alpha=0.9, zorder=4)
        ax_b.errorbar(xs_b, yv, yerr=[per_class_sd_i[c_], per_class_sd_v[c_]], fmt="none", ecolor="#666666", elinewidth=0.4, capsize=1.0, alpha=0.7, zorder=4)
        ax_b.scatter(xs_b, yv, marker=mk, s=14, c="#666666", edgecolor="black", linewidth=0.3, zorder=6, label=lab)
    ax_b.legend(loc="upper right", frameon=False, fontsize=FS_ANNOT, handlelength=0.8, title="per-class AUC", title_fontsize=FS_ANNOT,
                borderaxespad=0.2, handletextpad=0.3, labelspacing=0.15)
    ymax_b = max(mean_i_b + sd_i_b, mean_v_b + sd_v_b, per_class_mean_i.max(), per_class_mean_v.max())
    bracket(ax_b, 0, 1, ymax_b + 0.02, 0.02 * 0.3, f"P(ΔAUC>0) = {p_pos_b:.2f}")
    ax_b.set_xticks(xs_b); ax_b.set_xticklabels(["DIVA z", "RNN h"], rotation=35, ha="right")
    ax_b.set_xlim(-0.5, 1.5)
    ax_b.set_ylabel("LOO AUC", labelpad=2)
    ax_b.set_ylim(0.3, 0.95)
    ax_b.tick_params(length=2)

    # ---------------------------------------------------------------- c: omnibus BF10 per simulation schedule
    xs_c = np.arange(len(BARS_C))
    bf_max_c = max(b[1] for b in BARS_C)
    for xi, (lab, bf, col, a) in zip(xs_c, BARS_C):
        ax_c.bar(xi, bf, 0.6, color=col, alpha=a, edgecolor="black", linewidth=0.4, zorder=2)
        ax_c.text(xi, bf + bf_max_c * 0.015, fmt_bf(bf), ha="center", va="bottom", fontsize=FS_ANNOT)
    ax_c.set_ylim(0, bf_max_c * 1.18)
    ax_c.set_xticks(xs_c); ax_c.set_xticklabels([b[0] for b in BARS_C], rotation=35, ha="right")
    ax_c.set_ylabel("Omnibus BF$_{10}$", labelpad=2)
    ax_c.tick_params(length=2)

    for ax, txt in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")]: ax.set_title(txt, loc="left", fontweight="bold", fontsize=FS_LETTER)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig3.png", dpi=600)
    fig.savefig(FIGURES / "fig3.pdf")
