"""Panel-a figures for the PER-TASK arm (single-task IDRNN/RNN fits aggregated like the
per-task cognitive models). Mirrors thalmann_results.ipynb cell 3 (palette, helpers,
layout) so the output is a drop-in for the journal figure's panel a.
  panel_a_heldout_nll_pertask.{png,pdf} — all tasks combined (7 bars + paired-BF brackets)
  supp_pertask_nll_by_task.{png,pdf}    — one subplot per task (2-armed / restless / horizon FFC)
"""
import os, json, logging
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.colors import to_rgb, to_hex
try:
    from pingouin import bayesfactor_ttest
except Exception:
    bayesfactor_ttest = None
from nature_plot_style import nature_colors
matplotlib.set_loglevel("error"); logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False})

D = os.environ.get("PT_AGG_OUT", "final_plots/thalmann_z3_pertask_pooled")
def lighten(color, amount=0.5):
    c = np.array(to_rgb(color)); return to_hex(c + (np.array([1, 1, 1]) - c) * amount)
COL_Q_EM = "#6f64842c"; COL_Q_CP = lighten(COL_Q_EM, 0.4); COL_FQ_CP = "#dd9e9e"; COL_FQ_EM = "#D04C4C"
COL_IDRNN = "#132551"; COL_RNN_CP = lighten(COL_IDRNN, 0.2); COL_VANILLA = "#f59e57"; COL_TRUE = nature_colors["Grey"][5]
def fmt_bf(bf):
    if bf is None or not np.isfinite(bf): return "—"
    return f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}")
def paired_bf(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); m = np.isfinite(a) & np.isfinite(b)
    if bayesfactor_ttest is None or m.sum() < 3: return float("nan")
    return float(bayesfactor_ttest(stats.ttest_rel(a[m], b[m]).statistic, int(m.sum()), paired=True))
def bracket(ax, x1, x2, y, h, txt):
    ax.plot([x1, x2], [y + h, y + h], lw=0.5, c="black"); ax.text((x1 + x2) / 2, y + h * 1.1, txt, ha="center", va="bottom", fontsize=6)

df = pd.read_csv(f"{D}/per_participant_nll_marginal.csv"); S = json.load(open(f"{D}/nll_means.json"))
KEYS = [("nll_ill_cp", "Ill-spec. CP", COL_Q_CP), ("nll_ill_em", "Ill-spec. EM", COL_Q_EM),
        ("nll_cog_cp", "Cog model CP", COL_FQ_CP), ("nll_cog_em", "Cog model EM", COL_FQ_EM),
        ("nll_cp_rnn_all", "CP RNN", COL_RNN_CP), ("nll_idrnn_all", "IDRNN", COL_IDRNN), ("nll_vanilla_all", "RNN", COL_VANILLA)]

def panel(ax, d, suffix, chance, brackets=True):
    keys = [k if suffix == "" else k.replace("_all", "") + suffix for k, _, _ in KEYS]
    means = [d[k].mean() for k in keys]; sems = [stats.sem(d[k].dropna()) for k in keys]; xs = np.arange(len(keys))
    ax.bar(xs, means, color=[c for _, _, c in KEYS], alpha=0.92, edgecolor="black", linewidth=0.5, zorder=2)
    ax.errorbar(xs, means, yerr=sems, fmt="none", ecolor="#444444", elinewidth=0.7, capsize=0, zorder=3)
    ax.axhline(chance, ls=":", color=COL_TRUE, lw=1.2, zorder=1)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in KEYS], rotation=35, ha="right")
    if brackets:
        bf = lambda i, j: fmt_bf(paired_bf(d[keys[i]], d[keys[j]]))
        ymax = max(means) + max(sems); h = 0.05 * max(chance - min(means), 0.05); yb = ymax + h
        bracket(ax, 0, 1, yb - 0.02, h * 0.3, bf(0, 1)); bracket(ax, 2, 3, yb - 0.02, h * 0.3, bf(2, 3))
        bracket(ax, 4, 5, yb - 3 * h - 0.02, h * 0.3, bf(4, 5)); bracket(ax, 5, 6, yb - 1.9 * h - 0.02, h * 0.3, bf(6, 5))
        bracket(ax, 3, 5, yb - 0.85 * h - 0.02, h * 0.3, bf(3, 5))
    return means

fig, ax = plt.subplots(figsize=(3.6, 2.3))
means = panel(ax, df, "", S["chance"])
ax.set_ylabel("Avg. Trial NLL per Participant"); ax.set_ylim(bottom=min(means) - 0.05, top=S["chance"] + 0.08)
ax.set_title("a (per-task fits)", loc="left")
plt.tight_layout(); plt.savefig(f"{D}/panel_a_heldout_nll_pertask.png", dpi=600, bbox_inches="tight"); plt.savefig(f"{D}/panel_a_heldout_nll_pertask.pdf", bbox_inches="tight")

TASKS = [("t0", "2-armed bandit", np.log(2)), ("t1", "Restless bandit", np.log(4)), ("t2", "Horizon (first free choice)", np.log(2))]
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.4))
for ax, (t, lab, ch) in zip(axes, TASKS):
    m = panel(ax, df, f"_{t}", ch); ax.set_title(lab, loc="left"); ax.set_ylim(bottom=min(m) - 0.05, top=ch + 0.08)
axes[0].set_ylabel("Avg. Trial NLL per Participant")
plt.tight_layout(); plt.savefig(f"{D}/supp_pertask_nll_by_task.png", dpi=600, bbox_inches="tight"); plt.savefig(f"{D}/supp_pertask_nll_by_task.pdf", bbox_inches="tight")
print("saved", f"{D}/panel_a_heldout_nll_pertask.png", "and", f"{D}/supp_pertask_nll_by_task.png")
