"""Supplementary: held-out NLL with STEP-1 lookup latents (within-participant 80/20 split) — CP RNN (z=0), IDRNN (own step-1 z),
RNN — for synthetic, dezfouli, thalmann. Aesthetic = panel a (Nimbus Sans, palette, SEM, paired JZS BF10 brackets)."""
import logging, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_hex
from scipy import stats
from pingouin import bayesfactor_ttest
from nature_plot_style import relabel
matplotlib.set_loglevel("error"); logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 8,
    "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False, "axes.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False})
def lighten(c, a=0.5): c = np.array(to_rgb(c)); return to_hex(c + (1 - c) * a)
COL_IDRNN = "#132551"; COL_RNN_CP = lighten(COL_IDRNN, 0.2); COL_VANILLA = "#f59e57"
def fmt_bf(bf): return "—" if not np.isfinite(bf) else (f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}"))
def paired_bf(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); m = np.isfinite(a) & np.isfinite(b); return float(bayesfactor_ttest(stats.ttest_rel(a[m], b[m]).statistic, int(m.sum()), paired=True))
def bracket(ax, x1, x2, y, h, txt): ax.plot([x1, x2], [y + h, y + h], lw=0.5, c="black"); ax.text((x1 + x2) / 2, y + h * 1.1, txt, ha="center", va="bottom", fontsize=6)
D = "final_plots/supplementary_plots/wps_nll"; OUT = "final_plots/supplementary_plots/step1_nll_within_participant"
PANELS = [("synthetic", "Synthetic (5 datasets)\nlast 20% of trials held out"), ("dezfouli", "Dezfouli\nlast 20% of each block held out"),
          ("dezfouli_block", "Dezfouli\n2 of 12 blocks held out"), ("thalmann", "Thalmann (3 tasks)\nblocks / last 20% held out")]
KEYS = [("cp_rnn", "CP RNN", COL_RNN_CP), ("idrnn_step1", "IDRNN\n(step-1 z)", COL_IDRNN), ("vanilla", "RNN", COL_VANILLA)]
MM = 1 / 25.4; fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 2.4)); rows = []
for ax, (name, title) in zip(axes, PANELS):
    p = f"{D}/{name}_per_participant.csv"
    if not os.path.exists(p): ax.set_title(title + " (pending)", loc="left"); ax.axis("off"); continue
    d = pd.read_csv(p); xs = np.arange(3); means = [d[k].mean() for k, _, _ in KEYS]; sems = [stats.sem(d[k]) for k, _, _ in KEYS]
    ax.bar(xs, means, color=[c for _, _, c in KEYS], alpha=0.92, edgecolor="black", linewidth=0.5, zorder=2)
    ax.errorbar(xs, means, yerr=sems, fmt="none", ecolor="#444444", elinewidth=0.7, capsize=0, zorder=3)
    bf_cp, bf_van = paired_bf(d.cp_rnn, d.idrnn_step1), paired_bf(d.vanilla, d.idrnn_step1)
    top = max(m + s for m, s in zip(means, sems)); h = 0.06 * (max(means) - min(means) + 0.02)
    bracket(ax, 0, 1, top + h * 0.6, h * 0.3, fmt_bf(bf_cp)); bracket(ax, 1, 2, top + 2.2 * h, h * 0.3, fmt_bf(bf_van))
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in KEYS]); ax.set_title(title, loc="left"); ax.set_ylim(min(means) - 2.5 * h, top + 4.5 * h)
    rows.append(dict(dataset=name, n=len(d), cp_rnn=means[0], idrnn_step1=means[1], vanilla=means[2], sem_cp=sems[0], sem_idrnn=sems[1], sem_vanilla=sems[2], bf_cp_vs_idrnn=bf_cp, bf_vanilla_vs_idrnn=bf_van, gap_vanilla_minus_idrnn=means[2] - means[1]))
axes[0].set_ylabel("Held-out trial NLL per participant")
plt.tight_layout(); os.makedirs(os.path.dirname(OUT), exist_ok=True)
relabel(fig)
for ext in ("png", "pdf", "svg"): fig.savefig(f"{OUT}.{ext}", dpi=600, bbox_inches="tight")
df = pd.DataFrame(rows); df.to_csv(f"{OUT}.csv", index=False)
open(f"{OUT}.md", "w").write("# Held-out NLL with step-1 lookup latents (within-participant 80/20 split)\n\nUnit = participant (seed-averaged); synthetic pools the 5 publication datasets; thalmann combines the three per-task fits trial-weighted. Brackets: paired JZS BF10 (CP RNN vs IDRNN, RNN vs IDRNN).\n\n" + df.to_markdown(index=False, floatfmt=".4f") + "\n")
print(df.to_string(index=False)); print("saved", OUT + ".{png,pdf,svg,csv,md}")
