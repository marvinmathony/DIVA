"""Supplementary Fig. S1: predictive value of the step-1 embeddings on held-out trials of the training participants.

Held-out NLL per trial of CPRNN (z = 0), the step-1 model (CPRNN conditioned on the participant's own embedding) and the unconstrained RNN,
fitted on the remaining trials. Panels: simulated data (5 datasets, last 40 of 200 trials), Dezfouli et al. (last 20 % of each block;
2 of 12 blocks), multi-task data (three tasks combined trial-weighted). Brackets: paired JZS BF10.
Inputs: results/{synthetic,dezfouli,multitask}/within_participant/. Usage: python figures/figS1.py -> figures/output/figS1.{pdf,png}
"""
import logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from pingouin import bayesfactor_ttest
from scipy import stats

from diva.paths import RESULTS, FIGURES
from diva.plotting import relabel, MM, COL_DIVA, COL_CPRNN, COL_RNN

__all__ = ["PANELS"]

matplotlib.set_loglevel("error"); logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 8,
                     "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False, "axes.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False})
def fmt_bf(bf): return "—" if not np.isfinite(bf) else (f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}"))
def paired_bf(a, b): return float(bayesfactor_ttest(stats.ttest_rel(a, b).statistic, len(a), paired=True))
def bracket(ax, x1, x2, y, h, txt): ax.plot([x1, x2], [y + h, y + h], lw=0.5, c="black"); ax.text((x1 + x2) / 2, y + h * 1.1, txt, ha="center", va="bottom", fontsize=6)

PANELS = [("synthetic/within_participant/per_participant_nll.csv", "Synthetic (5 datasets)\nlast 20% of trials held out"),
          ("dezfouli/within_participant/last20_per_participant_nll.csv", "Dezfouli et al.\nlast 20% of each block held out"),
          ("dezfouli/within_participant/heldout_blocks_per_participant_nll.csv", "Dezfouli et al.\n2 of 12 blocks held out"),
          ("multitask/within_participant/per_participant_nll.csv", "Witte et al. (3 tasks)\nblocks / last 20% held out")]
KEYS = [("CPRNN", "CP RNN", COL_CPRNN), ("step1_model", "Step-1\nmodel", COL_DIVA), ("RNN", "RNN", COL_RNN)]   # relabel() -> paper names


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 2.4))
    for ax, (path, title) in zip(axes, PANELS):
        d = pd.read_csv(RESULTS / path); xs = np.arange(3); means = [d[k].mean() for k, _, _ in KEYS]; sems = [stats.sem(d[k]) for k, _, _ in KEYS]
        ax.bar(xs, means, color=[c for _, _, c in KEYS], alpha=0.92, edgecolor="black", linewidth=0.5, zorder=2)
        ax.errorbar(xs, means, yerr=sems, fmt="none", ecolor="#444444", elinewidth=0.7, capsize=0, zorder=3)
        top = max(m + s for m, s in zip(means, sems)); h = 0.06 * (max(means) - min(means) + 0.02)
        bracket(ax, 0, 1, top + h * 0.6, h * 0.3, fmt_bf(paired_bf(d.CPRNN, d.step1_model)))
        bracket(ax, 1, 2, top + 2.2 * h, h * 0.3, fmt_bf(paired_bf(d.RNN, d.step1_model)))
        ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in KEYS]); ax.set_title(title, loc="left"); ax.set_ylim(min(means) - 2.5 * h, top + 4.5 * h)
    axes[0].set_ylabel("Held-out trial NLL per participant")
    plt.tight_layout()
    relabel(fig)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(FIGURES / f"figS1.{ext}", dpi=600, bbox_inches="tight")
