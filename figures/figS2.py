"""Fig. S2: held-out NLL of CPRNN, DIVA and RNN trained separately per task versus jointly on all three tasks of the multi-task data
(same 238 participants and evaluated trials: all 2-armed and restless trials, horizon first free choice; per-task averages trial-weighted).
Bars: mean ± s.e.m. over participants; brackets: paired JZS BF10, joint vs per task.
Inputs: results/multitask/pertask_vs_joint/per_participant_nll_{pertask_untempered,joint}.csv
Usage: python figures/figS2.py  ->  figures/output/figS2.{pdf,png}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats

from diva.paths import RESULTS, FIGURES
from diva.plotting import MM, COL_DIVA, COL_CPRNN, COL_RNN
from diva.stats import paired_ttest

__all__ = []

plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"], "font.size": 7,
                     "axes.titlesize": 8, "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False})
def fmt_bf(bf): return f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}")   # figure style (e.g. 1.0e+20)
def bracket(ax, x1, x2, y, h, txt):
    ax.plot([x1, x2], [y + h, y + h], lw=0.5, c="black"); ax.text((x1 + x2) / 2, y + h * 1.1, txt, ha="center", va="bottom", fontsize=6)

D  = RESULTS / "multitask/pertask_vs_joint"
pt = pd.read_csv(D / "per_participant_nll_pertask_untempered.csv", float_precision="round_trip")
jt = pd.read_csv(D / "per_participant_nll_joint.csv", float_precision="round_trip")
MODELS = [("nll_cprnn", "CPRNN", COL_CPRNN), ("nll_diva", "DIVA", COL_DIVA), ("nll_rnn", "RNN", COL_RNN)]

fig, ax = plt.subplots(figsize=(89 * MM, 2.4)); w = 0.38; xs = np.arange(len(MODELS))
for i, (k, lab, col) in enumerate(MODELS):
    for j, (d, alpha) in enumerate(((pt, 0.92), (jt, 0.45))):
        ax.bar(xs[i] + (j - 0.5) * w, d[k].mean(), w, color=col, alpha=alpha, edgecolor="black", linewidth=0.5, zorder=2)
        ax.errorbar(xs[i] + (j - 0.5) * w, d[k].mean(), yerr=stats.sem(d[k]), fmt="none", ecolor="#444444", elinewidth=0.7, capsize=0, zorder=3)
    top = max(pt[k].mean() + stats.sem(pt[k]), jt[k].mean() + stats.sem(jt[k]))
    bracket(ax, xs[i] - w / 2, xs[i] + w / 2, top + 0.006, 0.004, fmt_bf(paired_ttest(jt[k], pt[k])["bf10"]))
ax.set_xticks(xs); ax.set_xticklabels([lab for _, lab, _ in MODELS])
ax.set_ylabel("Avg. Trial NLL per Participant")
lo = min(min(pt[k].mean(), jt[k].mean()) for k, _, _ in MODELS); hi = max(max(pt[k].mean(), jt[k].mean()) for k, _, _ in MODELS)
ax.set_ylim(lo - 0.03, hi + 0.045)
ax.legend(handles=[Patch(facecolor="#666666", alpha=0.92, edgecolor="black", linewidth=0.5, label="trained per task"),
                   Patch(facecolor="#666666", alpha=0.45, edgecolor="black", linewidth=0.5, label="trained jointly (3 tasks)")],
          loc="upper right", handlelength=1.2, borderaxespad=0.3)
plt.tight_layout()
fig.canvas.draw()   # the original drew once before saving (model relabelling)
FIGURES.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"): fig.savefig(FIGURES / f"figS2.{ext}", dpi=600, bbox_inches="tight")
