"""Supplementary: held-out NLL of CP-RNN / IDRNN / RNN trained INDIVIDUALLY PER TASK vs JOINTLY across the three
Thalmann tasks (same participants, same evaluated trials: all 2-armed + restless trials, horizon first free choice).
Aesthetic mirrors thalmann_results.ipynb (Nimbus Sans, panel-a palette, SEM bars, paired JZS BF10 brackets).
  python plot_thalmann_pertask_vs_joint.py --pertask <csv> --joint <csv> --out <path stem> [--joint_label ...]"""
import argparse, logging, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import to_rgb, to_hex
from scipy import stats
from pingouin import bayesfactor_ttest
from nature_plot_style import relabel
matplotlib.set_loglevel("error"); logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False})
def lighten(c, a=0.5): c = np.array(to_rgb(c)); return to_hex(c + (1 - c) * a)
COL_IDRNN = "#132551"; COL_RNN_CP = lighten(COL_IDRNN, 0.2); COL_VANILLA = "#f59e57"
def fmt_bf(bf): return "—" if not np.isfinite(bf) else (f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}"))
def paired_bf(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); m = np.isfinite(a) & np.isfinite(b)
    return float(bayesfactor_ttest(stats.ttest_rel(a[m], b[m]).statistic, int(m.sum()), paired=True))
def bracket(ax, x1, x2, y, h, txt):
    ax.plot([x1, x2], [y + h, y + h], lw=0.5, c="black"); ax.text((x1 + x2) / 2, y + h * 1.1, txt, ha="center", va="bottom", fontsize=6)
ap = argparse.ArgumentParser(); ap.add_argument("--pertask", required=True); ap.add_argument("--joint", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--joint_label", default="trained jointly (3 tasks)"); a = ap.parse_args()
pt = pd.read_csv(a.pertask).set_index("subid"); jt = pd.read_csv(a.joint).set_index("subid"); common = pt.index.intersection(jt.index); pt, jt = pt.loc[common], jt.loc[common]
MODELS = [("nll_cp_rnn_all", "CP RNN", COL_RNN_CP), ("nll_idrnn_all", "IDRNN", COL_IDRNN), ("nll_vanilla_all", "RNN", COL_VANILLA)]
MM = 1 / 25.4; fig, ax = plt.subplots(figsize=(89 * MM, 2.4)); w = 0.38; xs = np.arange(len(MODELS)); rows = []
for i, (k, lab, col) in enumerate(MODELS):
    for j, (d, alpha) in enumerate(((pt, 0.92), (jt, 0.45))):
        m, s = d[k].mean(), stats.sem(d[k].dropna()); x = xs[i] + (j - 0.5) * w
        ax.bar(x, m, w, color=col, alpha=alpha, edgecolor="black", linewidth=0.5, zorder=2)
        ax.errorbar(x, m, yerr=s, fmt="none", ecolor="#444444", elinewidth=0.7, capsize=0, zorder=3)
    bf = paired_bf(jt[k], pt[k]); rows.append(dict(model=lab, per_task=pt[k].mean(), joint=jt[k].mean(), delta_joint_minus_pertask=jt[k].mean() - pt[k].mean(), bf10=bf, n=int(len(common))))
    top = max(pt[k].mean() + stats.sem(pt[k].dropna()), jt[k].mean() + stats.sem(jt[k].dropna()))
    bracket(ax, xs[i] - w / 2, xs[i] + w / 2, top + 0.006, 0.004, fmt_bf(bf))
ax.set_xticks(xs); ax.set_xticklabels([lab for _, lab, _ in MODELS])
ax.set_ylabel("Avg. Trial NLL per Participant"); lo = min(min(r["per_task"], r["joint"]) for r in rows)
ax.set_ylim(lo - 0.03, max(max(r["per_task"], r["joint"]) for r in rows) + 0.045)
ax.legend(handles=[Patch(facecolor="#666666", alpha=0.92, edgecolor="black", linewidth=0.5, label="trained per task"), Patch(facecolor="#666666", alpha=0.45, edgecolor="black", linewidth=0.5, label=a.joint_label)],
          loc="upper left", handlelength=1.2, borderaxespad=0.3)
plt.tight_layout(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
relabel(fig)
for ext in ("png", "pdf", "svg"): fig.savefig(f"{a.out}.{ext}", dpi=600, bbox_inches="tight")
df = pd.DataFrame(rows); df.to_csv(f"{a.out}.csv", index=False)
open(f"{a.out}.md", "w").write(f"# Per-task vs joint training, held-out NLL (n={len(common)} participants)\n\nper-task: `{a.pertask}`\njoint: `{a.joint}`\n\n" + df.to_markdown(index=False, floatfmt=".4f") + "\n\nBrackets: paired JZS BF10 (joint vs per-task) over participants. Error bars: SEM.\n")
print(df.to_string(index=False)); print("saved", a.out + ".{png,pdf,svg,csv,md}")
