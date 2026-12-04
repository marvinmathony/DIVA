"""Supplementary Fig. S3: when DIVA's second step (amortised posterior mean mu) improves on the step-1 embedding z it is distilled from.

  a  simulated data, identical training agents: alpha LOO R^2 from the RNN's h (1 PC), z and mu (20 datasets, per-fold models)
  b  alpha R^2 of z and mu versus d_z (N = 200 agents, circles) and for N = 100 agents at d_z = 1, 3 (squares); canonical full-cohort models
  c  alpha R^2 of mu when the N = 200 models read only the first 10-200 trials (d_z = 1, 3); z is fitted to all trials (horizontal lines)
  d  human data: Dezfouli et al. diagnosis macro-AUC (bars from chance 0.5) and multi-task working-memory LOO R^2 from z, mu and RNN h;
     error bars are 95 % percentile intervals of the training-set bootstrap
Inputs: results/synthetic/amortisation/, results/{dezfouli,multitask}/amortisation/readout_summary.csv.
Usage: python figures/figS3.py -> figures/output/figS3.{pdf,png}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from pingouin import bayesfactor_ttest
from scipy import stats

from diva.paths import RESULTS, FIGURES
from diva.plotting import relabel, MM, lighten

__all__ = ["per_dataset"]

A = RESULTS / "synthetic/amortisation"
FS_BASE, FS_ANNOT, FS_LETTER = 7, 6, 9
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"], "font.size": FS_BASE, "axes.titlesize": FS_BASE,
                     "axes.labelsize": FS_BASE, "xtick.labelsize": FS_BASE, "ytick.labelsize": FS_BASE, "legend.fontsize": FS_ANNOT, "legend.frameon": False,
                     "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular"})
C_Z, C_MU, C_H = lighten("#132551", 0.45), "#132551", "#f59e57"
def fmt_bf(bf): return f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}")
def paired_bf(a, b): return float(bayesfactor_ttest(stats.ttest_rel(a, b).statistic, len(a), paired=True))
def bracket(ax, x1, x2, y, txt, h=0.012): ax.plot([x1, x2], [y, y], lw=0.5, c="black"); ax.text((x1 + x2) / 2, y + h * 0.3, txt, ha="center", va="bottom", fontsize=FS_ANNOT)
def letter(ax, l, title=None):
    ax.set_title(l, loc="left", fontweight="bold", fontsize=FS_LETTER)
    if title: ax.set_title(title, loc="right", fontsize=FS_BASE)


def per_dataset(name):
    """Seed-averaged scores per (pool, d_z, [n_trials,] dataset) of results/synthetic/amortisation/<name>.csv.

    Args:
        name (str): 'dz', 'n100' or 'curve'.

    Returns:
        pd.DataFrame: One row per pool, d_z, (number of trials read) and dataset; numeric columns averaged over the five seeds.
    """
    d = pd.read_csv(A / f"{name}.csv")
    return d.groupby([c for c in ("pool", "d_z", "n_trials", "dataset") if c in d.columns]).mean(numeric_only=True).reset_index()


if __name__ == "__main__":
    fig, (ax_a, ax_b, ax_c, ax_d, ax_d2) = plt.subplots(1, 5, figsize=(180 * MM, 2.5), layout="constrained", width_ratios=[1.05, 1.36, 1.36, 0.5, 0.86])
    rng = np.random.default_rng(1)

    # a: identical training agents (20 datasets, both cohorts)
    P = pd.read_csv(A / "training_agents_alpha_r2.csv").pivot_table(index=["cohort", "dataset"], columns="variant", values="r2")
    VA = [("RNN_h_1PC", "RNN h\n(1 PC)", C_H), ("step1_z", "step-1\nz", C_Z), ("step2_mu", "step-2\nμ", C_MU)]
    for i, (k, lab, c) in enumerate(VA):
        v = P[k].values; ax_a.bar(i, v.mean(), 0.7, color=c, edgecolor="black", lw=0.5, zorder=2)
        ax_a.errorbar(i, v.mean(), stats.sem(v), fmt="none", ecolor="#444", elinewidth=0.7, zorder=3)
        ax_a.scatter(i + rng.normal(0, 0.06, len(v)), v, s=5, c="black", alpha=0.35, lw=0, zorder=4)
    top = P[[k for k, _, _ in VA]].values.max()
    for (i, j), h in zip([(1, 2), (0, 2)], (0.03, 0.12)): bracket(ax_a, i, j, top + h, fmt_bf(paired_bf(P[VA[j][0]].values, P[VA[i][0]].values)))
    ax_a.set_xticks(range(3), [l for _, l, _ in VA]); ax_a.set_ylabel("α decoding, LOO R²"); ax_a.set_ylim(0, top + 0.22); letter(ax_a, "a", "Synthetic")

    # b: latent dimensionality (and N = 100 agents)
    dz = per_dataset("dz")
    for col, lab, c in (("r2_z", "step-1 z", C_Z), ("r2_mu", "step-2 μ", C_MU)):
        g = dz.groupby("d_z")[col]; ax_b.errorbar(g.mean().index, g.mean(), g.sem(), color=c, marker="o", ms=3.5, lw=1, capsize=0, label=f"{lab}, n = 200 agents", zorder=3)
    n1 = per_dataset("n100"); n1 = n1[n1.pool == "n100"]
    for col, lab, c in (("r2_z", "step-1 z", C_Z), ("r2_mu", "step-2 μ", C_MU)):
        g = n1.groupby("d_z")[col]
        ax_b.errorbar(g.mean().index * 1.12, g.mean(), g.sem(), color=c, marker="s", mfc="white", ms=3.5, lw=0, elinewidth=1, capsize=0, label=f"{lab}, n = 100", zorder=3)
    ax_b.set_xscale("log", base=2); ax_b.set_xticks([1, 2, 3, 5, 8], ["1", "2", "3", "5", "8"]); ax_b.minorticks_off()
    ax_b.set_xlabel("latent dimensionality $d_z$"); ax_b.set_ylabel("α decoding, LOO R²")
    ax_b.legend(loc="lower left", handlelength=1.2, ncol=1); ax_b.set_ylim(0, 0.85); letter(ax_b, "b", "Latent dimension, agents")

    # c: trials reaching the posterior (N = 200 models read out from the first 10..200 trials)
    cv = per_dataset("curve")
    for k, ls in ((1, "-"), (3, "--")):
        q = cv[cv.d_z == k]; g = q.groupby("n_trials").r2_mu
        ax_c.errorbar(g.mean().index, g.mean(), g.sem(), color=C_MU, marker="o", ms=3.5, lw=1, ls=ls, capsize=0, label=f"step-2 μ, $d_z$ = {k}", zorder=3)
        zr = q.groupby("n_trials").r2_z.mean().mean(); ax_c.axhline(zr, color=C_Z, lw=1.2, ls=ls, label=f"step-1 z, $d_z$ = {k}", zorder=2)
    ax_c.set_xscale("log"); ax_c.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"]); ax_c.minorticks_off()
    ax_c.set_xlabel("trials available to the posterior (of 200)"); ax_c.set_ylabel("α decoding, LOO R²")
    ax_c.legend(loc="lower right", handlelength=1.6); ax_c.set_ylim(0, 0.85); letter(ax_c, "c", "Trials read out")

    # d: human data, identical participants; two axes by unit (diagnosis macro-AUC from chance 0.5 | trait LOO R^2 from 0)
    groups = [(ax_d, "dezfouli", "diagnosis_macroAUC", "Dezfouli\ndiagnosis", 0.5), (ax_d2, "multitask", "WM_composite_R2", "working\nmemory", 0.0)]
    bars = [("z_step1", "step-1 z", C_Z), ("mu_step2", "step-2 μ", C_MU), ("h_rnn", "RNN h", C_H)]
    w = 0.8 / len(bars); xt = {ax_d: [], ax_d2: []}
    for ax, ds, key, glab, base in groups:
        gi = len(xt[ax]); s = pd.read_csv(RESULTS / f"{ds}/amortisation/readout_summary.csv")
        for bi, (name, lab, c) in enumerate(bars):
            r = s[(s.target == key) & (s.name == name)].iloc[0]; x = gi + (bi - (len(bars) - 1) / 2) * w
            # bars rise from the no-information level
            ax.bar(x, r.point - base, w * 0.95, bottom=base, color=c, edgecolor="black", lw=0.5, label=lab if ax is ax_d2 and gi == 0 else None, zorder=2)
            if np.isfinite(r.sd) and r.sd < 1: ax.plot([x, x], [max(r.lo, -0.2), min(r.hi, 1.0)], color="#444", lw=0.7, zorder=3)
        xt[ax].append(glab)
    for ax, base in ((ax_d, 0.5), (ax_d2, 0.0)): ax.axhline(base, color="grey", lw=0.5); ax.set_xticks(range(len(xt[ax])), xt[ax]); ax.tick_params(axis="x", labelsize=FS_ANNOT)
    ax_d.set_xlim(-0.55, 0.55); ax_d.set_ylim(0.45, 0.68); ax_d.set_ylabel("diagnosis macro-AUC", labelpad=2)
    ax_d2.set_xlim(-0.55, 0.55); ax_d2.set_ylim(-0.06, 0.18); ax_d2.set_ylabel("trait LOO R²", labelpad=2)
    ax_d2.legend(loc="upper right", handlelength=1, fontsize=FS_ANNOT - 0.5)
    letter(ax_d, "d"); ax_d2.set_title("Human data, identical participants", loc="right", fontsize=FS_BASE)

    relabel(fig)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(FIGURES / f"figS3.{ext}", dpi=600)
