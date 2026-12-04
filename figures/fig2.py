"""Fig. 2: DIVA recovers learning-rate parameters from simulated bandit behaviour.

  a  held-out NLL summed over 200 trials, per dataset (ten simulated datasets, nested CV, 30 seeds per fold)
  b  LOO decoding R^2 of the true alpha from DIVA's posterior mean (d_z = 1) and the RNN's time-averaged hidden state (1 PC) of held-out agents
  c  canonical full-cohort model of dataset 100 (|r| closest to the median of the ten): mu versus true alpha
  d  environment-condition decoding from DIVA z, CPRNN h and RNN h (canonical models)
  e  r(regret, alpha) for the observed regret and DIVA's environment- and noise-marginalised regret (dataset 107)

Inputs: results/synthetic/{heldout_nll,alpha_decoding,canonical,environment_decoding,generative}/. Panels c-e use the canonical full-cohort
models. Usage: python figures/fig2.py -> figures/output/fig2.{pdf,png}
"""
import logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from cycler import cycler
from pingouin import bayesfactor_ttest, bayesfactor_pearson
from scipy import stats
from scipy.stats import pearsonr

from diva.paths import RESULTS, FIGURES
from diva.plotting import relabel, MM, COL_DIVA, COL_CPRNN, COL_RNN, COL_BEST_HIER, COL_BEST_CP, COL_SIMPLIFIED_HIER, COL_SIMPLIFIED_CP, COL_OBSERVED

__all__ = ["load"]

matplotlib.set_loglevel("error"); logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8,
                     "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.linewidth": 1, "xtick.major.width": 1, "ytick.major.width": 1, "xtick.minor.width": 1, "ytick.minor.width": 1, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.autolayout": False,
                     "axes.prop_cycle": cycler("color", ["#dd9e9e", "#D04C4C", "#f59e57", "#6f6484", "#101e41", "#fccc9b", "#666666"])})


FS_BASE, FS_LABEL, FS_TICK, FS_ANNOT, FS_LETTER = 7, 7, 7, 6, 9
JOURNAL_RC = {"font.size": FS_BASE, "axes.titlesize": FS_BASE, "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
              "legend.fontsize": FS_ANNOT, "mathtext.default": "regular"}
T_TRIALS = 200
DS_C, DS_E = 100, 107   # c: dataset whose |r(mu, alpha)| is closest to the median of the ten (lower id on ties); e: illustration dataset

def fmt_bf(bf): return "—" if bf is None or not np.isfinite(bf) else f"{bf:.1e}" if bf >= 1000 else (f"{bf:.1f}" if bf >= 10 else f"{bf:.2f}")
def paired_bf(a, b): return float(bayesfactor_ttest(stats.ttest_rel(np.asarray(a, float), np.asarray(b, float)).statistic, len(a), paired=True))
def bracket(ax, x1, x2, y, h, txt): ax.plot([x1, x2], [y + h, y + h], lw=0.6, c="black"); ax.text((x1 + x2) / 2, y + h * 1.1, txt, ha="center", va="bottom", fontsize=FS_ANNOT)


def load():
    """Per-dataset inputs of all five panels.

    Returns:
        dict: nll (DataFrame, dataset x model: mean summed NLL over agents), r2 (DataFrame, dataset x {DIVA, RNN}: per-seed R^2 averaged over
        seeds, then folds), mu (DataFrame of the canonical mu and alpha of dataset DS_C, 200 rows), env (DataFrame, dataset x model accuracy),
        regret (DataFrame of dataset DS_E, 200 rows).
    """
    nll = pd.read_csv(RESULTS / "synthetic/heldout_nll/per_agent_nll.csv").drop(columns=["fold", "agent", "alpha"]).groupby("dataset").mean()
    r2 = pd.read_csv(RESULTS / "synthetic/alpha_decoding/per_seed_r2.csv").groupby(["dataset", "fold", "model"]).r2.mean().groupby(["dataset", "model"]).mean().unstack()
    mu = pd.read_csv(RESULTS / "synthetic/canonical/canonical_mu_train.csv"); mu = mu[mu.dataset == DS_C]
    env = pd.read_csv(RESULTS / "synthetic/environment_decoding/env_decoding_canonical.csv").pivot_table(index="dataset", columns="model", values="accuracy")
    return dict(nll=nll, r2=r2, mu=mu, env=env, regret=pd.read_csv(RESULTS / f"synthetic/generative/regret_dataset{DS_E}.csv"))


if __name__ == "__main__":
    D = load()
    with plt.rc_context(JOURNAL_RC):
        fig = plt.figure(figsize=(180 * MM, 5.3), layout="constrained")
        fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
        outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0])
        gs0, gs1 = outer[0].subgridspec(1, 100, wspace=0.0), outer[1].subgridspec(1, 100, wspace=0.0)
        ax_a, ax_b = fig.add_subplot(gs0[0, 0:61]), fig.add_subplot(gs0[0, 64:100])
        ax_c, ax_d, ax_e = fig.add_subplot(gs1[0, 0:30]), fig.add_subplot(gs1[0, 33:63]), fig.add_subplot(gs1[0, 66:99])

        # a: held-out NLL
        nll = D["nll"]
        labels = ["Ill-spec. CP", "Ill-spec. EM", "Cog model CP", "Cog model EM", "CP RNN", "IDRNN", "RNN"]   # relabel() -> paper names
        keys   = ["simplified_CP", "simplified_hier", "best_CP", "best_hier", "CPRNN", "DIVA", "RNN"]
        cols   = [COL_SIMPLIFIED_CP, COL_SIMPLIFIED_HIER, COL_BEST_CP, COL_BEST_HIER, COL_CPRNN, COL_DIVA, COL_RNN]
        means, sems, xs = [nll[k].mean() for k in keys], [stats.sem(nll[k]) for k in keys], np.arange(len(labels))
        ax_a.bar(xs, means, color=cols, alpha=0.92, edgecolor="black", linewidth=0.5, zorder=2)
        ax_a.errorbar(xs, means, yerr=sems, fmt="none", ecolor="#444444", elinewidth=0.7, capsize=0, zorder=3)
        rng = np.random.default_rng(0)
        for i, k in enumerate(keys): ax_a.scatter(xs[i] + rng.normal(0, 0.05, len(nll)), nll[k].values, s=12, c="black", alpha=0.4, zorder=4, edgecolors="none")
        true_mean = nll["true_model"].mean()
        ax_a.axhline(true_mean, ls="--", color=COL_OBSERVED, lw=1.2, zorder=1)
        ymax = max(max(means) + max(sems), float(np.nanmax(nll[keys].values)))   # brackets clear the scatter points
        h_step = 0.05 * (max(means) - true_mean); yb = ymax + h_step
        bracket(ax_a, 0, 1, yb,                    h_step * 0.3, fmt_bf(paired_bf(nll.simplified_CP, nll.simplified_hier)))
        bracket(ax_a, 2, 3, yb,                    h_step * 0.3, fmt_bf(paired_bf(nll.best_CP, nll.best_hier)))
        bracket(ax_a, 4, 5, yb - h_step * 1.3,     h_step * 0.3, fmt_bf(paired_bf(nll.CPRNN, nll.DIVA)))
        bracket(ax_a, 5, 6, yb + h_step * 2.5,     h_step * 0.3, fmt_bf(paired_bf(nll.RNN, nll.DIVA)))
        bracket(ax_a, 3, 5, yb + 0.85 * h_step,    h_step * 0.3, fmt_bf(paired_bf(nll.best_hier, nll.DIVA)))
        ax_a.set_xticks(xs); ax_a.set_xticklabels(labels, rotation=35, ha="right")
        ax_a.set_ylabel("Avg. NLL"); ax_a.set_ylim(bottom=true_mean - 3, top=ymax + 5)
        ax_a.text(1.07, true_mean + 0.5, "true mean", color=COL_OBSERVED, va="bottom", ha="right", transform=ax_a.get_yaxis_transform(), fontsize=FS_ANNOT)

        # b: alpha-decoding R^2 of held-out agents
        r2_idr, r2_van = D["r2"]["DIVA"].values, D["r2"]["RNN"].values
        xs, means, sems = [0, 1], [r2_idr.mean(), r2_van.mean()], [stats.sem(r2_idr), stats.sem(r2_van)]
        ax_b.bar(xs, means, color=[COL_DIVA, COL_RNN], edgecolor="black", linewidth=0.5, alpha=0.92, zorder=2)
        ax_b.errorbar(xs, means, yerr=sems, fmt="none", ecolor="#444444", elinewidth=0.7, capsize=0, zorder=3)
        rng = np.random.default_rng(1)
        for i, d in enumerate([r2_idr, r2_van]): ax_b.scatter(xs[i] + rng.normal(0, 0.05, len(d)), d, s=12, c="black", alpha=0.4, edgecolors="none", zorder=4)
        ax_b.set_xticks(xs); ax_b.set_xticklabels(["IDRNN z", "RNN h"])
        ax_b.set_ylabel("α-decoding R²"); ax_b.axhline(0, color="grey", lw=0.5)
        ymax = max(means) + max(sems)
        bracket(ax_b, 0, 1, ymax * 1.05, ymax * 0.05, fmt_bf(paired_bf(r2_idr, r2_van)))

        # c: canonical mu versus true alpha (dataset DS_C)
        z0, alpha0 = D["mu"].mu.values, D["mu"].alpha.values
        r_c = float(np.corrcoef(alpha0, z0)[0, 1]); bf_c = float(bayesfactor_pearson(r_c, len(z0)))
        if r_c < 0: z0, r_c = -z0, -r_c   # the sign of z is arbitrary
        slope, intercept = np.polyfit(alpha0, z0, 1); x_line = np.linspace(alpha0.min(), alpha0.max(), 200)
        ax_c.scatter(alpha0, z0, s=14, color=COL_DIVA, edgecolor="black", linewidth=0.3, alpha=0.85)
        ax_c.plot(x_line, slope * x_line + intercept, "r:", lw=1.5, alpha=0.8)
        ax_c.set_xlabel("true α"); ax_c.set_ylabel("IDRNN z")
        ax_c.text(0.05, 0.95, f"r = {r_c:+.3f}\n$BF_{{10}}$ = {fmt_bf(bf_c)}", transform=ax_c.transAxes, va="top", fontsize=FS_ANNOT)

        # d: environment-condition decoding
        env = D["env"]
        MODELS = [("IDRNN z", "DIVA_z", COL_DIVA), ("CP RNN h", "CPRNN_h", COL_CPRNN), ("RNN h", "RNN_h", COL_RNN)]
        keys, cols = [k for _, k, _ in MODELS], [c for _, _, c in MODELS]
        means, sems, xs = [float(env[k].mean()) for k in keys], [float(stats.sem(env[k].values)) for k in keys], np.arange(len(MODELS))
        ax_d.bar(xs, means, color=cols, alpha=0.92, edgecolor="black", linewidth=0.5, zorder=2)
        ax_d.errorbar(xs, means, yerr=sems, fmt="none", ecolor="#444444", elinewidth=0.7, capsize=0, zorder=3)
        rng = np.random.default_rng(0)
        for i, k in enumerate(keys): ax_d.scatter(xs[i] + rng.normal(0, 0.05, len(env)), env[k].values, s=12, c="black", alpha=0.4, zorder=4, edgecolors="none")
        ax_d.axhline(1 / 3, ls=":", color=COL_OBSERVED, lw=1.2, zorder=1)
        ax_d.text(len(MODELS) - 0.05, 1 / 3 + 0.012, "chance", ha="right", va="bottom", fontsize=FS_ANNOT, color=COL_OBSERVED)
        ymax = max(max(means) + max(sems), float(np.nanmax(env[keys].values))) + 0.03; h_step = 0.10
        for i, k in enumerate(keys[1:]): bracket(ax_d, 0, i + 1, ymax + i * h_step, h_step * 0.3, fmt_bf(paired_bf(env.DIVA_z, env[k])))
        ax_d.set_xticks(xs); ax_d.set_xticklabels([m[0] for m in MODELS], rotation=30, ha="right")
        ax_d.set_ylabel("Env. decoding accuracy"); ax_d.set_ylim(0.20, ymax + (len(keys) - 1) * h_step + 0.08)

        # e: r(regret, alpha); error bars = SD of the subject-bootstrap r (B = 2,000, one generator shared by both bars)
        y_tr = D["regret"].alpha.values; rng = np.random.default_rng(1); bars = []
        for lab, key, col in (("Observed", "regret_observed", COL_OBSERVED), ("Env.+Noise Marg.", "regret_env_noise_marg", COL_DIVA)):
            xv = D["regret"][key].values; n = len(xv); r0 = float(pearsonr(xv, y_tr)[0]); boots = np.empty(2000)
            for i in range(len(boots)): idx = rng.integers(0, n, size=n); boots[i] = np.corrcoef(xv[idx], y_tr[idx])[0, 1]
            bars.append(dict(label=lab, color=col, r=r0, sd=float(np.std(boots)), bf=float(bayesfactor_pearson(r0, n))))
        xs, heights, sd_err = np.arange(len(bars)), [b["r"] for b in bars], [b["sd"] for b in bars]
        for xi, b in zip(xs, bars): ax_e.bar(xi, b["r"], 0.6, color=b["color"], alpha=1.0, edgecolor="black", linewidth=0.5, zorder=2)
        ax_e.errorbar(xs, heights, yerr=sd_err, fmt="none", ecolor="#444444", elinewidth=0.7, capsize=0, zorder=3)
        y_top = max([h + s for h, s in zip(heights, sd_err)] + [0.0]) + 0.06
        for xi, b in zip(xs, bars): ax_e.text(xi, y_top, fmt_bf(b["bf"]), ha="center", fontsize=FS_ANNOT, color="#333333")
        ax_e.set_xticks(xs); ax_e.set_xticklabels([b["label"] for b in bars], rotation=25, ha="right")
        ax_e.axhline(0, color="grey", lw=0.5, zorder=1)
        ax_e.set_ylabel("Pearson r  (regret vs α)"); ax_e.set_ylim(min([h - s for h, s in zip(heights, sd_err)]) - 0.05, y_top + 0.10)

        for ax, lett in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d"), (ax_e, "e")]:
            ax.set_title(lett, loc="left", fontweight="bold", fontsize=FS_LETTER); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        relabel(fig)
        FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES / "fig2.png", dpi=600)   # no bbox_inches="tight": the 180 mm figsize stays authoritative
        fig.savefig(FIGURES / "fig2.pdf")
