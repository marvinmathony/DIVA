"""Statistics of Fig. 2 (simulated data): Table S3 rows S3-001..S3-011 and the simulated-data numbers quoted in Results and Methods.

Units of the paired tests are the ten simulated datasets (per-dataset means over agents); correlations are over the 200 agents of one dataset.
Also exports the formatting helpers shared by tables/stats/figS1.py and figS3.py.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd

from diva.paths import RESULTS
from diva.stats import paired_ttest, pearson, fmt_bf

__all__ = ["rows", "text_rows", "fmt_t", "fmt_p", "fmt_ci", "fmt_pm", "table_row"]

S = RESULTS / "synthetic"


def fmt_t(r, dec=2): return f"t({r['df']}) = {r['t']:.{dec}f}"
def fmt_p(p, dec=3): return "<0.001" if p < 0.001 else f"{p:.{dec}f}"
def fmt_ci(lo, hi, dec=2): return f"[{lo:.{dec}f}, {hi:.{dec}f}]"
def fmt_pm(x, dec=2, ddof=1): x = np.asarray(x, float); return f"{x.mean():.{dec}f} ± {x.std(ddof=ddof) / np.sqrt(len(x)):.{dec}f}"   # mean ± s.e.m.
def table_row(id, figure, comparison, r, dec_ci=2, dec_t=2):
    """Table S3/S4 row of a paired t-test result from diva.stats.paired_ttest."""
    return dict(id=id, figure=figure, comparison=comparison, n=str(r["n"]), statistic=fmt_t(r, dec_t), p=fmt_p(r["p"]), ci=fmt_ci(r["ci_low"], r["ci_high"], dec_ci),
                bf10=fmt_bf(r["bf10"]))


def _data():
    nll = pd.read_csv(S / "heldout_nll/per_agent_nll.csv").drop(columns=["fold", "agent", "alpha"]).groupby("dataset").mean()
    r2 = pd.read_csv(S / "alpha_decoding/per_seed_r2.csv").groupby(["dataset", "fold", "model"]).r2.mean().groupby(["dataset", "model"]).mean().unstack()
    mu = pd.read_csv(S / "canonical/canonical_mu_train.csv")
    r_c = pd.DataFrame([dict(dataset=d, **pearson(g.mu.values, g.alpha.values)) for d, g in mu.groupby("dataset")]).set_index("dataset")
    env = pd.read_csv(S / "environment_decoding/env_decoding_canonical.csv").pivot_table(index="dataset", columns="model", values="accuracy")
    reg = pd.read_csv(S / "generative/regret_dataset107.csv")
    return nll, r2, r_c, env, reg


def _regret_r(reg):
    """Pearson r of regret with alpha and the s.d. of its subject bootstrap (B = 2,000; same generator sequence as the figure, Observed first)."""
    y, rng, out = reg.alpha.values, np.random.default_rng(1), {}
    for key in ("regret_observed", "regret_env_noise_marg"):
        x = reg[key].values; n = len(x); boots = np.empty(2000)
        for i in range(len(boots)): idx = rng.integers(0, n, size=n); boots[i] = np.corrcoef(x[idx], y[idx])[0, 1]
        out[key] = dict(pearson(x, y), sd=float(np.std(boots)))
    return out


def rows():
    """Table S3 rows of Fig. 2."""
    nll, r2, r_c, env, reg = _data()
    rr = _regret_r(reg); F = "Fig. 2, simulated data"
    out = [table_row("S3-001", "2a", "DIVA - CPRNN", paired_ttest(nll.DIVA, nll.CPRNN)),
           table_row("S3-002", "2a", "DIVA - RNN", paired_ttest(nll.DIVA, nll.RNN)),
           table_row("S3-003", "2a", "best (FQ) hier. - DIVA", paired_ttest(nll.best_hier, nll.DIVA)),
           table_row("S3-004", "2a", "simplified (Q) hier. - simplified (Q) CP", paired_ttest(nll.simplified_hier, nll.simplified_CP)),
           table_row("S3-005", "2a", "best (FQ) hier. - best (FQ) CP", paired_ttest(nll.best_hier, nll.best_CP)),
           table_row("S3-006", "2b", "α-decoding R^2, DIVA - RNN", paired_ttest(r2.DIVA, r2.RNN)),
           dict(id="S3-007", figure="2c", comparison="r(z, α), each of the ten datasets", n=str(int(r_c.n.iloc[0])),
                statistic=f"|r| = {r_c.r.abs().min():.2f}–{r_c.r.abs().max():.2f}", p=fmt_p(r_c.p.max()), ci="–", bf10=f"≥ {fmt_bf(r_c.bf10.min())}"),
           table_row("S3-008", "2d", "environment decoding, DIVA z - RNN", paired_ttest(env.DIVA_z, env.RNN_h)),
           table_row("S3-009", "2d", "environment decoding, CPRNN h - DIVA z", paired_ttest(env.CPRNN_h, env.DIVA_z))]
    for id, key, lab in (("S3-010", "regret_observed", "observed"), ("S3-011", "regret_env_noise_marg", "env. + noise")):
        r = rr[key]
        out.append(dict(id=id, figure="2e", comparison=f"r(α, regret), {lab}", n=str(r["n"]), statistic=f"r = {r['r']:.2f}", p=fmt_p(r["p"], 2), ci="–", bf10=fmt_bf(r["bf10"])))
    return out


def text_rows():
    """Numbers of the simulated-data sections of Results (Fig. 2) and Methods."""
    nll, r2, r_c, env, reg = _data()
    rr = _regret_r(reg)
    prior = pd.read_csv(S / "cognitive/best_hier_prior.csv"); beta = np.exp(prior.m_log_beta); beta_sd = beta * np.sqrt(prior.v_log_beta)
    tau = _lofo_tau(); em = pd.read_csv(S / "em_iterations/summary.csv"); em_max = em[em["iter"] == 100].delta_mean.abs().max()
    R, M = "Results: simulated data", "Methods: simulated dataset"
    t = [(R, "held-out summed NLL, DIVA (mean ± s.e.m. over datasets)", fmt_pm(nll.DIVA, 1), "100.4 ± 0.5"),
         (R, "held-out summed NLL, RNN", fmt_pm(nll.RNN, 1), "100.3 ± 0.6"),
         (R, "held-out summed NLL, best (FQ) hier.", fmt_pm(nll.best_hier, 1), "99.3 ± 0.6"),
         (R, "summed NLL of the generative model under its true parameters", f"{nll.true_model.mean():.1f}", "98.3"),
         (R, "α-decoding R^2, DIVA (held-out agents; mean of per-seed R^2)", fmt_pm(r2.DIVA), "0.49 ± 0.01"),
         (R, "α-decoding R^2, RNN h (1 PC)", fmt_pm(r2.RNN), "0.31 ± 0.03"),
         (R, "|r(z, α)| of the canonical models (mean ± s.e.m. over datasets)", fmt_pm(r_c.r.abs()), "0.84 ± 0.01"),
         (R, "|r(z, α)| range over datasets", f"{r_c.r.abs().min():.2f}–{r_c.r.abs().max():.2f}", "0.77–0.87"),
         (R, "environment decoding accuracy, DIVA z", fmt_pm(env.DIVA_z), "0.38 ± 0.02"),
         (R, "environment decoding accuracy, RNN h", fmt_pm(env.RNN_h), "0.39 ± 0.02"),
         (R, "environment decoding accuracy, CPRNN h", fmt_pm(env.CPRNN_h), "0.56 ± 0.05"),
         (R, "r(α, observed regret) ± bootstrap s.d. (dataset 107)", f"{rr['regret_observed']['r']:.2f} ± {rr['regret_observed']['sd']:.2f}", "-0.04 ± 0.07"),
         (R, "r(α, env.+noise-marginalised regret) ± bootstrap s.d.", f"{rr['regret_env_noise_marg']['r']:.2f} ± {rr['regret_env_noise_marg']['sd']:.2f}", "-0.43 ± 0.05"),
         ("Fig. 2 caption", "panel c: p of r(z, α), dataset 100", fmt_p(r_c.p.loc[100]), "<0.001"),
         ("Fig. 2 caption", "panel e: p of r(α, observed regret)", fmt_p(rr["regret_observed"]["p"], 2), "0.60"),
         ("Fig. 2 caption", "panel e: p of r(α, env.+noise-marginalised regret)", fmt_p(rr["regret_env_noise_marg"]["p"]), "<0.001"),
         (M, "best (FQ) hier. prior: β = exp(m) ± prior s.d. exp(m)·sqrt(v) (mean over 30 folds)", f"{beta.mean():.1f} ± {beta_sd.mean():.1f}", "3.0 ± 0.2"),
         (M, "folds (of 30) in which posterior tempering selected τ = 1", f"{(tau.tau_star == 1).sum()} of {len(tau)}", "23 of 30"),
         (M, "τ selected in the remaining folds", ", ".join(f"{v:g}" for v in sorted(tau.tau_star[tau.tau_star != 1].unique())), "0.7"),
         (M, "largest change of held-out NLL by tempering (nats per trial)", f"{tau.delta.abs().max():.3f}", "0.001"),
         ("Methods: hierarchical fit", "max |Δ held-out marginal NLL|, EM 100 vs 20 iterations, every dataset and model (nats per trial)",
          "< 1e-4" if em_max < 1e-4 else f"{em_max:.1e}", "< 1e-4")]
    return [dict(id=f"T-fig2-{i + 1:02d}", location=loc, quantity=q, value=v, expected=e) for i, (loc, q, v, e) in enumerate(t)]


def _lofo_tau():
    """Leave-one-fold-out choice of the posterior temperature tau per (dataset, outer fold): the tau minimising the held-out NLL of the test
    agents of the other two folds (three seeds), and the resulting change of the fold's own held-out NLL relative to tau = 1.

    Returns:
        pd.DataFrame: dataset, fold, tau_star, nll_tau1, nll_tau_star, delta (30 rows).
    """
    t = pd.read_csv(S / "tempering/tau_sweep_nll.csv"); t["tot"] = t.nll * t.n_agents
    g = t.groupby(["dataset", "fold", "tau"])[["tot", "n_agents"]].sum().reset_index()
    out = []
    for (d, f), own in g.groupby(["dataset", "fold"]):
        oth = g[(g.dataset == d) & (g.fold != f)].groupby("tau")[["tot", "n_agents"]].sum(); ts = (oth.tot / oth.n_agents).idxmin()
        own = (own.tot / own.n_agents).set_axis(own.tau.values)
        out.append(dict(dataset=d, fold=f, tau_star=ts, nll_tau1=own[1.0], nll_tau_star=own[ts], delta=own[ts] - own[1.0]))
    return pd.DataFrame(out)
