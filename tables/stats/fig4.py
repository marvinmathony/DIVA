"""Statistics of Fig. 4 (multi-task data): Table S3 rows S3-024..S3-043 and the multi-task numbers of the Results, the Fig. 4 caption,
the Methods (dataset, networks, decoding) and the SI search-budget paragraph.

Also holds the formatting helpers shared by tables/stats/figS2.py, figS6.py and figS7.py.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
from scipy import stats

from diva.paths import RESULTS
from diva.stats import paired_ttest, pearson, fmt_bf

__all__ = ["rows", "text_rows", "load", "regret_stats", "fmt_t", "fmt_p", "fmt_pperm", "fmt_ci", "fmt_bf2", "nd", "p_pearson", "ttest_row", "r2_row"]

MT = RESULTS / "multitask"
TRAIT_NAMES = {"WM_composite": "working memory (composite)", "WM_SS": "symmetry span", "WM_WMU": "updating"}

def load(rel): return pd.read_csv(MT / rel, float_precision="round_trip")   # shortest round-trip strings: bit-identical to the values of the original analysis
def fmt_t(r, d=2): return f"t({r['df']}) = {r['t']:.{d}f}"
def fmt_p(p, d=3): return "<0.001" if p < 0.001 else f"{p:.{d}f}"
def fmt_pperm(p): return "≤ 0.0001" if p <= 1e-4 else f"{p:.3f}"   # 10,000 permutations: smallest attainable p = 1/10,001
def fmt_ci(lo, hi, d=2): return f"[{lo:.{d}f}, {hi:.{d}f}]"
def fmt_bf2(bf): return f"{bf:.2g}" if bf < 0.1 else fmt_bf(bf)   # two significant digits below 0.1 (e.g. 0.027)
def nd(x, d=2): s = f"{x:.{d}f}"; return s.replace("0.", ".", 1) if s.lstrip("-").startswith("0.") else s   # APA style without leading zero
def p_pearson(r, n, alternative="two-sided"):
    """p of a Pearson r with n pairs (t distribution with n - 2 df)."""
    t = r * np.sqrt((n - 2) / (1 - r ** 2))
    return {"two-sided": 2 * stats.t.sf(abs(t), n - 2), "greater": stats.t.sf(t, n - 2)}[alternative]
def ttest_row(id, figure, comparison, r, d_ci=3):
    """Table row of a paired t-test result from diva.stats.paired_ttest."""
    return dict(id=id, figure=figure, comparison=comparison, n=str(r["n"]), statistic=fmt_t(r), p=fmt_p(r["p"]), ci=fmt_ci(r["ci_low"], r["ci_high"], d_ci),
                bf10=fmt_bf(r["bf10"]))
def r2_row(id, figure, comparison, tbl, arch, target):
    """Table row of a LOO R² read-out (canonical R² ± training-set bootstrap SD, permutation p, one-sided BF10)."""
    t = tbl.loc[target]
    return dict(id=id, figure=figure, comparison=comparison, n=str(int(t.n)), statistic=f"R^2 = {t[f'{arch}_r2']:.3f} ± {t[f'{arch}_sd']:.3f}",
                p=fmt_pperm(t[f"{arch}_perm_p"]), ci="–", bf10=fmt_bf(t[f"{arch}_bf10"]))


def regret_stats(B=2000):
    """Fig. 4f: correlations of 2-armed regret (observed / DIVA, marginalised over environments and noise) with horizon first-free-choice regret.

    Bootstrap s.d. as drawn in the figure (unpaired, numpy default_rng(1), Observed first, each on its own finite cohort); paired subject bootstrap
    of the difference on the common cohort (default_rng(2026)); paired t-test on per-participant z-score products (whose means are the two r).

    Returns:
        dict: observed / diva (pearson dict + sd), paired (r1_ci, r2_ci, d), ztest (paired_ttest dict), h5 / h10 (r observed, r DIVA).
    """
    reg = load("generative/regret_per_participant.csv"); y = reg.regret_horizon.values; R1, R4 = reg.regret_2armed_observed.values, reg.regret_2armed_diva.values
    rng, out = np.random.default_rng(1), {}
    for key, x in (("observed", R1), ("diva", R4)):
        m = np.isfinite(x) & np.isfinite(y); xv, yv = x[m], y[m]; n = len(xv); b = np.empty(B)
        for i in range(B): idx = rng.integers(0, n, n); b[i] = np.corrcoef(xv[idx], yv[idx])[0, 1]
        out[key] = dict(pearson(xv, yv), sd=float(np.std(b)))
    m = np.isfinite(R1) & np.isfinite(R4) & np.isfinite(y); a, c, yv = R1[m], R4[m], y[m]; n = int(m.sum())
    rng = np.random.default_rng(2026); r1, r2 = np.empty(B), np.empty(B)
    for i in range(B): idx = rng.integers(0, n, n); r1[i] = np.corrcoef(a[idx], yv[idx])[0, 1]; r2[i] = np.corrcoef(c[idx], yv[idx])[0, 1]
    out["paired"] = dict(n=n, r1_ci=np.percentile(r1, [2.5, 97.5]), r2_ci=np.percentile(r2, [2.5, 97.5]), d=r1 - r2)
    zs = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    out["ztest"] = paired_ttest(zs(a) * zs(yv), zs(c) * zs(yv))
    for h, col in (("h5", "regret_horizon_short"), ("h10", "regret_horizon_long")):
        yh = reg[col].values; mo = np.isfinite(R1) & np.isfinite(yh)
        out[h] = (pearson(R1[mo], yh[mo])["r"], pearson(R4[np.isfinite(yh)], yh[np.isfinite(yh)])["r"])
    return out


def _pc1():
    pc, tg = load("pc1_axis/diva_pc1_switch_rates.csv"), load("traits/trait_targets.csv")
    zc = pc.diva_pc1.values.astype(np.float32)
    def corr(y): m = np.isfinite(y); return pearson(zc[m], y[m])
    return {k: corr(tg[k].values) for k in TRAIT_NAMES} | {"switch": corr(pc.switch_rate_all.values)}


def rows():
    """Table S3 rows of Fig. 4."""
    nll = load("heldout_nll/per_participant_nll_pertask.csv"); loo = load("trait_readout/loo_r2_session1_extraction.csv").set_index("target")
    pt = lambda a, b: paired_ttest(nll[a], nll[b])
    out = [ttest_row("S3-024", "4a", "DIVA - CPRNN", pt("nll_diva", "nll_cprnn")),
           ttest_row("S3-025", "4a", "DIVA - best CP", pt("nll_diva", "nll_best_cp")),
           ttest_row("S3-026", "4a", "DIVA - simplified CP", pt("nll_diva", "nll_simplified_cp")),
           ttest_row("S3-027", "4a", "RNN - DIVA", pt("nll_rnn", "nll_diva")),
           ttest_row("S3-028", "4a", "DIVA - best hier.", pt("nll_diva", "nll_best_hier")),
           ttest_row("S3-029", "4a", "RNN - best hier.", pt("nll_rnn", "nll_best_hier")),
           ttest_row("S3-030", "4a", "best hier. - best CP", pt("nll_best_hier", "nll_best_cp")),
           ttest_row("S3-031", "4a", "simplified hier. - simplified CP", pt("nll_simplified_hier", "nll_simplified_cp")),
           r2_row("S3-032", "4b", "LOO R^2 working memory (composite), DIVA", loo, "diva", "WM_composite"),
           r2_row("S3-033", "4b", "LOO R^2 working memory (composite), RNN", loo, "rnn", "WM_composite"),
           r2_row("S3-034", "4b", "LOO R^2 symmetry span, DIVA", loo, "diva", "WM_SS"),
           r2_row("S3-035", "4b", "LOO R^2 updating, DIVA", loo, "diva", "WM_WMU")]
    pc = _pc1()
    for id, k in zip(("S3-036", "S3-037", "S3-038"), TRAIT_NAMES):
        r = pc[k]; out.append(dict(id=id, figure="4c", comparison=f"r(PC1, {TRAIT_NAMES[k]})", n=str(r["n"]), statistic=f"r = {r['r']:.2f}", p=fmt_p(r["p"]), ci="–", bf10=fmt_bf(r["bf10"])))
    r = pc["switch"]; out.append(dict(id="S3-039", figure="4d", comparison="r(PC1, switch rate)", n=str(r["n"]), statistic=f"r = {r['r']:.2f}", p=fmt_p(r["p"]), ci="–", bf10=fmt_bf(r["bf10"])))
    rg = regret_stats(); o, dv, pr, zt, d = rg["observed"], rg["diva"], rg["paired"], rg["ztest"], rg["paired"]["d"]
    out += [dict(id="S3-040", figure="4f", comparison="r(2-armed regret, horizon regret), observed (± s.d. of a subject bootstrap, B = 2,000)", n=str(o["n"]),
                 statistic=f"r = {o['r']:.2f} ± {o['sd']:.2f}", p=fmt_p(o["p"]), ci=fmt_ci(*pr["r1_ci"]), bf10=fmt_bf(o["bf10"])),
            dict(id="S3-041", figure="4f", comparison="same, DIVA, env. + noise", n=str(dv["n"]), statistic=f"r = {dv['r']:.2f} ± {dv['sd']:.2f}", p=fmt_p(dv["p"]),
                 ci=fmt_ci(*pr["r2_ci"]), bf10=fmt_bf(dv["bf10"])),
            ttest_row("S3-042", "4f", "observed - env. + noise (difference of correlations; paired t on z-score products)", zt, 2),
            dict(id="S3-043", figure="4f", comparison="Δ r, observed - env. + noise (paired subject bootstrap, B = 2,000)", n=str(pr["n"]),
                 statistic=f"Δ r = {d.mean():.2f} ± {d.std(ddof=1):.2f}; P(Δ r > 0) = {(d > 0).mean():.2f}", p="–", ci=fmt_ci(*np.percentile(d, [2.5, 97.5])), bf10="–")]
    return out


def text_rows():
    """Multi-task numbers of Results (Fig. 4), the Fig. 4 caption, Methods and the SI search-budget paragraph."""
    nll = load("heldout_nll/per_participant_nll_pertask.csv"); unt = load("pertask_vs_joint/per_participant_nll_pertask_untempered.csv")
    loo = load("trait_readout/loo_r2_session1_extraction.csv").set_index("target"); part = load("demographics/participants.csv")
    tau, hp = load("heldout_nll/tau_star.csv"), load("heldout_nll/selected_hyperparameters.csv")
    pc, rg = _pc1(), regret_stats(); o, dv, zt, d = rg["observed"], rg["diva"], rg["ztest"], rg["paired"]["d"]
    s1, s2 = part.has_s1 == 1, part.has_s2 == 1; age = part.age
    pm = lambda k: f"{nll[k].mean():.3f} ± {stats.sem(nll[k]):.3f}"
    r2 = lambda a, k: f"{nd(loo.loc[k, f'{a}_r2'], 3)} ± {nd(loo.loc[k, f'{a}_sd'], 3)}"
    dtau = max(abs(nll[f"nll_diva_{t}"].mean() - unt[f"nll_diva_{t}"].mean()) for t in ("t0", "t1", "t2"))   # tau* vs untempered (tau = 1), per task
    words = {6: "six", 7: "seven", 9: "nine"}
    R, C, M, S = "Results: multi-task data", "Fig. 4 caption", "Methods: multi-task dataset", "SI: search settings"
    t = [(R, "participants who completed session 1", str(int(s1.sum())), "236"),
         (R, "participants who completed both sessions", str(int((s1 & s2).sum())), "175"),
         (R, "participants who completed only session 2", str(int((~s1 & s2).sum())), "2"),
         (R, "held-out NLL DIVA (mean ± s.e.m.)", pm("nll_diva"), "0.548 ± 0.008"),
         (R, "held-out NLL CPRNN", pm("nll_cprnn"), "0.578 ± 0.010"),
         (R, "held-out NLL, n participants", str(len(nll)), "238"),
         (R, "held-out NLL RNN", pm("nll_rnn"), "0.521 ± 0.009"),
         (R, "WM composite LOO R^2, DIVA", r2("diva", "WM_composite"), ".119 ± .020"),
         (R, "symmetry span LOO R^2, DIVA", r2("diva", "WM_SS"), ".117 ± .018"),
         (R, "updating LOO R^2, DIVA", r2("diva", "WM_WMU"), ".117 ± .023"),
         (R, "WM composite LOO R^2, RNN", r2("rnn", "WM_composite"), ".026 ± .018"),
         (R, "symmetry span LOO R^2, RNN", r2("rnn", "WM_SS"), ".024 ± .017"),
         (R, "updating LOO R^2, RNN", r2("rnn", "WM_WMU"), ".031 ± .020"),
         (R, "sign of r(PC1, WM composite / symmetry span / updating)", "/".join("negative" if pc[k]["r"] < 0 else "positive" for k in TRAIT_NAMES), "negative/negative/negative"),
         (R, "sign of r(PC1, switch rate)", "positive" if pc["switch"]["r"] > 0 else "negative", "positive"),
         (R, "r(observed 2-armed regret, horizon regret) ± bootstrap s.d.", f"{nd(o['r'])} ± {nd(o['sd'])}", ".41 ± .06"),
         (R, "n, observed regret correlation", str(o["n"]), "236"),
         (R, "r(DIVA env.+noise regret, horizon regret) ± bootstrap s.d.", f"{nd(dv['r'])} ± {nd(dv['sd'])}", ".32 ± .07"),
         (R, "n, DIVA regret correlation", str(dv["n"]), "238"),
         (R, "BF10 difference of the two correlations", fmt_bf(zt["bf10"]), "0.15"),
         (R, "Δr ± s.d. (paired bootstrap)", f"{nd(d.mean())} ± {nd(d.std(ddof=1))}", ".09 ± .06"),
         (R, "95 % interval of Δr", "[{}, {}]".format(*(nd(v) for v in np.percentile(d, [2.5, 97.5]))), "[-.04, .22]"),
         (R, "long horizon: r observed / DIVA", f"{nd(rg['h10'][0])}/{nd(rg['h10'][1])}", ".41/.32"),
         (R, "short horizon: r observed / DIVA", f"{nd(rg['h5'][0])}/{nd(rg['h5'][1])}", ".37/.30"),
         (C, "a: n participants", str(len(nll)), "238"),
         (C, "a: all model contrasts p < 0.001 (largest paired p)", fmt_p(max(stats.ttest_rel(nll[a], nll[b]).pvalue for a, b in
            (("nll_simplified_cp", "nll_simplified_hier"), ("nll_best_cp", "nll_best_hier"), ("nll_cprnn", "nll_diva"), ("nll_rnn", "nll_diva"), ("nll_best_hier", "nll_diva")))), "<0.001"),
         (C, "b: n participants (questionnaires)", str(int(loo.n.max())), "236"),
         (C, "b: permutation p, DIVA (WM composite)", fmt_pperm(loo.loc["WM_composite", "diva_perm_p"]), "≤ 0.0001"),
         (C, "b: permutation p, RNN (WM composite)", f"{loo.loc['WM_composite', 'rnn_perm_p']:.3f}", "0.017"),
         (C, "b: number of permutations (from the smallest attainable p)", f"{round(1 / loo.diva_perm_p.min()) - 1:,}", "10,000"),
         (C, "b: n participants (working memory)", str(int(loo.loc["WM_composite", "n"])), "175"),
         (C, "c: n participants (working memory)", str(pc["WM_composite"]["n"]), "177"),
         (C, "c: Pearson p, three working-memory measures (largest)", fmt_p(max(pc[k]["p"] for k in TRAIT_NAMES)), "<0.001"),
         (C, "f: n participants (horizon regret)", str(dv["n"]), "238"),
         (C, "f: n participants (observed regret)", str(o["n"]), "236"),
         (C, "f: r observed", f"{o['r']:.2f}", "0.41"),
         (C, "f: r simulated", f"{dv['r']:.2f}", "0.32"),
         (C, "f: bootstrap s.d. observed / simulated", f"{o['sd']:.2f} and {dv['sd']:.2f}", "0.06 and 0.07"),
         (C, "f: p of both correlations against r = 0 (largest)", fmt_p(max(o["p"], dv["p"])), "<0.001"),
         (C, "f: paired z-product t-test", f"n = {zt['n']}, {fmt_t(zt)}, p = {zt['p']:.3f}", "n = 236, t(235) = 1.21, p = 0.227"),
         (C, "f: BF10 of the difference", fmt_bf(zt["bf10"]), "0.15"),
         (M, "completed session 1 / session 2 / only session 2 / unique", f"{int(s1.sum())}/{int(s2.sum())}/{int((~s1 & s2).sum())}/{len(part)}", "236/177/2/238"),
         (M, "age range (years)", f"{age.min()}–{age.max()}", "18–50"),
         (M, "age M, SD", f"M = {age.mean():.1f}, SD = {age.std(ddof=1):.1f}", "M = 34.0, SD = 7.9"),
         (M, "sex female / male / other or not disclosed (codes 1 / 0 / 2)", "/".join(str(int((part.sex_code == c).sum())) for c in (1, 0, 2)), "120/116/2"),
         (M, "participants who completed both sessions", str(int((s1 & s2).sum())), "175"),
         (M, "Networks: DIVA d_z", "/".join(map(str, sorted(hp.d_z.unique()))), "3"),
         (M, "Networks: selected posterior temperatures tau*", f"{tau.tau.min():g}–{tau.tau.max():g}", "0.5–1"),
         (M, f"Networks: largest per-task change of the mean NLL by tempering, nats/trial (max {dtau:.4f})", "< 0.01" if dtau < 0.01 else f"{dtau:.3f}", "< 0.01"),
         (M, "Decoding: n participants / n working memory", f"{int(loo.n.max())}/{int(loo.n.min())}", "236/175"),
         (S, "folds with lambda = 0.2 (of nine)", f"{words[int((hp.lmbd == 0.2).sum())]} of {words[len(hp)]}", "seven of nine"),
         (S, "folds with 3000 step-1 epochs", "all" if (hp.step1_epochs == 3000).all() else str(int((hp.step1_epochs == 3000).sum())), "all"),
         (S, "random configurations per fold (multi-task)", str(int(hp.n_candidates.unique()[0])), "16"),
         (S, "seeds per configuration for the held-out likelihoods (multi-task)", "/".join(map(str, sorted(tau.n_seeds.unique()))), "15")]
    return [dict(id=f"T-fig4-{i:02d}", location=loc, quantity=q, value=v, expected=e) for i, (loc, q, v, e) in enumerate(t, 1)]
