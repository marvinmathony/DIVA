"""Statistics of Fig. 3 (Dezfouli et al. data): Table S3 rows 3a-3c and the numbers quoted in the Results, the Fig. 3 caption and the Methods.

Also holds the formatting helpers shared by the other Dezfouli / d_z-ablation modules (figS4, figS9, figS10).
"""
import numpy as np
import pandas as pd
from scipy import stats

from diva.paths import RESULTS
from diva.stats import paired_ttest, anova, fmt_bf

__all__ = ["rows", "text_rows", "perseveration_bootstrap", "lofo_tau", "auc_summary", "fmt_t", "fmt_ci", "fmt_p", "fmt_bf2", "DIAG_ORDER"]

DIAG_ORDER = ["Healthy", "Depression", "Bipolar"]

def fmt_t(r, d=2): return f"t({r['df']}) = {r['t']:.{d}f}"
def fmt_ci(lo, hi, d=3): return f"[{lo:.{d}f}, {hi:.{d}f}]"
def fmt_p(p, d=3): return "<0.001" if p < 0.001 else f"{p:.{d}f}"
def fmt_bf2(bf): return f"{bf:.2g}" if bf < 0.1 else fmt_bf(bf)   # two significant digits below 0.1 (e.g. 0.085)

def perseveration_bootstrap(X, g, B=2000, seed=4242):
    """Stratified participant bootstrap of the ANOVA eta^2 (resampling with replacement within each diagnostic group, group sizes fixed).

    Reproduces the resampling stream of the published analysis (numpy default_rng(4242), one draw per group and resample).

    Args:
        X (np.ndarray): Outcomes to resample jointly (n, m), e.g. observed and simulated perseveration.
        g (np.ndarray): Group index per participant (n,).
        B (int): Number of resamples.
        seed (int): Seed of the resampling generator.

    Returns:
        np.ndarray: eta^2 per resample and outcome (B, m).
    """
    rng = np.random.default_rng(seed); groups = [np.where(g == k)[0] for k in range(3)]
    idx = np.stack([np.concatenate([rng.choice(gi, size=len(gi), replace=True) for gi in groups]) for _ in range(B)])   # (B, n), group blocks in order
    Xb = np.asarray(X, float)[idx]                                                                                      # (B, n, m)
    edges = np.cumsum([0] + [len(gi) for gi in groups])
    ss_tot = ((Xb - Xb.mean(1, keepdims=True)) ** 2).sum(1)
    ss_wit = sum(((Xb[:, a:b] - Xb[:, a:b].mean(1, keepdims=True)) ** 2).sum(1) for a, b in zip(edges[:-1], edges[1:]))
    return (ss_tot - ss_wit) / ss_tot

def lofo_tau(sweep):
    """Leave-one-fold-out posterior temperature: for each outer fold, the tau minimising the mean held-out NLL of the other folds.

    Args:
        sweep (pd.DataFrame): Seed-averaged NLL per participant, fold and tau (columns subid, fold, tau, nll_diva).

    Returns:
        dict: fold -> tau*.
    """
    g = sweep.groupby(["fold", "tau"]).nll_diva.mean().reset_index()
    return {f: float(g[g.fold != f].groupby("tau").nll_diva.mean().idxmin()) for f in sorted(g.fold.unique())}

def auc_summary(dz):
    """Bootstrap summary of the diagnosis read-out at one d_z (Fig. 3b, S9d).

    Args:
        dz (int): Latent dimensionality.

    Returns:
        dict: per-resample arrays macro_diva, macro_rnn, delta (B,) and one-vs-rest dep_diva, dep_rnn, dep_delta (B,) for depression.
    """
    c = np.load(RESULTS / "dezfouli/diagnosis_readout/auc_bootstrap.npz"); i = list(c["dz"]).index(dz)
    a, v, j = c["auc_diva"][i], c["auc_rnn"][i], list(c["diag_order"]).index("Depression")
    return dict(macro_diva=a.mean(1), macro_rnn=v.mean(1), delta=a.mean(1) - v.mean(1), dep_diva=a[:, j], dep_rnn=v[:, j], dep_delta=a[:, j] - v[:, j])

def ms(x, d=3): return f"{np.mean(x):.{d}f} ± {np.std(x, ddof=1):.{d}f}"
def pct(x, d=3): lo, hi = np.percentile(x, [2.5, 97.5]); return fmt_ci(lo, hi, d)
def ppos(x, d=2): return f"{np.mean(x > 0):.{d}f}"

def _data():
    nll = pd.read_csv(RESULTS / "dezfouli/heldout_nll/per_participant_nll.csv")
    pers = pd.read_csv(RESULTS / "dezfouli/generative/perseveration.csv")
    X = pers[["perseveration_observed", "perseveration_env_noise_marg"]].values.astype(np.float32).astype(float)
    g = np.array([DIAG_ORDER.index(d) for d in pers.diag])
    return nll, X, g

def rows():
    nll, X, g = _data(); s = auc_summary(8); out = []
    for i, (a, b, lab) in enumerate([("nll_diva", "nll_cprnn", "DIVA - CPRNN (d_z = 8)"), ("nll_rnn", "nll_diva", "RNN - DIVA"),
                                     ("nll_diva", "nll_best_hier", "DIVA - best hier."), ("nll_rnn", "nll_best_hier", "RNN - best hier."),
                                     ("nll_best_hier", "nll_best_cp", "best hier. - best CP"),
                                     ("nll_simplified_hier", "nll_simplified_cp", "simplified hier. - simplified CP")]):
        r = paired_ttest(nll[a], nll[b])
        out.append(dict(id=f"S3-{12 + i:03d}", figure="3a", comparison=lab, n=str(r["n"]), statistic=fmt_t(r), p=fmt_p(r["p"]), ci=fmt_ci(r["ci_low"], r["ci_high"]),
                        bf10=fmt_bf(r["bf10"])))
    out += [dict(id="S3-018", figure="3b", comparison="macro-AUC, DIVA z (d_z = 8, 100 seeds; 1,000 training-set resamples; chance 0.5)", n="101",
                 statistic=f"AUC = {ms(s['macro_diva'])}", p="–", ci=pct(s["macro_diva"]), bf10="–"),
            dict(id="S3-019", figure="3b", comparison="macro-AUC, RNN h (PC-8, 100 seeds; 1,000 training-set resamples; chance 0.5)", n="101",
                 statistic=f"AUC = {ms(s['macro_rnn'])}", p="–", ci=pct(s["macro_rnn"]), bf10="–"),
            dict(id="S3-020", figure="3b", comparison="ΔAUC, DIVA - RNN h (paired resamples)", n="101",
                 statistic=f"Δ = {ms(s['delta'])}; P(Δ>0) = {ppos(s['delta'])}", p="–", ci=pct(s["delta"]), bf10="–"),
            dict(id="S3-021", figure="3b", comparison=f"ΔAUC depression (one-vs-rest), DIVA - RNN h (paired resamples; {ms(s['dep_diva'])} vs. {ms(s['dep_rnn'])})",
                 n="101", statistic=f"Δ = {ms(s['dep_delta'])}; P(Δ>0) = {ppos(s['dep_delta'], 3)}", p="–", ci=pct(s["dep_delta"]), bf10="–")]
    for id_, j, lab, pd_ in [("S3-022", 0, "η^2 diagnosis \\to perseverance, observed", 3), ("S3-023", 1, "same, env. + noise (d_z = 8, canonical model)", 4)]:
        r = anova(X[:, j], g)
        out.append(dict(id=id_, figure="3c", comparison=lab, n=str(len(g)), statistic=f"η^2 = {r['eta2']:.3f}, F({r['df1']}, {r['df2']}) = {r['F']:.2f}",
                        p=f"{r['p']:.{pd_}f}", ci="–", bf10=f"{r['bf10']:.1f}"))
    return out

def text_rows():
    nll, X, g = _data(); s = auc_summary(8)
    ob, ev = anova(X[:, 0], g), anova(X[:, 1], g); boot = perseveration_bootstrap(X, g)
    sweep = pd.read_csv(RESULTS / "dezfouli/heldout_nll/diva_tau_sweep.csv"); tau = lofo_tau(sweep)
    n_grp = "/".join(str((g == k).sum()) for k in range(3))
    c = np.load(RESULTS / "dezfouli/diagnosis_readout/auc_bootstrap.npz")
    dz = str(pd.read_csv(RESULTS / "dezfouli/latents/diva_step1_z_dz8.csv").filter(regex=r"^z\d+$").shape[1])
    R, C, M = "Results: Dezfouli et al. data", "Fig. 3 caption", "Methods: Dezfouli dataset / decoding"
    T = [(R, "group sizes healthy/depression/bipolar", n_grp, "34/34/33"),
         (R, "RNN held-out NLL, mean ± s.e.m.", f"{nll.nll_rnn.mean():.3f} ± {stats.sem(nll.nll_rnn):.3f}", "0.295 ± 0.016"),
         (R, "simplified hierarchical model NLL, mean ± s.e.m.", f"{nll.nll_simplified_hier.mean():.3f} ± {stats.sem(nll.nll_simplified_hier):.3f}", "0.691 ± 0.001"),
         (R, "macro-AUC DIVA vs. RNN, mean ± bootstrap s.d.", f"{ms(s['macro_diva'])} vs. {ms(s['macro_rnn'])}", "0.647 ± 0.022 vs. 0.586 ± 0.024"),
         (R, "ΔAUC, mean ± s.d.", ms(s["delta"]), "0.061 ± 0.026"),
         (R, "ΔAUC 95% percentile interval", pct(s["delta"]), "[0.010, 0.113]"),
         (R, "DIVA AUC exceeds RNN AUC in % of paired resamples", f"{100 * np.mean(s['delta'] > 0):.0f}%", "99%"),
         (R, "η² observed perseveration ± bootstrap s.d.", f"{ob['eta2']:.3f} ± {np.std(boot[:, 0], ddof=1):.3f}", "0.131 ± 0.062"),
         (R, "number of stratified bootstrap resamples", f"{len(boot):,}", "2,000"),
         (R, "omnibus BF observed -> env.+noise marginalised", f"{ob['bf10']:.1f} to {ev['bf10']:.1f}", "12.1 to 18.0"),
         (R, "η² env.+noise marginalised ± bootstrap s.d.", f"{ev['eta2']:.3f} ± {np.std(boot[:, 1], ddof=1):.3f}", "0.138 ± 0.064"),
         (C, "(b) d_z of the latent", dz, "8"),
         (C, "(b) 95% percentile intervals DIVA, RNN", f"{pct(s['macro_diva'])} and {pct(s['macro_rnn'])}", "[0.595, 0.678] and [0.532, 0.620]"),
         (C, "(b) DIVA higher in % of paired resamples", f"{100 * np.mean(s['delta'] > 0):.0f}%", "99%"),
         (C, "(b) P(ΔAUC > 0)", ppos(s["delta"]), "0.99"),
         (C, "(b) 95% interval of the difference", pct(s["delta"]), "[0.010, 0.113]"),
         (C, "(c) n", str(len(g)), "101"),
         (C, "(c) one-way ANOVA p observed, env.+noise", f"{ob['p']:.3f} and {ev['p']:.4f}", "0.001 and 0.0007"),
         ("Methods: Dezfouli dataset", "participants depression/bipolar/control", f"{(g == 1).sum()}/{(g == 2).sum()}/{(g == 0).sum()}", "34/33/34"),
         ("Methods: Dezfouli networks", "d_z", dz, "8"),
         ("Methods: Dezfouli networks", "LOFO posterior temperature τ* per fold", ", ".join(f"{t:g}" for t in tau.values()), "0.2, 0.2, 0.2"),
         ("Methods: network training", "seeds per outer fold (Dezfouli held-out DIVA)", str(int(sweep.n_seeds.min())), "at least 15"),
         (M, "decoding: group sizes healthy/depression/bipolar and n", f"{n_grp}; {len(g)}", "34/34/33; 101"),
         (M, "decoding: seeds per architecture", str(int(c["n_seeds"])), "100"),
         (M, "decoding: bootstrap resamples", f"{c['auc_diva'].shape[1]:,}", "1,000")]
    return [dict(id=f"T-fig3-{i + 1:02d}", location=l, quantity=q, value=v, expected=e) for i, (l, q, v, e) in enumerate(T)]
