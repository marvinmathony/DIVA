"""Statistics of Fig. S6 (session coverage, multi-task data): Table S4 rows S4-056..S4-068, and the numbers of the SI section "Session
coverage and the extraction of participant representations" including its Fig. S8 paragraph (task scaling, both-session RNN extraction).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.stats import pearsonr

from diva.paths import RESULTS
from diva.stats import welch_ttest, fmt_bf
from tables.stats.fig4 import load, fmt_p, fmt_ci, fmt_bf2, r2_row, p_pearson

__all__ = ["rows", "text_rows"]

TRAITS_C = [("S4-062", "PANAS_PA", "positive affect (PANAS+)"), ("S4-063", "PANAS_NA", "negative affect (PANAS-)"), ("S4-064", "CEI", "curiosity"),
            ("S4-065", "BIG5_open", "openness")]

def _attrition():
    """Point-biserial r(trait, has-S2) and Welch t-test returners vs non-returners among the session-1 participants, per trait."""
    tg, part = load("traits/trait_targets.csv"), load("demographics/participants.csv"); s1, s2 = (part.has_s1 == 1).values, (part.has_s2 == 1).values
    out = {}
    for _, k, _ in TRAITS_C:
        y = tg[k].values; m = np.isfinite(y) & s1
        out[k] = dict(welch_ttest(y[m & s2], y[m & ~s2]), r=float(pearsonr(y[m], s2[m].astype(float))[0]))
    return out

def _spectrum():
    sp = np.load(RESULTS / "multitask/coverage/pc_has_s2_spectrum.npz")
    return sp["abs_r_rnn"].mean(0), sp["abs_r_rnn"].std(0), sp["var_ratio_rnn"].mean(0)

def rows():
    """Table S4 rows of Fig. S6."""
    r, s, v = _spectrum(); dec = load("coverage/has_s2_decoding.csv").set_index("representation"); att = _attrition()
    mixed, s1x = load("trait_readout/loo_r2_all_available_data.csv").set_index("target"), load("trait_readout/loo_r2_session1_extraction.csv").set_index("target")
    comp = ["|r|(PC1 score, has-S2), RNN h all available data; mean ± s.d. over 10 seeds (PC1 {:.0%} var.)", "same, PC2 ({:.0%} var.)", "same, PC3 ({:.0%} var.)"]
    out = [dict(id=f"S4-0{56 + j}", figure="S6a", comparison=comp[j].format(v[j]), n="236", statistic=f"|r| = {r[j]:.2f} ± {s[j]:.2f}", p="–", ci="–", bf10="–")
           for j in range(3)]
    for id, rep, lab in (("S4-059", "rnn_all_available_data", "RNN h (all available data)"), ("S4-060", "diva_z", "DIVA z"), ("S4-061", "rnn_session1_only", "RNN h (session 1 only)")):
        d = dec.loc[rep]
        out.append(dict(id=id, figure="S6b", comparison=f"has-S2 decodability, {lab}, LOO r (one-sided)", n=str(int(d.n)), statistic=f"r = {d.pearson_r:.2f}",
                        p=fmt_p(p_pearson(d.pearson_r, int(d.n), "greater")), ci="–", bf10=fmt_bf2(d.bf10_greater)))
    for id, k, lab in TRAITS_C:
        a = att[k]
        out.append(dict(id=id, figure="S6c", comparison=f"{lab}, returners - non-returners (Welch; point-biserial r = {a['r']:.2f})", n=f"{a['n1']}/{a['n2']}",
                        statistic=f"t({a['df']:.1f}) = {a['t']:.2f}", p=fmt_p(a["p"]), ci=fmt_ci(a["ci_low"], a["ci_high"]), bf10=fmt_bf(a["bf10"])))
    out += [r2_row("S4-066", "S6d", "LOO R^2 working memory (composite), RNN h, all available data", mixed, "rnn", "WM_composite"),
            r2_row("S4-067", "S6d", "LOO R^2 working memory (composite), RNN h, session 1 only", s1x, "rnn", "WM_composite"),
            r2_row("S4-068", "S6d", "LOO R^2 working memory (composite), DIVA z", s1x, "diva", "WM_composite")]
    return out

def text_rows():
    """Numbers of the SI coverage section, the Fig. S6 and Fig. S8 captions and the task-scaling (Fig. S8) paragraph."""
    part = load("demographics/participants.csv"); s1, s2 = part.has_s1 == 1, part.has_s2 == 1
    r, s, v = _spectrum(); dec = load("coverage/has_s2_decoding.csv").set_index("representation"); att = _attrition()
    mixed, s1x = load("trait_readout/loo_r2_all_available_data.csv").set_index("target"), load("trait_readout/loo_r2_session1_extraction.csv").set_index("target")
    both = load("trait_readout/loo_r2_returners_both_sessions.csv")
    quest = ["PANAS_PA", "PANAS_NA", "STICSA", "PHQ", "CEI", "BIG5_open", "AxDep", "posMood", "negMood", "Exp"]
    q_max = max(mixed.loc[quest, ["diva_r2", "rnn_r2"]].values.max(), s1x.loc[quest, ["diva_r2", "rnn_r2"]].values.max(), both.r2.max())
    ds = load("datascaling/wm_readout_both_sessions.csv").groupby(["arch", "ntasks"]).canonical_r2.mean()
    wm = lambda t, a: t.loc["WM_composite", f"{a}_r2"]
    pone = lambda rep: fmt_p(p_pearson(dec.pearson_r[rep], int(dec.n[rep]), "greater"))
    S, C6, C8 = "SI: session coverage", "Fig. S6 caption", "Fig. S8 caption"
    t = [(S, "session-1 participants who did not return for session 2", f"{int((s1 & ~s2).sum())} of {int(s1.sum())}", "61 of 236"),
         (S, "|r|(PC1..3, has-S2), RNN h all available data", ", ".join(f"{x:.2f}" for x in r[:3]), "0.40, 0.37, 0.29"),
         (S, "LOO r of has-S2 from RNN h (all available data)", f"{dec.pearson_r['rnn_all_available_data']:.2f}", "0.72"),
         (S, "LOO r of has-S2 from DIVA z", f"{dec.pearson_r['diva_z']:.2f}", "0.12"),
         (S, "LOO r of has-S2 from RNN h (session 1 only)", f"{dec.pearson_r['rnn_session1_only']:.2f}", "-0.13"),
         (S, "point-biserial r(positive affect, has-S2)", f"{att['PANAS_PA']['r']:.2f}", "-0.24"),
         (S, "point-biserial r(openness, has-S2)", f"{att['BIG5_open']['r']:.2f}", "0.14"),
         (S, "WM composite LOO R^2, RNN h all available data", f"{wm(mixed, 'rnn'):.3f}", "0.070"),
         (S, "WM composite LOO R^2, RNN h session 1 only", f"{wm(s1x, 'rnn'):.3f}", "0.026"),
         (S, "WM composite LOO R^2, DIVA z", f"{wm(s1x, 'diva'):.3f}", "0.119"),
         (S, "largest questionnaire LOO R^2 over models and regimes (returners regime: 4 measures computed)", f"≤ {q_max:.3f}", "≤ 0.002"),
         (S, "Fig. S8 paragraph: RNN WM R^2 for 1/2/3 training tasks (both-session extraction)", ", ".join(f"{ds['rnn', k]:.3f}" for k in (1, 2, 3)), "0.043, 0.050, 0.070"),
         (S, "Fig. S8 paragraph: DIVA WM R^2 for 1/2/3 training tasks", ", ".join(f"{ds['diva', k]:.3f}" for k in (1, 2, 3)), "0.051, 0.091, 0.119"),
         (S, "convention paragraph: RNN WM R^2 session 1 vs both sessions", f"{wm(s1x, 'rnn'):.3f} vs {wm(mixed, 'rnn'):.3f}", "0.026 vs 0.070"),
         (S, "convention paragraph: RNN (both sessions) vs DIVA WM R^2", f"{wm(mixed, 'rnn'):.3f} vs {wm(s1x, 'diva'):.3f}", "0.070 vs 0.119"),
         (C6, "returners among session-1 participants", f"{int((s1 & s2).sum())} of {int(s1.sum())}", "175 of 236"),
         (C6, "b: n", str(int(dec.n.iloc[0])), "236"),
         (C6, "b: one-sided p, RNN all available data / DIVA z / RNN session 1", f"{pone('rnn_all_available_data')}, {pone('diva_z')}, {pone('rnn_session1_only')}", "<0.001, 0.034, 0.980"),
         (C6, "d: n", str(int(mixed.loc["WM_composite", "n"])), "175"),
         (C8, "n (working memory, returners)", str(int(load("datascaling/wm_readout_both_sessions.csv").n.unique()[0])), "175")]
    return [dict(id=f"T-figS6-{i:02d}", location=loc, quantity=q, value=v, expected=e) for i, (loc, q, v, e) in enumerate(t, 1)]
