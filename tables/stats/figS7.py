"""Statistics of Fig. S7 (PC1 axis across cohort / extraction scenarios, multi-task data): Table S4 rows S4-069..S4-078 and the numbers of
the SI paragraph "The RNN never develops a working-memory-exploration axis; DIVA always does".
Correlations with working memory use the scenario's participants with a working-memory score (n = 175 in every scenario).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pingouin as pg

from diva.stats import fmt_bf
from tables.stats.fig4 import load, fmt_p, p_pearson

__all__ = ["rows", "text_rows"]

SCEN = [("diva", "has_s1_236", "DIVA z (all session-1 participants)"), ("diva", "both_175", "DIVA z, returners"), ("rnn", "mixed_corr_236", "RNN h, all available data"),
        ("rnn", "s1_extract_236", "RNN h, session 1 only"), ("rnn", "both_full_175", "RNN h, returners, sessions 1+2")]

def _data():
    """Scenario table with switch-rate BF / p and the working-memory sample size of each scenario."""
    sc = load("pc1_axis/pc1_scenarios.csv").set_index(["arch", "regime"]).loc[[(a, r) for a, r, _ in SCEN]]
    part, tg = load("demographics/participants.csv"), load("traits/trait_targets.csv")
    s1, s2, wm = (part.has_s1 == 1).values, (part.has_s2 == 1).values, np.isfinite(tg.WM_composite.values)
    cohort = {"has_s1_236": s1, "both_175": s1 & s2, "mixed_corr_236": s1, "s1_extract_236": s1, "both_full_175": s1 & s2}
    sc["n_wm"] = [int((cohort[r] & wm).sum()) for _, r, _ in SCEN]
    sc["bf_sw_all"] = [float(pg.bayesfactor_pearson(r, int(n))) for r, n in zip(sc.r_sw_all, sc.n)]
    sc["p_sw_all"] = [p_pearson(r, int(n)) for r, n in zip(sc.r_sw_all, sc.n)]
    sc["p_WM_composite"] = [p_pearson(r, n) for r, n in zip(sc.r_WM_composite, sc.n_wm)]
    return sc

def rows():
    """Table S4 rows of Fig. S7."""
    sc = _data(); out = []
    for i, (a, rg, lab) in enumerate(SCEN):
        x = sc.loc[(a, rg)]
        out.append(dict(id=f"S4-0{69 + i}", figure="S7a", comparison=("r(PC1, overall switch rate), " if i == 0 else "same, ") + lab.replace(" (all session-1 participants)", ""),
                        n=str(int(x.n)), statistic=f"r = {x.r_sw_all:.2f}", p=fmt_p(x.p_sw_all), ci="–", bf10=fmt_bf(x.bf_sw_all)))
    for i, (a, rg, lab) in enumerate(SCEN):
        x = sc.loc[(a, rg)]
        out.append(dict(id=f"S4-0{74 + i}", figure="S7b", comparison=("r(PC1, working memory composite), " if i == 0 else "same, ") + lab, n=str(int(x.n_wm)),
                        statistic=f"r = {x.r_WM_composite:.2f}", p=fmt_p(x.p_WM_composite), ci="–", bf10=fmt_bf(x.bf_WM_composite)))
    return out

def text_rows():
    """Numbers of the SI PC1-axis paragraph and the Fig. S7 caption."""
    sc = _data(); x = lambda a, r, c: sc.loc[(a, r), c]
    S, C = "SI: PC1 axis across scenarios", "Fig. S7 caption"
    t = [(S, "r(DIVA PC1, overall switch rate)", f"{x('diva', 'has_s1_236', 'r_sw_all'):.2f}", "0.51"),
         (S, "BF10 r(DIVA PC1, WM), all session-1 participants and returners", f"{fmt_bf(x('diva', 'has_s1_236', 'bf_WM_composite'))} and {fmt_bf(x('diva', 'both_175', 'bf_WM_composite'))}", "7.4e4 and 5.3e4"),
         (S, "r(RNN PC1, switch rate), session 1 only and returners", f"{x('rnn', 's1_extract_236', 'r_sw_all'):.2f} and {x('rnn', 'both_full_175', 'r_sw_all'):.2f}", "0.27 and 0.32"),
         (S, "r(RNN PC1, switch rate), all available data", f"{x('rnn', 'mixed_corr_236', 'r_sw_all'):.2f}", "0.09"),
         (S, "BF10 r(RNN PC1, WM): all available data, session 1 only, returners",
          ", ".join(f"{x('rnn', r, 'bf_WM_composite'):.2f}" for r in ("mixed_corr_236", "s1_extract_236")) + f" and {x('rnn', 'both_full_175', 'bf_WM_composite'):.1f}", "0.14, 0.60 and 2.1"),
         (C, "n per scenario (DIVA all / returners; RNN all available / session 1 / returners)", ", ".join(str(int(v)) for v in sc.n), "236, 175, 236, 236, 175")]
    return [dict(id=f"T-figS7-{i:02d}", location=loc, quantity=q, value=v, expected=e) for i, (loc, q, v, e) in enumerate(t, 1)]
