"""Statistics of Fig. S10 (d_z ablation of the held-out likelihoods): Table S4 rows S10a-S10c and the numbers of the SI paragraph
'Predictive performance' (section 'Choice of the latent dimensionality') and the Fig. S10 caption."""
import pandas as pd

from diva.paths import RESULTS
from diva.stats import paired_ttest, fmt_bf
from tables.stats.fig3 import fmt_t, fmt_ci, fmt_p, fmt_bf2

__all__ = ["rows", "text_rows"]

PUB = dict(synthetic=1, dezfouli=8, multitask=3)
ZS  = dict(synthetic=[1, 2, 3, 5, 8], dezfouli=[1, 2, 3, 5, 8, 10, 12], multitask=[1, 2, 3, 5, 8])

def _t(ds): return pd.read_csv(RESULTS / f"{ds}/dz_ablation/heldout_nll_dz.csv")
def _row(id_, fig, comp, r, d): return dict(id=id_, figure=fig, comparison=comp, n=str(r["n"]), statistic=fmt_t(r), p=fmt_p(r["p"]),
                                            ci=fmt_ci(r["ci_low"], r["ci_high"], d), bf10=fmt_bf2(r["bf10"]))
def _bound(id_, fig, comp, rs):
    """'every d_z' row: the weakest of the per-d_z tests (largest t of the negative differences, smallest BF)."""
    return dict(id=id_, figure=fig, comparison=comp, n=str(rs[0]["n"]), statistic=f"t({rs[0]['df']}) ≤ {max(r['t'] for r in rs):.2f}",
                p=fmt_p(max(r["p"] for r in rs)), ci="–", bf10=f"≥ {fmt_bf(min(r['bf10'] for r in rs))}")

def rows():
    out = []; t = _t("synthetic"); zs = ZS["synthetic"]
    for i, z in enumerate(zs):
        d = t[f"nll_diva_dz{z}"]; comp = f"({d.mean():.1f} vs {t.nll_rnn.mean():.1f})"
        out.append(_row(f"S4-{142 + i}", "S10a", f"DIVA - RNN, simulated, d_z = {z} {comp}" if i == 0 else f"same, d_z = {z} {comp}", paired_ttest(d, t.nll_rnn), 2))
    for i, z in enumerate(zs[1:]):
        out.append(_row(f"S4-{147 + i}", "S10a", f"DIVA d_z = {z} - DIVA d_z = 1" + (" (published)" if i == 0 else ""), paired_ttest(t[f"nll_diva_dz{z}"], t.nll_diva_dz1), 2))
    t = _t("dezfouli"); others = [z for z in ZS["dezfouli"] if z != 8]
    for i, z in enumerate(others):
        out.append(_row(f"S4-{151 + i}", "S10b", f"DIVA d_z = {z} - DIVA d_z = 8" + (" (published), Dezfouli et al." if i == 0 else ""),
                        paired_ttest(t[f"nll_diva_dz{z}"], t.nll_diva_dz8), 3))
    for i, z in enumerate(ZS["dezfouli"]):
        out.append(_row(f"S4-{157 + i}", "S10b", f"DIVA - best hier., d_z = {z}", paired_ttest(t[f"nll_diva_dz{z}"], t.nll_best_hier), 3))
    out += [_bound("S4-164", "S10b", "DIVA - CPRNN, every d_z", [paired_ttest(t[f"nll_diva_dz{z}"], t[f"nll_cprnn_dz{z}"]) for z in ZS["dezfouli"]]),
            _bound("S4-165", "S10b", "RNN - DIVA, every d_z", [paired_ttest(t.nll_rnn, t[f"nll_diva_dz{z}"]) for z in ZS["dezfouli"]])]
    t = _t("multitask")
    for i, z in enumerate([1, 2, 5, 8]):
        out.append(_row(f"S4-{166 + i}", "S10c", f"DIVA d_z = {z} - DIVA d_z = 3" + (" (published), multi-task" if i == 0 else ""),
                        paired_ttest(t[f"nll_diva_dz{z}"], t.nll_diva_dz3), 3))
    out += [_bound("S4-170", "S10c", "DIVA - best hier., every d_z", [paired_ttest(t[f"nll_diva_dz{z}"], t.nll_best_hier) for z in ZS["multitask"]]),
            _bound("S4-171", "S10c", "DIVA - CPRNN, every d_z", [paired_ttest(t[f"nll_diva_dz{z}"], t[f"nll_cprnn_dz{z}"]) for z in ZS["multitask"]]),
            _bound("S4-172", "S10c", "RNN - DIVA, every d_z", [paired_ttest(t.nll_rnn, t[f"nll_diva_dz{z}"]) for z in ZS["multitask"]])]
    return out

def text_rows():
    P, C = "SI d_z section: predictive performance", "Fig. S10 caption"
    T = []
    for ds, d in (("synthetic", 1), ("dezfouli", 3), ("multitask", 3)):
        t = _t(ds); zs = ZS[ds]; ref = t[f"nll_diva_dz{PUB[ds]}"]
        diff = {z: (t[f"nll_diva_dz{z}"] - ref).mean() for z in zs if z != PUB[ds]}   # this d_z minus the published d_z
        pv = {z: paired_ttest(ref, t[f"nll_diva_dz{z}"])["p"] for z in zs if z != PUB[ds]}
        T.append((P, f"{ds}: DIVA NLL, d_z = {', '.join(map(str, zs))}", ", ".join(f"{t[f'nll_diva_dz{z}'].mean():.{d}f}" for z in zs), None))
        T.append((P, f"{ds}: RNN NLL", f"{t.nll_rnn.mean():.{d}f}", None))
        if ds != "synthetic":
            T.append((P, f"{ds}: best hierarchical cognitive model NLL", f"{t.nll_best_hier.mean():.{d}f}", None))
            T.append((P, f"{ds}: DIVA better than best hier. and CPRNN, worse than RNN at every d_z",
                      str(all(t.nll_rnn.mean() < t[f"nll_diva_dz{z}"].mean() < min(t.nll_best_hier.mean(), t[f"nll_cprnn_dz{z}"].mean()) for z in zs)), "True"))
        T.append((C, f"{ds}: p of DIVA at d_z vs. published d_z ({', '.join(map(str, pv))})", ", ".join(fmt_p(p) for p in pv.values()), None))
        if ds == "synthetic":
            T.append((P, "synthetic: cost of d_z = 3 and 5 / d_z = 8 vs. d_z = 1 (nats per agent)", f"{diff[3]:.1f}–{diff[5]:.1f} / {diff[8]:.1f}", "0.2–0.3 / 1.1"))
        if ds == "dezfouli":
            gain = [-diff[z] for z in (1, 2, 3, 5)]
            T.append((P, "dezfouli: advantage of every smaller d_z over d_z = 8 (range)", f"{min(gain):.3f}–{max(gain):.3f}", "0.010–0.016"))
        if ds == "multitask":
            T.append((P, "multitask: d_z = 1, 2, 5, 8 minus d_z = 3", ", ".join(nz_sign(diff[z]) for z in (1, 2, 5, 8)), "-0.010, 0.000, +0.008, +0.018"))
        T.append((C, f"{ds}: n", str(len(t)), None))
    EXP = {"synthetic: DIVA NLL, d_z = 1, 2, 3, 5, 8": "99.6, 99.6, 99.8, 99.9, 100.7", "synthetic: RNN NLL": "99.9",
           "synthetic: p of DIVA at d_z vs. published d_z (2, 3, 5, 8)": "0.955, 0.002, <0.001, <0.001", "synthetic: n": "10",
           "dezfouli: DIVA NLL, d_z = 1, 2, 3, 5, 8, 10, 12": "0.325, 0.327, 0.323, 0.328, 0.338, 0.340, 0.343", "dezfouli: RNN NLL": "0.295",
           "dezfouli: best hierarchical cognitive model NLL": "0.370",
           "dezfouli: p of DIVA at d_z vs. published d_z (1, 2, 3, 5, 10, 12)": "<0.001, <0.001, <0.001, <0.001, 0.453, <0.001",
           "dezfouli: n": "101", "multitask: DIVA NLL, d_z = 1, 2, 3, 5, 8": "0.542, 0.552, 0.552, 0.561, 0.570", "multitask: RNN NLL": "0.521",
           "multitask: best hierarchical cognitive model NLL": "0.599", "multitask: p of DIVA at d_z vs. published d_z (1, 2, 5, 8)": "<0.001, 0.579, <0.001, <0.001",
           "multitask: n": "238"}
    return [dict(id=f"T-figS10-{i + 1:02d}", location=l, quantity=q, value=v, expected=e if e is not None else EXP[q]) for i, (l, q, v, e) in enumerate(T)]

def nz_sign(x): s = f"{x:+.3f}"; return "0.000" if s[1:] == "0.000" else s   # signed difference, unsigned when it rounds to zero
