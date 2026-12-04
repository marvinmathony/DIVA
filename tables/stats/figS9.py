"""Statistics of Fig. S9 (d_z ablation of the decoding analyses): Table S4 rows S9, S9a-S9f and the numbers of the SI section
'Choice of the latent dimensionality' (decoding paragraphs) and the Fig. S9 caption."""
import numpy as np
import pandas as pd
from scipy import stats

from diva.paths import RESULTS
from diva.stats import paired_ttest, one_sample_ttest, fmt_bf
from tables.stats.fig3 import auc_summary, fmt_t, fmt_ci, fmt_p

__all__ = ["rows", "text_rows"]

Z, ZD, ZE = [1, 2, 3, 5, 8], [1, 2, 3, 5, 8, 10, 12], [1, 2, 3, 5, 8, 10, 12, 15]
SEC = "choice of the latent dimensionality: decoding (Fig. S9)"

def nz(s): return s.replace("-0.000", "0.000") if s.startswith("-0.000") else s   # an effect that rounds to zero is printed unsigned
def ms(x, d=3): return f"{nz(f'{np.mean(x):.{d}f}')} ± {np.std(x, ddof=1):.{d}f}"
def pct(x, d=3): lo, hi = np.percentile(x, [2.5, 97.5]); return fmt_ci(lo, hi, d)
def r_p(r, n): t = r * np.sqrt((n - 2) / (1 - r ** 2)); return 2 * stats.t.sf(abs(t), n - 2)   # two-sided p of a Pearson r

def _syn():
    """Per-dataset simulated-data read-outs: alpha R^2 (seed mean) per d_z and architecture, |r(PC1, alpha)|, environment accuracy."""
    per = pd.read_csv(RESULTS / "synthetic/dz_ablation/alpha_decoding.csv").groupby(["dz", "arch", "dataset"]).agg(
        r2=("r2", "mean"), r_pc1=("r_pc1", lambda v: np.abs(v).mean())).reset_index()
    r2 = {z: per[per.dz == z].pivot(index="dataset", columns="arch", values="r2") for z in Z}
    rpc = {z: per[(per.dz == z) & (per.arch == "diva")].r_pc1 for z in Z}
    env = pd.read_csv(RESULTS / "synthetic/dz_ablation/env_decoding.csv")
    acc = {z: env[env.dz == z].pivot_table(index="dataset", columns="model", values="accuracy") for z in Z}
    s1 = pd.read_csv(RESULTS / "synthetic/dz_ablation/step1_alpha_r2_training_agents.csv")
    step1 = {z: s1[s1.dz == z].groupby("dataset").r2_z.mean() for z in Z}
    return r2, rpc, acc, step1

def _mt():
    w = pd.read_csv(RESULTS / "multitask/dz_ablation/wm_readout.csv").set_index("dz").loc[ZE]
    pc = pd.read_csv(RESULTS / "multitask/dz_ablation/pc1_correlations.csv")
    ref = pd.read_csv(RESULTS / "multitask/dz_ablation/rnn_pc1_reference.csv").iloc[0]
    return w, pc, ref

def rows():
    r2, rpc, acc, step1 = _syn(); w, pc, ref = _mt(); out = []
    row = lambda id_, fig, comp, n, st, p="–", ci="–", bf="–": dict(id=id_, figure=fig, comparison=comp, n=str(n), statistic=st, p=p, ci=ci, bf10=bf)
    for i, z in enumerate(Z):
        q = r2[z]; r = paired_ttest(q.diva, q.rnn)
        comp = f"α decoding, DIVA - RNN, d_z = {z} ({q.diva.mean():.2f} vs {q.rnn.mean():.2f})" if i == 0 else f"same, d_z = {z} ({q.diva.mean():.2f} vs {q.rnn.mean():.2f})"
        out.append(row(f"S4-{79 + i:03d}", "S9a", comp, r["n"], fmt_t(r), fmt_p(r["p"]), fmt_ci(r["ci_low"], r["ci_high"], 2), fmt_bf(r["bf10"])))
    out.append(row("S4-084", "S9b", "|r|(PC1 of z, α), d_z = 1, 2, 3, 5, 8 (mean ± s.e.m. over datasets)", len(rpc[1]),
                   "|r| = " + ", ".join(f"{rpc[z].mean():.2f} ± {rpc[z].sem():.2f}" for z in Z)))
    r = one_sample_ttest(acc[1].diva_z, 1 / 3)
    out.append(row("S4-085", "S9c", f"environment decoding accuracy, DIVA z - chance (1/3), d_z = 1 ({acc[1].diva_z.mean():.2f})", r["n"], fmt_t(r), fmt_p(r["p"]),
                   fmt_ci(r["ci_low"], r["ci_high"]), fmt_bf(r["bf10"])))
    out.append(row("S4-086", "S9c", "environment decoding accuracy, DIVA z, d_z = 2, 3, 5, 8 (mean ± s.e.m.)", len(acc[2]),
                   ", ".join(f"{acc[z].diva_z.mean():.2f} ± {acc[z].diva_z.sem():.2f}" for z in Z[1:])))
    out.append(row("S4-087", "S9c", "environment decoding accuracy, CPRNN h (PC-d_z), d_z = 1, 2, 3, 5, 8", len(acc[1]), ", ".join(f"{acc[z].cprnn_h.mean():.2f}" for z in Z)))
    out.append(row("S4-088", "S9", "α decoding from the step-1 embedding (training agents), d_z = 8 vs d_z = 1 (not shown)", len(step1[8]),
                   f"R^2 = {step1[8].mean():.2f} ± {step1[8].sem():.2f} vs {step1[1].mean():.2f} ± {step1[1].sem():.2f}"))
    i = 89
    for z in ZD:
        s = auc_summary(z)
        out.append(row(f"S4-{i:03d}", "S9d", f"macro-AUC, DIVA z, d_z = {z}" + (" (100 seeds per architecture, 1,000 training-set resamples; chance 0.5)" if z == 1 else ""),
                       101, f"AUC = {ms(s['macro_diva'])}", ci=pct(s["macro_diva"])))
        out.append(row(f"S4-{i + 1:03d}", "S9d", f"macro-AUC, RNN h (PC-{z}), d_z = {z}", 101, f"AUC = {ms(s['macro_rnn'])}", ci=pct(s["macro_rnn"]))); i += 2
    for z in ZD:
        s = auc_summary(z)
        out.append(row(f"S4-{i:03d}", "S9d", f"ΔAUC, DIVA - RNN h, d_z = {z} (paired resamples)" if z == 1 else f"same, d_z = {z}", 101,
                       f"Δ = {ms(s['delta'])}; P(Δ>0) = {np.mean(s['delta'] > 0):.2f}", ci=pct(s["delta"]))); i += 1
    for z in (8, 10):
        s = auc_summary(z)
        out += [row(f"S4-{i:03d}", "S9d", f"one-vs-rest AUC depression, DIVA z, d_z = {z}", 101, f"AUC = {ms(s['dep_diva'])}", ci=pct(s["dep_diva"])),
                row(f"S4-{i + 1:03d}", "S9d", f"one-vs-rest AUC depression, RNN h (PC-{z}), d_z = {z}", 101, f"AUC = {ms(s['dep_rnn'])}", ci=pct(s["dep_rnn"])),
                row(f"S4-{i + 2:03d}", "S9d", f"ΔAUC depression (one-vs-rest), DIVA - RNN h, d_z = {z}", 101,
                    f"Δ = {ms(s['dep_delta'])}; P(Δ>0) = {np.mean(s['dep_delta'] > 0):.3f}", ci=pct(s["dep_delta"]))]; i += 3
    pp = lambda p: "≤ 0.0001" if p < 1e-4 else fmt_p(p)   # permutation p at its floor 1/10,001 (10,000 permutations)
    for a, lab in (("diva", "LOO R^2 working memory (composite), DIVA"), ("rnn", "LOO R^2 working memory (composite), RNN (PC-d_z)")):
        for j, z in enumerate(ZE):
            r = w.loc[z]
            comp = f"{lab}, d_z = {z}" if j == 0 else f"same, d_z = {z}" + (" (full hidden state)" if a == "rnn" and z == 15 else "")
            out.append(row(f"S4-{i:03d}", "S9e", comp, int(r.n), f"R^2 = {r[f'{a}_r2']:.3f} ± {r[f'{a}_sd']:.3f}", pp(r[f"{a}_perm_p"]),
                           bf=fmt_bf(r[f"{a}_bf"]) if r[f"{a}_r2"] > 0 else "–")); i += 1   # one-sided BF only for a positive read-out
    for tgt, lab in (("WM_composite", "r(PC1, working memory composite)"), ("switch_rate", "r(PC1, switch rate)")):
        for j, z in enumerate(Z):
            r = pc[(pc.dz == z) & (pc.target == tgt)].iloc[0]
            out.append(row(f"S4-{i:03d}", "S9f", f"{lab}, d_z = {z}" if j == 0 else f"same, d_z = {z}", int(r.n), f"r = {r.r:.2f}", fmt_p(r_p(r.r, r.n)),
                           bf=fmt_bf(r.bf10))); i += 1
    return out

def text_rows():
    r2, rpc, acc, step1 = _syn(); w, pc, ref = _mt()
    S, D, M, C = "SI d_z section: simulated data", "SI d_z section: Dezfouli et al. data", "SI d_z section: multi-task data", "Fig. S9 caption"
    seeds = pd.read_csv(RESULTS / "synthetic/dz_ablation/alpha_decoding.csv").groupby(["dz", "arch", "dataset"]).seed.nunique()
    au = {z: auc_summary(z) for z in ZD}
    c = np.load(RESULTS / "dezfouli/diagnosis_readout/auc_bootstrap.npz")
    j2 = lambda xs, d=2: ", ".join(f"{x:.{d}f}" for x in xs)
    rng2 = lambda xs, d=2: f"{min(xs):.{d}f}–{max(xs):.{d}f}"
    wm = lambda z: pc[(pc.dz == z) & (pc.target == "WM_composite")].r.iloc[0]
    sw = lambda z: pc[(pc.dz == z) & (pc.target == "switch_rate")].r.iloc[0]
    dep_other = [au[z]["dep_diva"].mean() for z in ZD if z not in (8, 10)]
    T = [("SI d_z section: introduction", "seeds per simulated dataset / Dezfouli seeds per architecture", f"{seeds.max()} / {int(c['n_seeds'])}", "5 / 100"),
         (S, "α LOO R² DIVA, d_z = 1, 2, 3, 5 (mean ± s.e.m.)", ", ".join(f"{r2[z].diva.mean():.2f} ± {r2[z].diva.sem():.2f}" for z in Z[:4]),
          "0.66 ± 0.01, 0.67 ± 0.01, 0.59 ± 0.01, 0.59 ± 0.02"),
         (S, "α LOO R² DIVA, d_z = 8", f"{r2[8].diva.mean():.2f} ± {r2[8].diva.sem():.2f}", "0.21 ± 0.05"),
         (S, "α LOO R² RNN, d_z = 1, 2, 3, 5, 8", j2([r2[z].rnn.mean() for z in Z]), "0.49, 0.50, 0.56, 0.58, 0.61"),
         (S, "|r| between α and PC1 of z", j2([rpc[z].mean() for z in Z]), "0.81, 0.81, 0.75, 0.72, 0.29"),
         (S, "environment decoding from z, d_z = 1", f"{acc[1].diva_z.mean():.2f}", "0.38"),
         (S, "environment decoding from z, d_z = 2, 3, 5, 8", j2([acc[z].diva_z.mean() for z in Z[1:]]), "0.48, 0.66, 0.72, 0.82"),
         (S, "environment decoding, CPRNN hidden state range", rng2([acc[z].cprnn_h.mean() for z in Z]), "0.56–0.88"),
         (S, "step-1 embedding LOO R² (training agents) at d_z = 8, d_z = 1", f"{step1[8].mean():.2f}, {step1[1].mean():.2f}", "0.47, 0.48"),
         (D, "macro-AUC DIVA, d_z = 1, 2, 3, 5, 8, 10, 12", j2([au[z]["macro_diva"].mean() for z in ZD]), "0.61, 0.60, 0.60, 0.61, 0.65, 0.65, 0.63"),
         (D, "all 95% intervals of DIVA's AUC above chance", str(all(np.percentile(au[z]["macro_diva"], 2.5) > 0.5 for z in ZD)), "True"),
         (D, "macro-AUC RNN, d_z = 1, 2, 3, 5, 8, 10, 12", j2([au[z]["macro_rnn"].mean() for z in ZD]), "0.61, 0.59, 0.59, 0.59, 0.59, 0.59, 0.59"),
         (D, "ΔAUC, d_z = 1, 2, 3, 5, 8, 10, 12", ", ".join(nz(f"{au[z]['delta'].mean():.3f}") for z in ZD), "0.000, 0.008, 0.017, 0.026, 0.061, 0.063, 0.043"),
         (D, "P(ΔAUC > 0), d_z = 1, 2, 3, 5, 8, 10, 12", j2([np.mean(au[z]["delta"] > 0) for z in ZD]), "0.51, 0.66, 0.79, 0.84, 0.99, 0.99, 0.94"),
         (D, "d_z whose 95% interval of ΔAUC excludes zero", ", ".join(str(z) for z in ZD if np.percentile(au[z]["delta"], 2.5) > 0), "8, 10"),
         (D, "95% intervals of ΔAUC at d_z = 8, 10", f"{pct(au[8]['delta'])}, {pct(au[10]['delta'])}", "[0.010, 0.113], [0.010, 0.114]"),
         (D, "depression one-vs-rest AUC of z at d_z = 8 and 10", f"{au[8]['dep_diva'].mean():.2f} and {au[10]['dep_diva'].mean():.2f}", "0.58 and 0.58"),
         (D, "95% interval of the depression AUC of z (d_z = 8, 10)", f"{pct(au[8]['dep_diva'], 2)}, {pct(au[10]['dep_diva'], 2)}", "[0.47, 0.64], [0.47, 0.64]"),
         (D, "depression AUC of z at the other d_z (range)", rng2(dep_other), "0.46–0.52"),
         (D, "depression AUC of the RNN at every d_z (range)", rng2([au[z]["dep_rnn"].mean() for z in ZD]), "0.42–0.46"),
         (D, "P(ΔAUC > 0) depression, d_z = 8 and 10", f"{np.mean(au[8]['dep_delta'] > 0):.3f} and {np.mean(au[10]['dep_delta'] > 0):.3f}", "0.995 and 0.995"),
         (D, "resamples", f"{len(au[8]['delta'])}", "1000"),
         (D, "macro P(ΔAUC > 0) at d_z = 8 (Fig. S9d)", f"{np.mean(au[8]['delta'] > 0):.2f}", "0.99"),
         (D, "% of paired resamples with DIVA ahead at d_z = 8", f"{100 * np.mean(au[8]['delta'] > 0):.0f}%", "99%"),
         (M, "WM R² DIVA, d_z = 1, 2, 3, 5, 8, 10, 12, 15", j2(w.diva_r2, 3), "0.110, 0.104, 0.119, 0.104, 0.107, 0.091, 0.125, 0.102"),
         (M, "WM R² RNN, d_z = 1, 2, 3, 5, 8", j2(w.rnn_r2.loc[Z], 3), "-0.003, 0.003, 0.026, 0.051, 0.079"),
         (M, "WM R² RNN, d_z = 10, 12, 15", j2(w.rnn_r2.loc[[10, 12, 15]], 3), "0.090, 0.082, 0.091"),
         (M, "DIVA - RNN difference from d_z = 8 on (range)", rng2((w.diva_r2 - w.rnn_r2).abs().loc[[8, 10, 12, 15]], 3), "0.001–0.043"),
         (M, "bootstrap s.d. from d_z = 8 on (range)", rng2(np.r_[w.diva_sd.loc[[8, 10, 12, 15]], w.rnn_sd.loc[[8, 10, 12, 15]]]), "0.02–0.03"),
         (M, "full hidden state (d_z = 15): RNN vs. DIVA R²", f"{w.rnn_r2.loc[15]:.3f} vs. {w.diva_r2.loc[15]:.3f}", "0.091 vs. 0.102"),
         (M, "r(PC1 of z, WM) over d_z (range)", f"{max(wm(z) for z in Z):.2f} to {min(wm(z) for z in Z):.2f}", "-0.31 to -0.38"),
         (M, "r(PC1 of RNN h, WM) and BF10", f"{ref.r_wm_composite:.2f}, {ref.bf10_wm_composite:.2f}", "-0.15, 0.60"),
         (M, "r(PC1 of z, switch rate) at d_z = 1", f"{sw(1):.2f}", "0.77"),
         (M, "r(PC1 of z, switch rate) at d_z = 2–3 (range)", rng2([sw(2), sw(3)]), "0.48–0.51"),
         (M, "r(PC1 of z, switch rate) at d_z ≥ 5 (range)", rng2([sw(5), sw(8)]), "0.24–0.28"),
         (C, "(a) p of DIVA vs. RNN, d_z = 1, 2, 3, 5, 8", ", ".join(fmt_p(paired_ttest(r2[z].diva, r2[z].rnn)["p"]) for z in Z), "0.003, 0.004, 0.267, 0.703, <0.001"),
         (C, "(a) seeds per dataset, datasets", f"{seeds.max()}, {len(r2[1])}", "5, 10"),
         (C, "(d) seeds per architecture, resamples", f"{int(c['n_seeds'])}, {c['auc_diva'].shape[1]:,}", "100, 1,000")]
    return [dict(id=f"T-figS9-{i + 1:02d}", location=l, quantity=q, value=v, expected=e) for i, (l, q, v, e) in enumerate(T)]
