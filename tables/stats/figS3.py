"""Statistics of Supplementary Fig. S3 (step-1 embeddings versus step-2 posteriors): Table S4 rows S4-022..S4-052 and the numbers of
Supplementary Section 3. Synthetic tests are paired over datasets (seed-averaged per dataset); human rows summarise training-set bootstraps.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd

from diva.paths import RESULTS
from diva.stats import paired_ttest
from tables.stats.fig2 import fmt_p, table_row

__all__ = ["rows", "text_rows"]

A = RESULTS / "synthetic/amortisation"
N_PART = dict(diagnosis_macroAUC=101, WM_composite_R2=175, BIG5_open_R2=236)   # participants entering the human read-outs (Dezfouli; multi-task WM, openness)


def _per_dataset(name):
    d = pd.read_csv(A / f"{name}.csv")
    return d.groupby([c for c in ("pool", "d_z", "n_trials", "dataset") if c in d.columns]).mean(numeric_only=True).reset_index()


def _data():
    P = pd.read_csv(A / "training_agents_alpha_r2.csv").pivot_table(index=["cohort", "dataset"], columns="variant", values="r2")
    dz = _per_dataset("dz").pivot_table(index="dataset", columns="d_z", values=["r2_z", "r2_mu", "fid"])
    n1 = _per_dataset("n100").pivot_table(index="dataset", columns=["pool", "d_z"], values=["r2_z", "r2_mu"])
    cv = _per_dataset("curve").pivot_table(index="dataset", columns=["d_z", "n_trials"], values=["r2_z", "r2_mu"])
    hum = pd.concat([pd.read_csv(RESULTS / f"{d}/amortisation/readout_summary.csv") for d in ("dezfouli", "multitask")]).set_index(["target", "name"])
    fid = {d: pd.read_csv(RESULTS / f"{d}/amortisation/fidelity.csv").fid for d in ("dezfouli", "multitask")}
    return P, dz, n1, cv, hum, fid


def _boot_row(id, comparison, hum, target, pair):
    r = hum.loc[(target, pair)]
    return dict(id=id, figure="S3d", comparison=comparison, n=str(N_PART[target]), statistic=f"Δ = {r['mean']:.3f} ± {r.sd:.3f}; P(Δ>0) = {r.p_gt:.2f}", p="–",
                ci=f"[{r.lo:.3f}, {r.hi:.3f}]", bf10="–")


def rows():
    """Table S4 rows of Fig. S3."""
    P, dz, n1, cv, hum, fid = _data()
    vs = lambda x, y, dec=2, sep="vs": f" ({np.mean(x):.{dec}f} {sep} {np.mean(y):.{dec}f})"
    out = [table_row(id, "S3a", lab + vs(P[a], P[b]), paired_ttest(P[a], P[b]))
           for id, lab, a, b in (("S4-022", "α decoding, ẑ - RNN h (1 PC)", "step1_z", "RNN_h_1PC"), ("S4-023", "α decoding, μ - ẑ", "step2_mu", "step1_z"),
                                 ("S4-024", "α decoding, μ - RNN h (1 PC)", "step2_mu", "RNN_h_1PC"))]
    out += [table_row(f"S4-{25 + i:03d}", "S3b", f"α decoding, μ - ẑ, d_z = {k}" + vs(dz.r2_mu[k], dz.r2_z[k]), paired_ttest(dz.r2_mu[k], dz.r2_z[k]))
            for i, k in enumerate((1, 2, 3, 5, 8))]
    out += [table_row(f"S4-{30 + i:03d}", "S3b", f"variance in ẑ explained by μ (leave-one-out R^2), d_z = {a} - d_z = {b}" + vs(dz.fid[a], dz.fid[b], sep="vs."),
                      paired_ttest(dz.fid[a], dz.fid[b])) for i, (a, b) in enumerate(((1, 8), (1, 2), (2, 3), (3, 5), (5, 8)))]
    out += [table_row(f"S4-{35 + i:03d}", "S3b", f"N = 100 agents: α decoding, μ - ẑ, d_z = {k}" + vs(n1.r2_mu["n100", k], n1.r2_z["n100", k]),
                      paired_ttest(n1.r2_mu["n100", k], n1.r2_z["n100", k])) for i, k in enumerate((1, 3))]
    out += [table_row(f"S4-{37 + i:03d}", "S3b", f"α decoding from ẑ, N = 100 - N = 200 models (same 100 agents), d_z = {k}" + vs(n1.r2_z["n100", k], n1.r2_z["n200_same", k]),
                      paired_ttest(n1.r2_z["n100", k], n1.r2_z["n200_same", k])) for i, k in enumerate((1, 3))]
    out += [table_row(f"S4-{39 + 4 * j + i:03d}", "S3c", f"α decoding, μ (first {n} trials) - ẑ, d_z = {k}" + vs(cv.r2_mu[k, n], cv.r2_z[k, n]),
                      paired_ttest(cv.r2_mu[k, n], cv.r2_z[k, n]))
            for j, k in enumerate((1, 3)) for i, n in enumerate((10, 20, 50, 100))]
    out += [dict(id=id, figure="S3d", comparison=lab, n=str(n), statistic=f"R^2 = {f.mean():.2f} ± {f.std(ddof=1):.2f}", p="–", ci="–", bf10="–")
            for id, lab, n, f in (("S4-047", "variance in ẑ explained by μ (leave-one-out R^2), Dezfouli et al. (d_z = 8; mean ± s.d. over 30 seeds)", 101, fid["dezfouli"]),
                                  ("S4-048", "same, multi-task data (10 seeds)", 236, fid["multitask"]))]
    out += [_boot_row("S4-049", "ΔAUC diagnosis, ẑ - μ (d_z = 8; paired resamples, B = 1,000)", hum, "diagnosis_macroAUC", "z_step1 - mu_step2"),
            _boot_row("S4-050", "Δ R^2 working memory (composite), ẑ - μ (paired resamples, B = 500)", hum, "WM_composite_R2", "z_step1 - mu_step2"),
            _boot_row("S4-051", "ΔAUC diagnosis, μ - RNN h", hum, "diagnosis_macroAUC", "mu_step2 - h_rnn"),
            _boot_row("S4-052", "Δ R^2 working memory (composite), μ - RNN h", hum, "WM_composite_R2", "mu_step2 - h_rnn")]
    return out


def _catch_up(mu, z):
    """Trials at which the posterior's alpha R^2 reaches the embedding's, by log-linear interpolation between the read-out lengths.

    Args:
        mu (pd.Series): Mean R^2 of mu over datasets, indexed by the number of trials read (ascending).
        z (float): Mean R^2 of the embedding.
    """
    i = int(np.argmax(mu.values >= z)); n0, n1 = np.log(mu.index[i - 1]), np.log(mu.index[i])
    return float(np.exp(n0 + (z - mu.values[i - 1]) / (mu.values[i] - mu.values[i - 1]) * (n1 - n0)))


FRACTION = {4: "a quarter", 5: "a fifth", 6: "a sixth", 10: "a tenth"}


def text_rows():
    """Numbers of Supplementary Section 3 and the Fig. S3 caption."""
    P, dz, n1, cv, hum, fid = _data()
    d1 = lambda x: ", ".join(f"{v:.2f}" for v in x)
    diff = {k: (dz.r2_mu[k] - dz.r2_z[k]).mean() for k in (1, 2, 3, 5, 8)}
    falls = int((np.diff(dz.fid[[1, 2, 3, 5, 8]].values, axis=1) < 0).all(1).sum())
    curve = {k: cv.r2_mu[k].mean() for k in (1, 3)}; zr = {k: cv.r2_z[k].mean().mean() for k in (1, 3)}
    pt = lambda t, n: hum.loc[(t, n), "point"]; pgt = lambda t: f"{hum.loc[(t, 'z_step1 - mu_step2'), 'p_gt']:.2f}"[2:] + "%"
    fd, fm = fid["dezfouli"].mean(), fid["multitask"].mean()
    frac = lambda x: FRACTION.get(int(round(1 / x)), f"1/{1 / x:.1f}")
    s3a_p = max(paired_ttest(P.step2_mu, P[k])["p"] for k in ("step1_z", "RNN_h_1PC"))
    L, C = "SI Section 3", "Fig. S3 caption"
    t = [(L, "α R^2 on identical training agents, ẑ vs RNN h (1 PC)", f"{P.step1_z.mean():.2f} vs {P.RNN_h_1PC.mean():.2f}", "0.43 vs 0.41"),
         (L, "α R^2 on identical training agents, μ", f"{P.step2_mu.mean():.2f}", "0.53"),
         (L, "datasets (of 20) in which μ decodes α better than ẑ", str(int((P.step2_mu > P.step1_z).sum())), "20"),
         (L, "datasets (of 20) in which μ decodes α better than RNN h", str(int((P.step2_mu > P.RNN_h_1PC).sum())), "18"),
         (L, "μ minus ẑ, d_z = 1, 2, 3, 5 (N = 200 agents)", d1([diff[k] for k in (1, 2, 3, 5)]), "0.20, 0.07, 0.08, 0.08"),
         (L, "ẑ minus μ at d_z = 8", f"{-diff[8]:.2f}", "0.24"),
         (L, "variance in ẑ explained by μ, d_z = 1 and d_z = 8", f"{dz.fid[1].mean():.2f} to {dz.fid[8].mean():.2f}", "0.60 to 0.03"),
         (L, "datasets (of 10) in which this fidelity falls at every step of d_z", str(falls), "10"),
         (L, "N = 100 agents: μ minus ẑ, d_z = 1", f"{(n1.r2_mu['n100', 1] - n1.r2_z['n100', 1]).mean():+.2f}", "+0.18"),
         (L, "N = 100 agents: μ minus ẑ, d_z = 3", f"{(n1.r2_mu['n100', 3] - n1.r2_z['n100', 3]).mean():+.2f}", "-0.02"),
         (L, "α R^2 of μ read from the first 10, 20, 50, 100 trials (d_z = 1)", d1(curve[1].loc[[10, 20, 50, 100]]), "0.11, 0.21, 0.38, 0.55"),
         (L, "trials the posterior needs to catch up with the embedding, d_z = 1 (log-linear interpolation, nearest 5)", f"{5 * round(_catch_up(curve[1], zr[1]) / 5)}", "75"),
         (L, "same, d_z = 3", f"{5 * round(_catch_up(curve[3], zr[3]) / 5)}", "130"),
         (L, "fraction of the embedding's α R^2 retained with ten trials, d_z = 1", frac(curve[1][10] / zr[1]), "a quarter"),
         (L, "same, d_z = 3", frac(curve[3][10] / zr[3]), "a fifth"),
         (L, "variance in ẑ explained by μ: Dezfouli et al., multi-task, simulated (d_z = 1)", f"{fd:.2f}, {fm:.2f}, {dz.fid[1].mean():.2f}",
          "0.10, 0.16, 0.60"),
         (L, "same, as fractions (Dezfouli et al. to multi-task)", f"{frac(round(fd, 2))} to {frac(round(fm, 2))}", "a tenth to a sixth"),
         (L, "diagnosis AUC, ẑ vs μ", f"{pt('diagnosis_macroAUC', 'z_step1'):.3f} vs {pt('diagnosis_macroAUC', 'mu_step2'):.3f}", "0.650 vs 0.598"),
         (L, "paired resamples with the embedding ahead (diagnosis)", pgt("diagnosis_macroAUC"), "97%"),
         (L, "working-memory R^2, ẑ vs μ", f"{pt('WM_composite_R2', 'z_step1'):.3f} vs {pt('WM_composite_R2', 'mu_step2'):.3f}", "0.119 vs 0.055"),
         (L, "paired resamples with the embedding ahead (working memory)", pgt("WM_composite_R2"), "99%"),
         (L, "openness R^2, ẑ vs μ (questionnaire scoring before the correction; not in the figure)",
          f"{pt('BIG5_open_R2', 'z_step1'):.3f} vs {pt('BIG5_open_R2', 'mu_step2'):.3f}", "0.033 vs -0.007"),
         (L, "paired resamples with the embedding ahead (openness)", pgt("BIG5_open_R2"), "98%"),
         (C, "panel a: datasets", str(len(P)), "20"),
         (C, "panel a: p of both brackets (largest)", fmt_p(s3a_p), "<0.001"),
         (C, "panel b: datasets; seeds per dataset", f"{dz.shape[0]}; {pd.read_csv(A / 'dz.csv').groupby(['d_z', 'dataset']).seed.nunique().max()}", "10; 5")]
    return [dict(id=f"T-figS3-{i + 1:02d}", location=loc, quantity=q, value=v, expected=e) for i, (loc, q, v, e) in enumerate(t)]
