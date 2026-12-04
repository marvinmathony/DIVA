"""Statistical tests used throughout the paper. Bayes factors are Jeffreys-Zellner-Siow (JZS) BF10 as implemented in pingouin."""
import numpy as np
import pingouin as pg
from scipy import stats

__all__ = ["paired_ttest", "one_sample_ttest", "welch_ttest", "pearson", "anova", "fmt_bf"]


def paired_ttest(a, b, confidence=0.95):
    """Paired t-test of a - b with a two-sided JZS Bayes factor.

    Args:
        a (np.ndarray): First measure per unit (n,).
        b (np.ndarray): Second measure per unit, paired with `a` (n,).
        confidence (float): Level of the confidence interval of the mean difference.

    Returns:
        dict: mean_diff, t, df, p, ci_low, ci_high, bf10, n.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    t, p = stats.ttest_rel(a, b)
    se = d.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.5 + confidence / 2, n - 1) * se
    return dict(mean_diff=d.mean(), t=t, df=n - 1, p=p, ci_low=d.mean() - half, ci_high=d.mean() + half,
                bf10=float(pg.bayesfactor_ttest(t, n, paired=True)), n=n)


def one_sample_ttest(x, mu=0.0, confidence=0.95):
    """One-sample t-test of mean(x) against `mu` with a two-sided JZS Bayes factor.

    Args:
        x (np.ndarray): Measures (n,).
        mu (float): Reference value.
        confidence (float): Level of the confidence interval of mean(x) - mu.

    Returns:
        dict: mean_diff, t, df, p, ci_low, ci_high, bf10, n.
    """
    x = np.asarray(x, float)
    n = len(x)
    t, p = stats.ttest_1samp(x, mu)
    half = stats.t.ppf(0.5 + confidence / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    m = x.mean() - mu
    return dict(mean_diff=m, t=t, df=n - 1, p=p, ci_low=m - half, ci_high=m + half, bf10=float(pg.bayesfactor_ttest(t, n)), n=n)


def welch_ttest(a, b):
    """Two-sample Welch t-test of a - b with JZS Bayes factor (pingouin).

    Args:
        a (np.ndarray): Group 1 (n1,).
        b (np.ndarray): Group 2 (n2,).

    Returns:
        dict: t, df, p, ci_low, ci_high, bf10, n1, n2.
    """
    r = pg.ttest(np.asarray(a, float), np.asarray(b, float), correction=True).iloc[0]
    return dict(t=r["T"], df=r["dof"], p=r["p-val"], ci_low=r["CI95%"][0], ci_high=r["CI95%"][1], bf10=float(r["BF10"]), n1=len(a), n2=len(b))


def pearson(x, y, alternative="two-sided"):
    """Pearson correlation with JZS Bayes factor.

    Args:
        x (np.ndarray): First variable (n,).
        y (np.ndarray): Second variable (n,).
        alternative (str): "two-sided", "greater" or "less" (applies to p and BF10).

    Returns:
        dict: r, p, bf10, n.
    """
    r, p = stats.pearsonr(x, y, alternative=alternative)
    n = len(x)
    return dict(r=r, p=p, bf10=float(pg.bayesfactor_pearson(r, n, alternative=alternative)), n=n)


def anova(x, g):
    """One-way ANOVA of x on the groups g, with effect size and the BIC-approximated Bayes factor (Wagenmakers 2007, Psychon. Bull. Rev. 14:779).

    Args:
        x (np.ndarray): Outcome per participant (n,).
        g (np.ndarray): Group index per participant (n,).

    Returns:
        dict: eta2 (SS_between / SS_total), F, df1, df2, p, bf10 (separate group means against one shared mean).
    """
    x, g = np.asarray(x, float), np.asarray(g, int); ks = np.unique(g); n, K = len(x), len(ks)
    F, p = stats.f_oneway(*[x[g == k] for k in ks])
    sse_null = ((x - x.mean()) ** 2).sum()
    sse_alt  = sum(((x[g == k] - x[g == k].mean()) ** 2).sum() for k in ks)
    bf = float(np.exp((n * np.log(sse_null / n) + 2 * np.log(n) - n * np.log(sse_alt / n) - (K + 1) * np.log(n)) / 2))
    return dict(eta2=(sse_null - sse_alt) / sse_null, F=F, df1=K - 1, df2=n - K, p=p, bf10=bf)


def fmt_bf(bf):
    """Bayes factor as printed in the paper: two significant digits, scientific notation from 1,000 on.

    Args:
        bf (float): Bayes factor.

    Returns:
        str: Formatted value, e.g. '0.35', '14.9', '6.1e7'.
    """
    if bf >= 1000:
        m, e = f"{bf:.1e}".split("e")
        return f"{m}e{int(e)}"
    return f"{bf:.2f}" if bf < 10 else f"{bf:.1f}" if bf < 100 else f"{bf:.0f}"
