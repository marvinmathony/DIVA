"""Statistics of Fig. S4: one-way ANOVA of each dimension of the canonical DIVA step-1 embedding (Dezfouli et al., d_z = 8, seed 412) on diagnosis."""
import numpy as np
import pandas as pd

from diva.paths import RESULTS
from diva.stats import anova
from tables.stats.fig3 import DIAG_ORDER

__all__ = ["rows", "text_rows"]

def _anovas():
    lat = pd.read_csv(RESULTS / "dezfouli/latents/diva_step1_z_dz8.csv")
    Z = lat.filter(regex=r"^z\d+$").values.astype(np.float32).astype(float)   # (participant, dimension)
    g = np.array([DIAG_ORDER.index(d) for d in lat.diag])
    return {k + 1: anova(Z[:, k], g) for k in range(Z.shape[1])}, Z, g

def rows():
    A, _, g = _anovas(); rest = [A[k] for k in A if k not in (3, 8)]
    st = lambda r: f"η^2 = {r['eta2']:.3f}, F({r['df1']}, {r['df2']}) = {r['F']:.2f}"
    return [dict(id="S4-053", figure="S4", comparison="η^2 diagnosis \\to DIVA embedding dimension 3 (canonical model, d_z = 8; one-way ANOVA)", n=str(len(g)),
                 statistic=st(A[3]), p=f"{A[3]['p']:.4f}", ci="–", bf10=f"{A[3]['bf10']:.1f}"),
            dict(id="S4-054", figure="S4", comparison="same, dimension 8", n=str(len(g)), statistic=st(A[8]), p=f"{A[8]['p']:.3f}", ci="–", bf10=f"{A[8]['bf10']:.1f}"),
            dict(id="S4-055", figure="S4", comparison="same, dimensions 1, 2 and 4–7", n=str(len(g)),
                 statistic=f"η^2 = {min(r['eta2'] for r in rest):.3f}–{max(r['eta2'] for r in rest):.3f}, "
                           f"F({rest[0]['df1']}, {rest[0]['df2']}) ≤ {max(r['F'] for r in rest):.2f}",
                 p=f"≥ {min(r['p'] for r in rest):.3f}", ci="–", bf10=f"≤ {max(r['bf10'] for r in rest):.2f}")]

def text_rows():
    A, Z, g = _anovas(); m = lambda k, j: Z[g == j, k - 1].mean()
    order = lambda k: "bipolar above healthy" if m(k, 2) > m(k, 0) else "bipolar below healthy"
    C = "Fig. S4 caption"
    T = [(C, "d_z of the canonical model", str(Z.shape[1]), "8"),
         (C, "dimension 3: group order and BF10", f"{order(3)}; {A[3]['bf10']:.1f}", "bipolar above healthy; 17.7"),
         (C, "dimension 8: group order (opposite to dimension 3) and BF10", f"{order(8)}; {A[8]['bf10']:.1f}", "bipolar below healthy; 1.0"),
         (C, "remaining dimensions: largest BF10", f"≤ {max(A[k]['bf10'] for k in A if k not in (3, 8)):.2f}", "≤ 0.32")]
    return [dict(id=f"T-figS4-{i + 1:02d}", location=l, quantity=q, value=v, expected=e) for i, (l, q, v, e) in enumerate(T)]
