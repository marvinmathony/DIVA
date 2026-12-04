"""Statistics of Fig. S2 (multi-task data, per-task versus joint training): Table S4 rows S4-019..S4-021 and the numbers of the SI section
"Per-task versus joint training on the multi-task data". The per-task arm is the untempered (tau = 1) evaluation of the per-task models.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from diva.stats import paired_ttest
from tables.stats.fig4 import load, ttest_row, fmt_p

__all__ = ["rows", "text_rows"]

MODELS = [("S4-019", "nll_cprnn", "CPRNN"), ("S4-020", "nll_diva", "DIVA"), ("S4-021", "nll_rnn", "RNN")]

def _data(): return load("pertask_vs_joint/per_participant_nll_pertask_untempered.csv"), load("pertask_vs_joint/per_participant_nll_joint.csv")

def rows():
    """Table S4 rows of Fig. S2 (joint - per task, paired over participants)."""
    pt, jt = _data()
    return [ttest_row(id, "S2", f"{lab}, joint - per-task ({jt[k].mean():.3f} vs {pt[k].mean():.3f})", paired_ttest(jt[k], pt[k])) for id, k, lab in MODELS]

def text_rows():
    """Numbers of the SI section on per-task versus joint training and of the Fig. S2 caption."""
    pt, jt = _data(); S, C = "SI: per-task versus joint training", "Fig. S2 caption"
    t = [(S, f"{lab}: per-task to joint NLL", f"{pt[k].mean():.3f} to {jt[k].mean():.3f}", e) for (_, k, lab), e in zip(MODELS, ("0.578 to 0.553", "0.548 to 0.565", "0.521 to 0.550"))]
    t.append((C, "paired t-test p, joint vs per task (largest of the three)", fmt_p(max(paired_ttest(jt[k], pt[k])["p"] for _, k, _ in MODELS)), "<0.001"))
    return [dict(id=f"T-figS2-{i:02d}", location=loc, quantity=q, value=v, expected=e) for i, (loc, q, v, e) in enumerate(t, 1)]
