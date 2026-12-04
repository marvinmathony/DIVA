"""Statistics of Supplementary Fig. S1 (held-out trials of the training participants): Table S4 rows S4-001..S4-018 and the numbers of
Supplementary Section 1 and the Fig. S1 caption. Units are participants (simulated agents) with NLL per trial averaged over seeds.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd

from diva.paths import RESULTS
from diva.stats import paired_ttest
from tables.stats.fig2 import fmt_p, table_row

__all__ = ["rows", "text_rows"]


def _data():
    rd = lambda p: pd.read_csv(RESULTS / p)
    panels = dict(synthetic=rd("synthetic/within_participant/per_participant_nll.csv"), last20=rd("dezfouli/within_participant/last20_per_participant_nll.csv"),
                  blocks=rd("dezfouli/within_participant/heldout_blocks_per_participant_nll.csv"), multitask=rd("multitask/within_participant/per_participant_nll.csv"))
    task = rd("multitask/within_participant/per_task_per_participant_nll.csv").set_index("task")
    pos = rd("dezfouli/within_participant/heldout_blocks_by_position.csv"); pos = pos[pos.n_trials > 0]   # participants with trials at that position
    hor = rd("multitask/within_participant/horizon_by_position.csv").set_index("position")
    first = rd("multitask/within_participant/horizon_first_free_choice_per_participant_nll.csv")
    return panels, task, pos, hor, first


def rows():
    """Table S4 rows of Fig. S1."""
    P, task, pos, hor, first = _data()
    p1 = lambda lbl: pos[pos.position == lbl]
    a, b = p1("1–10").set_index("subid"), p1(">50").set_index("subid"); both = a.index.intersection(b.index)
    spec = [("S4-001", "Synthetic, CPRNN - step-1 model", P["synthetic"].CPRNN, P["synthetic"].step1_model, 3),
            ("S4-002", "Dezfouli (last 20% of each block), CPRNN - step-1 model", P["last20"].CPRNN, P["last20"].step1_model, 3),
            ("S4-003", "Dezfouli (held-out blocks), CPRNN - step-1 model", P["blocks"].CPRNN, P["blocks"].step1_model, 3),
            ("S4-004", "Multi-task, CPRNN - step-1 model", P["multitask"].CPRNN, P["multitask"].step1_model, 3),
            ("S4-005", "Synthetic, RNN - step-1 model", P["synthetic"].RNN, P["synthetic"].step1_model, 3),
            ("S4-006", "Dezfouli (held-out blocks), RNN - step-1 model", P["blocks"].RNN, P["blocks"].step1_model, 3),
            ("S4-007", "Dezfouli (last 20% of each block), RNN - step-1 model", P["last20"].RNN, P["last20"].step1_model, 3),
            ("S4-008", "Multi-task, step-1 model - RNN", P["multitask"].step1_model, P["multitask"].RNN, 3)]
    spec += [(id, f"{lab}, RNN - step-1 model", task.loc[t].RNN.values, task.loc[t].step1_model.values, 3)
             for id, lab, t in (("S4-009", "Restless task", "restless"), ("S4-010", "2-armed task", "two_armed"), ("S4-011", "Horizon task (all free choices)", "horizon"))]
    spec += [(id, f"Dezfouli held-out blocks, trials {lbl}, RNN - step-1 model", p1(lbl).RNN.values, p1(lbl).step1_model.values, 3)
             for id, lbl in (("S4-012", "1–10"), ("S4-013", "11–50"), ("S4-014", ">50"))]
    spec += [("S4-015", "same, gap after trial 50 - gap on trials 1–10", b.loc[both].gap_rnn_minus_step1.values, a.loc[both].gap_rnn_minus_step1.values, 3),
             ("S4-016", "Horizon task, first free choice of six-choice games, RNN - step-1 model", hor.loc["first_h6"].RNN.values, hor.loc["first_h6"].step1_model.values, 3),
             ("S4-017", "same games, free choices 2–6", hor.loc["later"].RNN.values, hor.loc["later"].step1_model.values, 3),
             ("S4-018", "Multi-task, horizon scored on the first free choice only, step-1 model - RNN", first.step1_model, first.RNN, 3)]
    return [table_row(id, "S1", f"{lab} ({np.mean(x):.3f} vs {np.mean(y):.3f})", paired_ttest(x, y), dec) for id, lab, x, y, dec in spec]


def text_rows():
    """Numbers of Supplementary Section 1 and the Fig. S1 caption."""
    P, task, pos, hor, first = _data()
    m = lambda d, k: f"{d[k].mean():.3f}"
    vs = lambda d, k1, k2: f"{d[k1].mean():.3f} vs {d[k2].mean():.3f}"
    gaps = [(d.CPRNN - d.step1_model).mean() for d in P.values()]
    g = pos.groupby("position").gap_rnn_minus_step1.mean()
    a, b = pos[pos.position == "1–10"].set_index("subid"), pos[pos.position == ">50"].set_index("subid"); both = a.index.intersection(b.index)
    shift = (b.loc[both].gap_rnn_minus_step1 - a.loc[both].gap_rnn_minus_step1).mean()
    gh = (hor.RNN - hor.step1_model).groupby(level=0).mean()
    other_p = [paired_ttest(d[k], d.step1_model)["p"] for n, d in P.items() for k in ("CPRNN", "RNN") if not (k == "RNN" and n in ("last20", "blocks"))]
    L, C = "SI Section 1", "Fig. S1 caption"
    t = [(L, "CPRNN minus step-1 model, range over the four panels (nats per trial)", f"{min(gaps):.3f}–{max(gaps):.3f}", "0.018–0.059"),
         (L, "synthetic: RNN vs step-1 model", vs(P["synthetic"], "RNN", "step1_model"), "0.482 vs 0.488"),
         (L, "Dezfouli held-out blocks: RNN vs step-1 model", vs(P["blocks"], "RNN", "step1_model"), "0.303 vs 0.300"),
         (L, "Dezfouli last 20% of each block: RNN vs step-1 model", vs(P["last20"], "RNN", "step1_model"), "0.259 vs 0.259"),
         (L, "multi-task: step-1 model vs RNN", vs(P["multitask"], "step1_model", "RNN"), "0.447 vs 0.468"),
         (L, "restless task: RNN vs step-1 model", vs(task.loc["restless"], "RNN", "step1_model"), "0.684 vs 0.703"),
         (L, "2-armed task: RNN vs step-1 model", vs(task.loc["two_armed"], "RNN", "step1_model"), "0.453 vs 0.416"),
         (L, "horizon task: RNN vs step-1 model", vs(task.loc["horizon"], "RNN", "step1_model"), "0.329 vs 0.295"),
         (L, "Dezfouli held-out blocks, trials 1–10: RNN minus step-1 model (nats)", f"{g['1–10']:.3f}", "0.042"),
         (L, "Dezfouli held-out blocks, trials 11–50: RNN vs step-1 model", vs(pos[pos.position == "11–50"], "RNN", "step1_model"), "0.306 vs 0.306"),
         (L, "Dezfouli held-out blocks, trials >50: RNN minus step-1 model (nats)", f"{g['>50']:.3f}", "-0.004"),
         (L, "Dezfouli held-out blocks: change of the gap from trials 1–10 to >50 (nats)", f"{shift:.3f}", "-0.047"),
         (L, "horizon task, first free choice of six-choice games: RNN minus step-1 model (nats)", f"{gh['first_h6']:.3f}", "0.047"),
         (L, "horizon task, later free choices of the same games: RNN minus step-1 model (nats)", f"{gh['later']:.3f}", "0.031"),
         (L, "multi-task panel with horizon scored on the first free choice: step-1 model vs RNN", vs(first, "step1_model", "RNN"), "0.510 vs 0.528"),
         (C, "participants per panel", ", ".join(str(len(d)) for d in P.values()), "1000, 101, 101, 238"),
         (C, "seeds averaged per participant (synthetic; Dezfouli; multi-task)", f"{P['synthetic'].n_seeds.max()}; {P['last20'].n_seeds.max()}; {task.n_seeds.max()}", "2; 3; 3"),
         (C, "p, RNN vs step-1 model, Dezfouli last 20% of each block", fmt_p(paired_ttest(P["last20"].RNN, P["last20"].step1_model)["p"]), "0.982"),
         (C, "p, RNN vs step-1 model, Dezfouli held-out blocks", fmt_p(paired_ttest(P["blocks"].RNN, P["blocks"].step1_model)["p"]), "0.388"),
         (C, "p of all other contrasts (largest)", fmt_p(max(other_p)), "<0.001")]
    return [dict(id=f"T-figS1-{i + 1:02d}", location=loc, quantity=q, value=v, expected=e) for i, (loc, q, v, e) in enumerate(t)]
