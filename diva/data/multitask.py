"""Multi-task data (Witte, Thalmann & Schulz; osf.io/ra7su): two-armed bandit (task 0), restless four-armed bandit (task 1) and horizon
task (task 2), sessions 1 and 2 pooled as separate blocks, plus the questionnaire and working-memory trait targets.

Array layout (one row per participant, sorted participant id; cohort = everyone with data on all three tasks in at least one session, 238):
  xin (P, blocks, 200, 5) float32: one-hot previous choice (4 arms) and previous reward / 100; first trial of a block = 0; padding = -100
  c (P, blocks, 200) float32: choice, -100 = not scored (padding, forced horizon trials); choice_one_hot (P, blocks, 200, 4) = one_hot(c)
  blocks: 0-59 two-armed (S1 30, S2 30), 60-61 restless (S1, S2), 62-221 horizon games (S1 80, S2 80); task_ids_per_block (blocks,) int32
The original loaders wrote all-zero input rows (instead of -100) for trials whose previous trial is missing (blocks of a session a participant
did not do, rows after the end of a horizon game); `zero_rows=True` reproduces them. The models trained before the padding fix used those
arrays (see data/README.md).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from diva.paths import RAW

__all__ = ["A", "SUBSETS", "load_raw", "cohort", "build_two_task", "build_horizon", "one_hot", "subset", "outer_folds", "load_traits", "TRAITS"]

A, IN_DIM, T_MAX, REWARD_MAX, HZ_FORCED = 4, 5, 200, 100.0, 4
SUBSETS = {"t0": [0], "t1": [1], "t2": [2], "t01": [0, 1], "t02": [0, 2], "t12": [1, 2], "t012": [0, 1, 2]}


def load_raw(raw=RAW):
    """Raw trial tables {(task, session): DataFrame} for task in ('2armedBandit', 'Restless', 'Horizon') and session in (1, 2)."""
    return {(t, s): pd.read_csv(f"{raw}/final{t}Session{s}.csv") for t in ("2armedBandit", "Restless", "Horizon") for s in (1, 2)}


def _fill(xin, c, df, subids, b0, zero_rows, n_forced=0):
    """Write every block of `df` (one pivot ID x trial per block; the restless task has no block column) into slots b0, b0 + 1, ..."""
    blocks = sorted(df["block"].unique()) if "block" in df else [None]
    for j, bn in enumerate(blocks):
        g = df if bn is None else df[df["block"] == bn]
        cp = g.pivot(index="ID", columns="trial", values="chosen").reindex(subids).to_numpy().astype(np.float32)
        rp = g.pivot(index="ID", columns="trial", values="reward").reindex(subids).to_numpy().astype(np.float32) / REWARD_MAX
        L, bi, present, prev = cp.shape[1], b0 + j, ~np.isnan(cp).all(1), cp[:, :-1]
        xin[present, bi, 0] = 0.0
        for arm in range(A): xin[:, bi, 1:L, arm] = (np.where(np.isnan(prev), -100, prev).astype(int) == arm) & present[:, None]
        xin[:, bi, 1:L, 4] = np.where(np.isnan(rp[:, :-1]) | ~present[:, None], 0.0, rp[:, :-1])
        if not zero_rows: xin[:, bi, 1:L][np.isnan(prev)] = -100.0
        valid = ~np.isnan(cp); valid[:, :n_forced] = False
        c[:, bi, :L] = np.where(valid, cp, -100.0)
    return len(blocks)


def cohort(raw):
    """Participants with data on all three tasks in at least one session: DataFrame (subid, has_s1, has_s2), sorted by subid; has_s<k> =
    two-armed and restless data in session k."""
    ids = lambda t, s: set(raw[(t, s)]["ID"].unique())
    both = lambda t: ids(t, 1) | ids(t, 2)
    subids = sorted(both("2armedBandit") & both("Restless") & both("Horizon"))
    has = lambda s: np.array([i in ids("2armedBandit", s) and i in ids("Restless", s) for i in subids]).astype(int)
    return pd.DataFrame(dict(subid=subids, has_s1=has(1), has_s2=has(2)))


def build_two_task(raw, zero_rows=False):
    """Two-armed and restless blocks of the cohort.

    Args:
        raw (dict): Output of load_raw.
        zero_rows (bool): Reproduce the all-zero input rows of the original loader.

    Returns:
        dict: xin (P, 62, 200, 5), c (P, 62, 200), task_ids (62,) int32 (0 two-armed, 1 restless), session_ids (62,) int32 (0 S1, 1 S2),
            df_all (subid, has_s1, has_s2).
    """
    df_all = cohort(raw); subids = df_all["subid"].tolist()
    xin = np.full((len(subids), 62, T_MAX, IN_DIM), -100.0, np.float32); c = np.full((len(subids), 62, T_MAX), -100.0, np.float32)
    for s, b0 in ((1, 0), (2, 30)): _fill(xin, c, raw[("2armedBandit", s)], subids, b0, zero_rows)
    for s, b0 in ((1, 60), (2, 61)): _fill(xin, c, raw[("Restless", s)], subids, b0, zero_rows)
    return dict(xin=xin, c=c, task_ids=np.array([0] * 60 + [1] * 2, np.int32), session_ids=np.array([0] * 30 + [1] * 30 + [0, 1], np.int32),
                df_all=df_all)


def build_horizon(raw, subids, zero_rows=False):
    """Horizon games (S1 then S2) of the participants `subids`; the four forced trials of a game are not scored.
    Returns xin (P, 160, 200, 5), c (P, 160, 200)."""
    n = raw[("Horizon", 1)]["block"].nunique() + raw[("Horizon", 2)]["block"].nunique()
    xin = np.full((len(subids), n, T_MAX, IN_DIM), -100.0, np.float32); c = np.full((len(subids), n, T_MAX), -100.0, np.float32)
    n1 = _fill(xin, c, raw[("Horizon", 1)], subids, 0, zero_rows, HZ_FORCED); _fill(xin, c, raw[("Horizon", 2)], subids, n1, zero_rows, HZ_FORCED)
    return xin, c


def one_hot(c):
    """(..., 4) float32 one-hot of the choices c (...); -100 -> all zeros."""
    return (c[..., None] == np.arange(A)).astype(np.float32)


def subset(two, xin_h, c_h, tasks):
    """Concatenate the blocks of `tasks` (subset of 0, 1, 2) along the block axis; task ids renumbered 0..k-1 in that order.
    Returns xin (P, blocks, 200, 5), c (P, blocks, 200), task_ids (blocks,) int32."""
    T0, T1 = np.where(two["task_ids"] == 0)[0], np.where(two["task_ids"] == 1)[0]
    X = {0: two["xin"][:, T0], 1: two["xin"][:, T1], 2: xin_h}; C = {0: two["c"][:, T0], 1: two["c"][:, T1], 2: c_h}
    return (np.concatenate([X[t] for t in tasks], 1), np.concatenate([C[t] for t in tasks], 1),
            np.concatenate([np.full(X[t].shape[1], k, np.int32) for k, t in enumerate(tasks)]))


def outer_folds(subids, n_splits=3, seed=42):
    """Outer cross-validation split of the cohort (subids in df_all order): [(train subids, test subids), ...]."""
    subids = np.asarray(subids); return [(subids[tr], subids[te]) for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(subids)]


# Item keying of Witte et al. (2025, Sci Rep; osf.io/ra7su questionnaire preparation): standard PANAS split (PA items 1,3,5,9,10,12,14,16,17,19),
# attention checks STICSA_9 ("I know how to read and write") and PHQ_9_6 dropped, negatively worded items scored as scale maximum - response.
SCALES = {"PANAS_PA":  [f"PANAS_{i}" for i in [0, 2, 4, 8, 9, 11, 13, 15, 16, 18]],
          "PANAS_NA":  [f"PANAS_{i}" for i in [1, 3, 5, 6, 7, 10, 12, 14, 17, 19]],
          "STICSA":    [f"STICSA_{i}" for i in range(22) if i != 9],
          "PHQ":       [f"PHQ_9_{i}" for i in range(10) if i != 6],
          "CEI":       [f"CEI_{i}" for i in range(4)],
          "BIG5_open": [f"BIG_5_{i}" for i in range(6)]}
REVERSED = {"BIG_5_1": 4, "BIG_5_3": 4, "BIG_5_5": 4, "CEI_2": 6}
CFA = ["AxDep", "posMood", "negMood", "Exp"]
WM_SPANS = {"WM_OS": ["OS_recall_0", "OS_recall_1"], "WM_SS": ["SS_recall_0", "SS_recall_1"], "WM_WMU": ["WMU_recall_0", "WMU_recall_1"]}
TRAITS = list(SCALES) + CFA + ["WM_composite"] + list(WM_SPANS)


def load_traits(subids, raw=RAW):
    """The 14 trait targets (columns TRAITS, index subids; NaN = not measured).

    Questionnaire scales: item mean per session, averaged over the sessions a participant completed. CFA factors (anxiety/depression,
    positive mood, negative mood, exploration; session-1 factor scores of the source study) come from CFA_compound_questionnaire_factors_s1.csv,
    provided by the original authors (computable from their OSF data and scripts, see data/README.md): without it these columns are left out. Working memory: mean of the two repetitions per span task; composite = mean
    of the three spans.
    """
    q = [pd.read_csv(f"{raw}/finalQuestionnaireDataSession{s}.csv").set_index("ID") for s in (1, 2)]
    q = [x.assign(**{i: m - x[i] for i, m in REVERSED.items()}).reindex(subids) for x in q]
    out = pd.DataFrame({k: pd.concat([x[items].mean(axis=1) for x in q], axis=1).mean(axis=1) for k, items in SCALES.items()}, index=subids)
    cfa = Path(raw) / "CFA_compound_questionnaire_factors_s1.csv"
    if cfa.exists(): out = out.join(pd.read_csv(cfa).set_index("ID")[CFA].reindex(subids))
    wm = pd.read_csv(f"{raw}/wm-performance.csv").set_index("participant_id").reindex(subids)
    spans = pd.DataFrame({k: wm[cols].mean(axis=1) for k, cols in WM_SPANS.items()})
    out["WM_composite"] = spans.mean(axis=1)
    return out.join(spans)
