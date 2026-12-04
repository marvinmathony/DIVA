"""Build the multi-task arrays from data/raw/ into data/processed/multitask/ (array layout: diva/data/multitask.py):
  s2/                    two-armed + restless blocks of the cohort ({xin,c,choice_one_hot}_all.npy (238, 62, ...), df_all.csv, task / session ids)
  s2/fold{F}/            outer 3-fold split (KFold, shuffled, seed 42 over the df_all order; 158/80, 159/79, 159/79)
  s2_full/               train = test = all 238 participants (two-task model of Fig. 4f)
  sub_{tasks}/fold{F}/   task subsets t0, t1, t2, t01, t02, t12, t012 with the horizon task appended, per outer fold (Fig. 4a, S2, S10c)
  sub_{tasks}_full/      the same, train = test = all participants (Figs. 4b-f, S6-S9)
  wps/t{0,1,2}/          within-participant splits of sub_t{k}_full (default_rng(7) shared by t0 then t2; Fig. S1)
  sub_{t0,t1,t2,t012}_fixpad/fold{F}/, sub_t012_full_fixpad/   the same arrays with -100 padding (see below)
The directories without suffix keep the all-zero input rows the original loaders wrote for trials whose previous trial is missing (blocks of
a session a participant did not do; rows after the end of a horizon-5 game); most published models were trained on them. The *_fixpad
directories have these rows as -100 padding, the inputs of the pack_padding models (data/README.md). About 12 GB; --only restricts the
output to some groups.

Usage: python experiments/multitask/prepare_data.py [--only s2 s2_full sub sub_full wps fixpad]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

from diva.data import save, wps
from diva.data.multitask import SUBSETS, build_horizon, build_two_task, load_raw, one_hot, outer_folds, subset
from diva.paths import DATA

__all__ = ["OUT", "GROUPS", "outputs"]
OUT, GROUPS = DATA / "processed" / "multitask", ("s2", "s2_full", "sub", "sub_full", "wps", "fixpad")


def _split_dir(xin, c, ids, rows, task_ids):
    """Train / test files of one directory: rows = {"train": row indices, "test": row indices}, ids = subids per split."""
    out = {"task_ids_per_block": task_ids, "xin_val": xin[:0], "c_val": c[:0], "choice_one_hot_val": one_hot(c[:0])}
    for s, r in rows.items(): out.update({f"xin_{s}": xin[r], f"c_{s}": c[r], f"choice_one_hot_{s}": one_hot(c[r]), f"df_{s}": pd.DataFrame({"subid": ids[s]})})
    return out


def outputs(raw, only=GROUPS):
    """Yield (directory relative to OUT, {file name: array | DataFrame}) for the groups in `only`."""
    for zero_rows in (True, False):
        if not zero_rows and "fixpad" not in only: return
        sfx = "" if zero_rows else "_fixpad"
        two = build_two_task(raw, zero_rows); df = two["df_all"]; sub = df["subid"].values; N = len(sub); everyone = np.arange(N)
        folds = [(np.searchsorted(sub, tr), np.searchsorted(sub, te), tr, te) for tr, te in outer_folds(sub)]
        fold_dir = lambda x, c, t, f: _split_dir(x, c, {"train": f[2], "test": f[3]}, {"train": f[0], "test": f[1]}, t)
        full = lambda x, c, t: {**_split_dir(x, c, {"train": sub, "test": sub}, {"train": everyone, "test": everyone}, t), "subids_full": sub.astype(int)}
        if zero_rows and "s2" in only:
            yield "s2", {"xin_all": two["xin"], "c_all": two["c"], "choice_one_hot_all": one_hot(two["c"]), "df_all": df,
                         "task_ids_per_block": two["task_ids"], "session_id_per_block": two["session_ids"]}
            for F, f in enumerate(folds): yield f"s2/fold{F}", fold_dir(two["xin"], two["c"], two["task_ids"], f)
        if zero_rows and "s2_full" in only: yield "s2_full", full(two["xin"], two["c"], two["task_ids"])
        if zero_rows and not {"sub", "sub_full", "wps"} & set(only): continue
        xin_h, c_h = build_horizon(raw, sub, zero_rows); rng = np.random.default_rng(7)
        for name, tasks in SUBSETS.items():
            if not zero_rows and name not in ("t0", "t1", "t2", "t012"): continue
            x, c, t = subset(two, xin_h, c_h, tasks)
            if "sub" in only or not zero_rows:
                for F, f in enumerate(folds): yield f"sub_{name}{sfx}/fold{F}", fold_dir(x, c, t, f)
            if ("sub_full" in only and zero_rows) or (not zero_rows and name == "t012"): yield f"sub_{name}_full{sfx}", full(x, c, t)
            if zero_rows and "wps" in only and name in ("t0", "t1", "t2"):
                c_tr, c_te, mask = wps.split(c, "temporal" if name == "t1" else "block", rng)
                yield f"wps/{name}", {**full(x, c, t), "c_train": c_tr, "c_test": c_te, "test_mask": mask}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="+", default=GROUPS); a = ap.parse_args()
    for rel, files in outputs(load_raw(), a.only): save(OUT / rel, files)
