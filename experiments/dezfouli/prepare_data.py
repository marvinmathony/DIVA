"""Build the Dezfouli arrays from data/raw/for_plos.csv into data/processed/:
  dezfouli/fold{F}/     outer 3-fold split (KFold, shuffled, seed 42; 67/34, 67/34, 68/33 participants) {xin,c,choice_one_hot}_{train,test}.npy, df_*.csv
  dezfouli_all101_fix/  full cohort, train = test = all 101 participants in subid order, empty val (canonical models)
  wps/dezfouli/         within-participant split, last 20 % of every block held out (Fig. S1)
  wps/dezfouli_block/   within-participant split, 2 of 12 blocks held out per participant (default_rng(11); Fig. S1)
About 10 s, 40 MB.

Usage: python experiments/dezfouli/prepare_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from diva.data import save, wps
from diva.data.dezfouli import build, load_raw, outer_folds
from diva.paths import DATA

__all__ = ["OUT", "outputs"]
OUT = DATA / "processed"


def outputs(raw):
    """Yield (directory relative to OUT, {file name: array | DataFrame})."""
    d = build(raw); df = d["df_all"]; arrays = {k: d[k] for k in ("xin", "c", "choice_one_hot")}
    for F, (tr, te) in enumerate(outer_folds(df["subid"].values)):     # subid = row index
        yield f"dezfouli/fold{F}", {**{f"{k}_{s}": a[i] for k, a in arrays.items() for s, i in (("train", tr), ("test", te))},
                           "df_train": df[df["subid"].isin(tr)].reset_index(drop=True), "df_test": df[df["subid"].isin(te)].reset_index(drop=True)}
    full = {**{f"{k}_{s}": a for k, a in arrays.items() for s in ("train", "test")}, **{f"{k}_val": a[:0] for k, a in arrays.items()},
            "df_train": df, "df_test": df}
    yield "dezfouli_all101_fix", full
    for name, split in (("wps/dezfouli", wps.split(d["c"], "temporal")), ("wps/dezfouli_block", wps.split(d["c"], "block", np.random.default_rng(11), n_blocks=2))):
        yield name, {**full, "c_train": split[0], "c_test": split[1], "test_mask": split[2]}


if __name__ == "__main__":
    for rel, files in outputs(load_raw()): save(OUT / rel, files)
