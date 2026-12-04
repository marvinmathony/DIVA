"""Unpack the shipped simulated datasets (data/synthetic/) into data/processed/:
  dataset{D}/            all files of the original data_dataset{D}/ (training and test simulation, true parameters, reward schedules)
  dataset{D}/fold{F}/    outer 3-fold split of the 200 training agents (Fig. 2a/b)
  wps/synth_d{D}/        within-participant split (last 20 % of trials held out) of datasets 0, 2, 5, 10, 17 (Fig. S1)
for the main-text datasets 100-109 and the original cohort 0-17. About 1 min, 0.3 GB.

Usage: python experiments/synthetic/prepare_data.py
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd

from diva.data import save, wps
from diva.data.synthetic import DATASETS_ORIG, DATASETS_POP, folds, load
from diva.paths import DATA

__all__ = ["OUT", "outputs"]
OUT = DATA / "processed"


def outputs(datasets=DATASETS_POP + DATASETS_ORIG):
    """Yield (directory relative to OUT, {file name: array | DataFrame})."""
    for D in datasets:
        d = load(D); yield f"dataset{D}", d
        for F, f in enumerate(folds(d)): yield f"dataset{D}/fold{F}", f
        if D in (0, 2, 5, 10, 17):
            c_tr, c_te, mask = wps.split(d["c_train"], "temporal"); df = pd.read_csv(io.StringIO(d["df_train"].to_csv(index=False)))
            yield f"wps/synth_d{D}", dict(xin_train=d["xin_train"], xin_test=d["xin_train"], c_train=c_tr, c_test=c_te,
                choice_one_hot_train=d["choice_one_hot_train"], choice_one_hot_test=d["choice_one_hot_train"], xin_val=d["xin_train"][:0],
                c_val=d["c_train"][:0], choice_one_hot_val=d["choice_one_hot_train"][:0], df_train=df, df_test=df, pA_train=d["pA_train"],
                pA_test=d["pA_train"], rewards_train=d["rewards_train"], test_mask=mask,
                true_parameter_values=d["true_parameter_values"], true_test_parameter_values=d["true_test_parameter_values"])


if __name__ == "__main__":
    for rel, files in outputs(): save(OUT / rel, files)
