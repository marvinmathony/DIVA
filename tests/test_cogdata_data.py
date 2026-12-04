"""Equivalence of the data pipeline with the original files.

cogdata_processed_md5.csv.gz holds the md5 of every file the original pipeline wrote for the paper (data_dataset{D}/, data_dezfouli/fold{F}/,
data_dezfouli_all101_fix/, data_thalmann_s2/, data_thalmann_s2_full/, data_sub_*/, data_sub_*_fixpad/, data_wps/*) under the new directory
names. The tests regenerate every file in memory through experiments/<dataset>/prepare_data.py and compare the bytes that
prepare_data would write. Trait targets: md5 of the published trait_targets.csv (with the CFA factors provided by the original authors) or of the 10 public
targets.

Run: python tests/test_cogdata_data.py (or pytest). Needs data/download.py; the multi-task check (about 10 min and 8 GB of memory) runs only with
DIVA_SLOW_TESTS=1.
"""
import hashlib
import importlib.util
import io
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from diva.paths import RAW

REF = pd.read_csv(Path(__file__).parent / "reference" / "cogdata_processed_md5.csv.gz", dtype=str).fillna("")
TRAITS_MD5 = {True: "ae246e1a6fe36cfd852ad7fbae2123ad", False: "2040b24910a520549442cc553dbf2f73"}


def _md5(x):
    if isinstance(x, np.ndarray): b = io.BytesIO(); np.save(b, x); return hashlib.md5(b.getvalue()).hexdigest()
    return hashlib.md5(x.to_csv(index=False).encode()).hexdigest()

def _prepare(dataset):
    spec = importlib.util.spec_from_file_location(f"prepare_{dataset}", ROOT / "experiments" / dataset / "prepare_data.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def _need_raw():
    if not (RAW / "for_plos.csv").exists(): raise unittest.SkipTest("run data/download.py first")


def _check(dataset, outputs):
    ref = REF[REF.dataset == dataset].set_index(["dir", "file"])["md5"]; seen = set()
    for rel, files in outputs:
        for name, x in files.items():
            fn = f"{name}.npy" if isinstance(x, np.ndarray) else f"{name}.csv"; seen.add((rel, fn))
            assert _md5(x) == ref[(rel, fn)], (dataset, rel, fn)
    assert seen == set(ref.index), set(ref.index) ^ seen


def test_raw_md5():
    _need_raw(); spec = importlib.util.spec_from_file_location("download", ROOT / "data" / "download.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for name, h in m.MD5.items():
        if name in m.OSF or name == "for_plos.csv": assert m.md5(RAW / name) == h, name


def test_synthetic():
    _check("synthetic", _prepare("synthetic").outputs())


def test_dezfouli():
    _need_raw(); m = _prepare("dezfouli"); _check("dezfouli", m.outputs(m.load_raw()))


def test_multitask():
    _need_raw()
    if os.environ.get("DIVA_SLOW_TESTS") != "1": raise unittest.SkipTest("set DIVA_SLOW_TESTS=1")
    m = _prepare("multitask"); _check("multitask", m.outputs(m.load_raw()))


def test_traits():
    _need_raw()
    from diva.data.multitask import cohort, load_raw, load_traits
    t = load_traits(cohort(load_raw())["subid"].values)
    assert _md5(t.rename_axis("subid").reset_index()) == TRAITS_MD5[(RAW / "CFA_compound_questionnaire_factors_s1.csv").exists()]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("ok  ", k)
            except unittest.SkipTest as e: print("skip", k, e)
