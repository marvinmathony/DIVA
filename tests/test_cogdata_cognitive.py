"""Equivalence of diva.cognitive with the original cognitive-model code. References in tests/reference/ were computed with the original
scripts (dezfouli_cog_model.py, thalmann_cog_model_{pooled,3task,3task_pertask}.py, compute_synthetic_cog_nll_marginal.py):

cogdata_ll.csv             log-likelihoods of every model at random parameters on real participants (must agree bitwise)
cogdata_em_short.json      2 EM iterations on 6 training participants, 100-sample MC marginals of 3 held-out participants, CP fit (bitwise)
cogdata_published_nll.csv.gz  the published per-participant held-out NLLs (Figs. 2a, 3a, 4a, S10a); compared with the outputs of
                           experiments/<dataset>/fit_cognitive.py in RUNS/<dataset>/cognitive/ when these exist (hours of CPU time)

Run: python tests/test_cogdata_cognitive.py (or pytest). Real-data tests need data/download.py.
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from diva.cognitive import dezfouli as cd, multitask as cm, synthetic as cs
from diva.cognitive.em import fit_cp, marginal_ll, run_em
from diva.data import dezfouli as dd, multitask as dm, synthetic as ds
from diva.paths import RAW, RUNS

REF = Path(__file__).parent / "reference"


def _need_raw():
    if not (RAW / "for_plos.csv").exists(): raise unittest.SkipTest("run data/download.py first")


def _units(dataset, ids):
    """Model data of the reference participants: dezfouli / multitask by subid, synthetic by session position in dataset 100, fold 0."""
    if dataset == "dezfouli": return dict(zip(ids, cd.participants(dd.load_raw(), ids)))
    if dataset == "multitask": P = cm.participants(ids, dm.load_raw()); return {k: dict(zip(ids, P[int(k[-1])] if k[-1] != "2" else P[2]["cog" if k.startswith("cog") else "ill"])) for k in cm.MODELS}
    return dict(enumerate(cs.sessions(ds.folds(ds.load(100))[0]["df_train"])[1]))

def _model(dataset, name): return {"dezfouli": cd.MODELS, "multitask": cm.MODELS, "synthetic": cs.MODELS}[dataset][name]


def test_likelihoods():
    _need_raw(); ref = pd.read_csv(REF / "cogdata_ll.csv", float_precision="round_trip")
    for dataset, g in ref.groupby("dataset"):
        U = _units(dataset, sorted(g["unit"].unique()))
        for _, r in g.iterrows():
            d = U[r.model][r.unit] if dataset == "multitask" else U[r.unit]
            assert _model(dataset, r.model).ll(np.array(json.loads(r.theta)), d) == r.ll, (dataset, r.model, r.unit)


def _fold0(dataset):
    if dataset == "dezfouli": tr, te = dd.outer_folds(np.arange(101))[0]; return tr[:6].tolist(), te[:3].tolist()
    tr, te = dm.outer_folds(dm.cohort(dm.load_raw())["subid"].values)[0]; return tr[:6].tolist(), te[:3].tolist()


def test_em_short():
    _need_raw(); ref = json.load(open(REF / "cogdata_em_short.json"))
    for key, r in ref.items():
        dataset, name = key.split("/"); model = _model(dataset, name)
        if dataset == "synthetic":
            f = ds.folds(ds.load(100))[0]; D_tr, D_te = cs.sessions(f["df_train"])[1][:6], cs.sessions(f["df_test"])[1][:3]; seeds = [0, 1, 2]
        else:
            tr, te = _fold0(dataset); U_tr, U_te = _units(dataset, tr), _units(dataset, te)
            if dataset == "multitask": U_tr, U_te = U_tr[name], U_te[name]
            D_tr, D_te = [U_tr[i] for i in tr], [U_te[i] for i in te]; seeds = te if dataset == "dezfouli" else [0, 1, 2]
        m, v, h, _ = run_em(model, D_tr, n_iter=2)
        assert m.tolist() == r["m"] and v.tolist() == r["v"] and h.tolist() == r["h"], key
        assert [marginal_ll(model, m, v, d, 100, s) for d, s in zip(D_te, seeds)] == r["mc"], key
        assert fit_cp(model, D_tr, seed=0).tolist() == r["cp"], key


def test_published_nll():
    """Outputs of fit_cognitive.py (all folds that exist) against the published held-out NLLs, exactly."""
    ref = pd.read_csv(REF / "cogdata_published_nll.csv.gz", float_precision="round_trip", dtype={"fold": str, "task": str}).fillna({"task": ""})
    read = lambda p: pd.read_csv(p, float_precision="round_trip")
    found = 0
    for (dataset, fold, task), g in ref.groupby(["dataset", "fold", "task"]):
        root = RUNS / dataset / "cognitive"
        for model, gm in g.groupby("model"):
            if dataset == "synthetic":
                p = root / f"{fold}.csv"
                if not p.exists(): continue
                new = read(p).query("model == @model").set_index("session")["nll_summed"]
            else:
                name, kind = model.split(" "); p = root / f"fold{fold}" / f"{name}_{'hier' if kind == 'hier.' else 'cp'}{'_' + task if task else ''}.csv"
                if not p.exists(): continue
                new = read(p).set_index("subid")["total_nll"]
            assert (new.loc[gm["unit"].values].values == gm["total_nll"].values).all(), (dataset, fold, task, model); found += 1
    if not found: raise unittest.SkipTest("no fit_cognitive.py outputs in RUNS/<dataset>/cognitive/")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("ok  ", k)
            except unittest.SkipTest as e: print("skip", k, e)
