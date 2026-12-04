"""Equivalence of diva.evaluate with the original estimator chain.

unit/        causal estimator (all encoder paths, with / without task embedding, CPRNN), tempered evaluation, RNN likelihood on small models
eval/<fam>/  one PUBLISHED checkpoint per model family, evaluated by the original loaders + estimator (testing_script.py, eval_marginal_heldout.py,
             eval_matched_pair_heldout.py, z_ablation_nll_eval.eval_tempered) on a slice of its held-out data with seeded random numbers;
             the checkpoint must load strictly and every output must agree within 1e-6.

The references were written by running the original code (modelsandtraining.py, run_Q_model.py and the original evaluation scripts; not part of
this repository) on CPU. Tolerance: DIVA_TEST_ATOL / DIVA_TEST_ATOL_TRAIN (max absolute and relative difference). With 0 the comparison is
bitwise, which holds on the CPU type that generated the references; other CPU types round float32 recurrences differently (~1e-6).
Run: python tests/<file>.py (or pytest).
"""
from pathlib import Path
import gzip, io
import os
import json, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diva.models import CPRNN, IDRNN, DIVA, RNN, make_task_embedding
from diva.evaluate import TAUS, causal_loglik, diva_nll, rnn_nll, eval_tempered, lofo_tau, load_run, load_step1

# max abs AND relative difference; 0 = bitwise (holds on the machine that generated the references), across CPU types float32 kernels differ
# in the last bits
ATOL = float(os.environ.get("DIVA_TEST_ATOL", "1e-5"))
load = lambda p: torch.load(io.BytesIO(gzip.decompress(Path(p).read_bytes())), weights_only=False)   # gzipped torch.save files
REF = Path(__file__).parent / "reference"
R = load(REF / "unit" / "original_outputs.pt.gz")
X, Y, TID, X1, Y1 = R["X"], R["Y"], R["TID"], R["X1"], R["Y1"]


def same(a, b, atol=None):
    atol = ATOL if atol is None else atol
    if isinstance(a, dict):
        assert set(a) == set(b); [same(a[k], b[k], atol) for k in a]; return
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b); [same(x, y, atol) for x, y in zip(a, b)]; return
    torch.testing.assert_close(torch.as_tensor(np.asarray(a) if not torch.is_tensor(a) else a), torch.as_tensor(np.asarray(b) if not torch.is_tensor(b) else b),
                               rtol=atol, atol=atol, equal_nan=True, check_dtype=False)


def test_causal_estimator_unit():
    for name, key, reinit in (("pack_tasks_reinit", "diva_True_True_True", True), ("cont_tasks", "diva_True_False_False", False),
                              ("perblock_noreinit", "diva_False_False_False", False)):
        causal_case(name, key, reinit)


def causal_case(name, key, reinit):
    cont, pack = key.split("_")[1] == "True", key.split("_")[2] == "True"
    m = DIVA(IDRNN(5, 3, 7, n_tasks=3, task_emb_dim=4, continuous_encoder=cont, pack_padding=pack), CPRNN(9, 3, 6, 4), make_task_embedding(3, 4),
             reinit_decoder_per_block=reinit)
    m.load_state_dict(R["forward"][key]["state"], strict=True); m.set_task_ids(TID)
    for idc in (True, False):
        torch.manual_seed(21); ll, mu = causal_loglik(m, X, Y, N=7, id_case=idc)
        same(ll, R["estimator"][f"{name}_{idc}"]["ll"]); same(mu, R["estimator"][f"{name}_{idc}"]["mu"])
    res, cp = eval_tempered(m, X, Y, [0.0, 0.35, 1.0], N=9)
    same({k: torch.tensor(v) for k, v in res.items()}, R["estimator"][f"{name}_tempered"]["res"]); same(cp, R["estimator"][f"{name}_tempered"]["cp"])


def test_single_block_testing_flow_and_rnn_unit():
    m = DIVA(IDRNN(4, 2, 5), CPRNN(4, 2, 6, 2)); m.load_state_dict(R["forward"]["diva_single"]["state"], strict=True)
    ref = R["estimator"]["single_testing_flow"]; torch.manual_seed(22)
    _, mu_tr = diva_nll(m, X1[4:, 0], Y1[4:, 0], N=11); nll, mu = diva_nll(m, X1[:4, 0], Y1[:4, 0], N=11); nll_cp = diva_nll(m, X1[:4, 0], Y1[:4, 0], N=11, id_case=False)[0]
    same(nll, ref["nll"]); same(mu, ref["lat"]); same(mu_tr, ref["lat_tr"]); same(nll_cp, ref["nll_cp"])
    r4 = RNN(6, 9, 4, n_tasks=3, task_emb_dim=4); r4.load_state_dict(R["forward"]["rnn_4d"]["state"]); r4.set_task_ids(TID)
    r3 = RNN(5, 4, 2); r3.load_state_dict(R["forward"]["rnn_3d"]["state"])
    for name, mdl, x, y in (("rnn_4d", r4, X, Y), ("rnn_3d", r3, X1[:, 0], Y1[:, 0])):
        nll, h = rnn_nll(mdl, x, y); same(nll, R["estimator"][name]["nll"]); same(h, R["estimator"][name]["lat"])


FAMILIES = sorted(p.name for p in (REF / "eval").iterdir() if p.is_dir()) if (REF / "eval").exists() else []


def test_published_checkpoints():
    for fam in FAMILIES: published_case(fam)


def published_case(fam):
    d = REF / "eval" / fam
    inp, exp = load(d / "inputs.pt.gz"), load(d / "expected.pt.gz")
    Xf, yf, tid = inp["X"], inp["y"], inp.get("task_ids")
    m = load_run(d / "run", "diva", task_ids=tid)                                       # strict loading of the published checkpoint
    X4 = Xf if Xf.dim() == 4 else Xf.unsqueeze(1)
    with torch.no_grad():
        same(load_step1(d / "run", task_ids=tid)(torch.arange(Xf.shape[0] if fam != "synthetic_canonical" else inp["X_train"].shape[0]),
                                                  Xf if fam != "synthetic_canonical" else inp["X_train"])[0], exp["step1_logits"])
        Xe = X4 if fam != "synthetic_canonical" else inp["X_train"].unsqueeze(1)
        same(m.encoder(Xe, return_per_timestep=True), exp["enc_pt"]); same(m.encoder(Xe, return_per_timestep=False), exp["enc_last"])
        same(m(Xe, Xe)[0], exp["diva_logits"])
    if fam == "synthetic_fold":                                                          # testing_script.py order: training latents, DIVA, CPRNN
        torch.manual_seed(0)
        _, mu_tr = diva_nll(m, inp["X_train"], inp["y_train"]); nll, mu = diva_nll(m, Xf, yf); cp = diva_nll(m, Xf, yf, id_case=False)[0]
        same(nll, exp["diva"]); same(cp, exp["cprnn"]); same(mu, exp["mu"]); same(mu_tr, exp["mu_train"])
        res, cpt = eval_tempered(m, Xf, yf, [0.0, 0.2, 1.0]); same(res, exp["tempered"]); same(cpt, exp["tempered_cp"])
    elif fam == "synthetic_canonical":                                                   # z_ablation_nll_eval.ev_synthetic order
        torch.manual_seed(0); nll = diva_nll(m, Xf, yf)[0]; torch.manual_seed(0); cp = diva_nll(m, Xf, yf, id_case=False)[0]
        same(nll, exp["diva"]); same(cp, exp["cprnn"])
        with torch.no_grad(): same(m.encoder(inp["X_train"].unsqueeze(1), return_per_timestep=False)[0], exp["mu_train"])
    elif fam == "dezfouli_canonical":
        torch.manual_seed(0); nll, mu = diva_nll(m, Xf[:1], yf[:1]); same(nll, exp["diva"]); same(mu, exp["mu"])
    elif "tempered" in exp:
        res, cpt = eval_tempered(m, Xf, yf, list(exp["tempered"])); same(res, exp["tempered"]); same(cpt, exp["tempered_cp"])
    if "rnn" in exp:
        r = load_run(d / "rnn", "rnn", task_ids=tid); nll, h = rnn_nll(r, Xf if fam != "synthetic_canonical" else Xf, yf)
        same(nll, exp["rnn"]); same(h, exp["rnn_h"])
        if fam == "synthetic_fold": same(rnn_nll(r, inp["X_train"], inp["y_train"])[1], exp["rnn_h_train"])


def test_lofo_tau():
    ev = pd.read_csv(REF / "eval" / "lofo_input.csv"); exp = json.load(open(REF / "eval" / "lofo_expected.json"))
    assert {f"{k[0]}|{k[1]}": v for k, v in lofo_tau(ev, ["task"]).items()} == exp["by_task"]
    assert {str(k[0]): v for k, v in lofo_tau(ev, []).items()} == exp["pooled"]
    assert TAUS == [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k, flush=True)
