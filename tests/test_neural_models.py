"""Equivalence of diva.models with the original architectures (reference/unit/original_outputs.pt, written by the original modelsandtraining.py):
seeded construction (state dicts) and forward passes of every encoder path, DIVA, the step-1 model and the RNN.
The references were written by running the original code (modelsandtraining.py, run_Q_model.py and the original evaluation scripts; not part of
this repository) on CPU. Tolerance: DIVA_TEST_ATOL / DIVA_TEST_ATOL_TRAIN (max absolute and relative difference). With 0 the comparison is
bitwise, which holds on the CPU type that generated the references; other CPU types round float32 recurrences differently (~1e-6).
Run: python tests/<file>.py (or pytest).
"""
from pathlib import Path
import gzip, io
import os
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diva.models import CPRNN, LookupEncoder, Step1Model, IDRNN, DIVA, RNN, make_task_embedding

# max abs AND relative difference; 0 = bitwise (holds on the machine that generated the references), across CPU types float32 kernels differ
# in the last bits
ATOL = float(os.environ.get("DIVA_TEST_ATOL", "1e-5"))
load = lambda p: torch.load(io.BytesIO(gzip.decompress(Path(p).read_bytes())), weights_only=False)   # gzipped torch.save files
R = load(Path(__file__).parent / "reference" / "unit" / "original_outputs.pt.gz")
X, Y, TID, X1 = R["X"], R["Y"], R["TID"], R["X1"]
FW = R["forward"]


def same(a, b, atol=None):
    atol = ATOL if atol is None else atol
    """Recursive comparison of tensors / tuples / dicts: max |difference| <= atol (0 = bitwise)."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(); [same(a[k], b[k], atol) for k in a]; return
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b); [same(x, y, atol) for x, y in zip(a, b)]; return
    torch.testing.assert_close(torch.as_tensor(a), torch.as_tensor(b), rtol=atol, atol=atol, equal_nan=True, check_dtype=False)


def test_construction_order_and_state_dict_keys():
    torch.manual_seed(11)
    s1 = Step1Model(LookupEncoder(5, 3), CPRNN(9, 3, 6, 4), n_tasks=3, task_emb_dim=4)
    idr = IDRNN(5, 3, 7, n_tasks=3, task_emb_dim=4, continuous_encoder=True, pack_padding=True)
    rnn = RNN(6, 9, 4, n_tasks=3, task_emb_dim=4)
    for name, m in (("step1", s1), ("idrnn", idr), ("rnn", rnn)): same(m.state_dict(), R["construct"][name], atol=0)


PATHS = [(False, False), (True, False), (True, True)]   # (continuous_encoder, pack_padding)


def test_idrnn_paths():
    for (cont, pack), tasks in [(p, t) for p in PATHS for t in (False, True)]:
        ref = FW[f"idrnn_{cont}_{pack}_{tasks}"]
        e = IDRNN(5, 3, 7, n_tasks=3 if tasks else None, task_emb_dim=4 if tasks else 0, continuous_encoder=cont, pack_padding=pack)
        e.load_state_dict(ref["state"], strict=True); e.set_task_ids(TID)
        with torch.no_grad():
            same(e(X, True), ref["pt"]); same(e(X, False), ref["last"]); same(e(X[:, :2].contiguous(), False), ref["prefix2"])


def test_diva_forward():
    for (cont, pack), reinit in [(p, r) for p in PATHS for r in (False, True)]:
        ref = FW[f"diva_{cont}_{pack}_{reinit}"]
        m = DIVA(IDRNN(5, 3, 7, n_tasks=3, task_emb_dim=4, continuous_encoder=cont, pack_padding=pack), CPRNN(9, 3, 6, 4), make_task_embedding(3, 4),
                 reinit_decoder_per_block=reinit)
        m.load_state_dict(ref["state"], strict=True); m.set_task_ids(TID)
        with torch.no_grad():
            same(m(X, X), ref["out"])
            m.return_per_timestep = True; same(m(X, X), ref["out_pt"])


def test_diva_single_block_step1_rnn():
    m = DIVA(IDRNN(4, 2, 5), CPRNN(4, 2, 6, 2)); m.load_state_dict(FW["diva_single"]["state"], strict=True)
    s4 = Step1Model(LookupEncoder(5, 3), CPRNN(9, 3, 6, 4), n_tasks=3, task_emb_dim=4); s4.load_state_dict(FW["step1_4d"]["state"], strict=True); s4.set_task_ids(TID)
    s3 = Step1Model(LookupEncoder(6, 2), CPRNN(4, 2, 5, 2)); s3.load_state_dict(FW["step1_3d"]["state"], strict=True)
    r4 = RNN(6, 9, 4, n_tasks=3, task_emb_dim=4); r4.load_state_dict(FW["rnn_4d"]["state"], strict=True); r4.set_task_ids(TID)
    r3 = RNN(5, 4, 2); r3.load_state_dict(FW["rnn_3d"]["state"], strict=True)
    with torch.no_grad():
        same(m(X1, X1), FW["diva_single"]["out"])
        same(s4(torch.arange(5), X), FW["step1_4d"]["out"]); same(s3(torch.arange(6), X1[:, 0]), FW["step1_3d"]["out"])
        same(r4(X), FW["rnn_4d"]["out"]); same(r3(X1[:, 0]), FW["rnn_3d"]["out"])


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
