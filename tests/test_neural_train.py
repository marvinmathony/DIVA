"""Training equivalence with the original code (CPU, fixed seeds).

unit/original_outputs.pt  per-epoch losses / validation curves / final weights of every original trainer (step 1, legacy step 1, step 2 with and
                          without validation, step-2 inner CV, step 2.5, RNN with validation / final fit / inner CV, legacy RNN, legacy step 2)
train_runs/<name>/        complete runs of the original run_Q_model.py on tiny data subsets (train_data/<family>/): synthetic per-fold, no-inner-CV
                          and legacy full-cohort; Dezfouli continuous, pack_padding + step1_from + step 2.5, per-block; multi-task with task
                          embedding (uniform and task0_zero block weights, packed and continuous encoder); RNN for every family.
                          experiments/train.py must reproduce config values, step-1 embeddings and model, and every checkpoint.

The references were written by running the original code (modelsandtraining.py, run_Q_model.py and the original evaluation scripts; not part of
this repository) on CPU. Tolerance: DIVA_TEST_ATOL / DIVA_TEST_ATOL_TRAIN (max absolute and relative difference). With 0 the comparison is
bitwise, which holds on the CPU type that generated the references; other CPU types round float32 recurrences differently (~1e-6).
Run: python tests/<file>.py (or pytest).
"""
from pathlib import Path
import gzip, io
import copy, json, os, subprocess, sys, tempfile
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from diva.models import CPRNN, LookupEncoder, Step1Model, IDRNN, DIVA, RNN, make_task_embedding
from diva.train import train_step1, train_step1_legacy, train_step2, inner_cv_step2, train_step2_5, train_rnn, inner_cv_rnn

# max abs AND relative difference; 0 = bitwise (holds on the machine that generated the references), across CPU types float32 kernels differ
# in the last bits
ATOL = float(os.environ.get("DIVA_TEST_ATOL_TRAIN", "1e-4"))
load = lambda p: torch.load(io.BytesIO(gzip.decompress(Path(p).read_bytes())), weights_only=False)   # gzipped torch.save files
REF = Path(__file__).parent / "reference"
R = load(REF / "unit" / "original_outputs.pt.gz")
X, Y, TID = R["X"], R["Y"], R["TID"]; T = R["train"]


def same(a, b, atol=None):
    atol = ATOL if atol is None else atol
    if isinstance(a, dict):
        assert set(a) == set(b); [same(a[k], b[k], atol) for k in a]; return
    if isinstance(a, (tuple, list)) and not isinstance(b, torch.Tensor):
        assert len(a) == len(b); [same(x, y, atol) for x, y in zip(a, b)]; return
    torch.testing.assert_close(torch.as_tensor(np.asarray(a, dtype=float) if not torch.is_tensor(a) else a),
                               torch.as_tensor(np.asarray(b, dtype=float) if not torch.is_tensor(b) else b), rtol=atol, atol=atol, equal_nan=True, check_dtype=False)


def frozen_step1_parts():
    s1 = Step1Model(LookupEncoder(5, 3), CPRNN(9, 3, 6, 4), n_tasks=3, task_emb_dim=4); s1.load_state_dict(R["construct"]["step1"])
    dec, temb = copy.deepcopy(s1.decoder), copy.deepcopy(s1.task_embedding)
    for p in [*dec.parameters(), *temb.parameters()]: p.requires_grad = False
    return dec, temb


def diva_mt(dec, temb):
    m = DIVA(IDRNN(5, 3, 7, n_tasks=3, task_emb_dim=4, continuous_encoder=True, pack_padding=True), dec, temb, reinit_decoder_per_block=True); m.set_task_ids(TID)
    return m


def test_step1():
    s = Step1Model(LookupEncoder(5, 3), CPRNN(9, 3, 6, 4), n_tasks=3, task_emb_dim=4); s.load_state_dict(T["step1"]["init"]); s.set_task_ids(TID)
    losses, best = train_step1(s, torch.arange(5), X, Y, 40)
    same(losses, T["step1"]["losses"]); assert best == T["step1"]["best_epoch"]; same(s.state_dict(), T["step1"]["state"])
    with torch.no_grad(): same(s.encoder(torch.arange(5)), T["step1"]["z"])


def test_step1_legacy():
    Xs, ys, Xt, yt, pA, pAt = T["step1_legacy"]["data"]
    s = Step1Model(LookupEncoder(8, 1), CPRNN(4, 1, 5, 2)); s.load_state_dict(T["step1_legacy"]["init"])
    losses, _ = train_step1_legacy(s, torch.arange(8), Xs, ys, torch.arange(5), Xt, yt, pA, pAt, 60)
    same(losses, T["step1_legacy"]["losses"]); same(s.state_dict(), T["step1_legacy"]["state"])


def test_step2_validation_curves():
    dec, temb = frozen_step1_parts(); m = diva_mt(dec, temb); m.load_state_dict(T["step2_val"]["init"]); zt = T["step2_val"]["zt"]
    np.random.seed(34)
    out = train_step2(m, X[:3], X[:3], Y[:3], zt[:3], 30, 0.2, torch.ones(3), val=(X[3:], X[3:], Y[3:], zt[3:]))
    same(out["train_loss"], T["step2_val"]["train"]); same(out["val_loss"], T["step2_val"]["val"])
    same(out["val_nll"], T["step2_val"]["val_nll"]); same(out["val_z_std"], T["step2_val"]["val_zstd"])


def test_step2_final_and_checkpoints():
    dec, temb = frozen_step1_parts(); m = diva_mt(dec, temb); m.load_state_dict(T["step2"]["init"]); zt = T["step2_val"]["zt"]
    np.random.seed(35)
    with tempfile.TemporaryDirectory() as cd, tempfile.TemporaryDirectory() as ld:
        out = train_step2(m, X, X, Y, zt, 200, 0.2, torch.ones(3), checkpoint_dir=cd, loss_dir=ld)
        same(torch.load(f"{cd}/epoch0100.pt"), T["step2"]["ckpt100"]); same(float(np.load(f"{ld}/epoch_0100.npy")), T["step2"]["loss100"])
    same(out["train_loss"], T["step2"]["train"]); same(m.state_dict(), T["step2"]["state"])


def test_step2_inner_cv():
    dec, temb = frozen_step1_parts(); zt = T["step2_val"]["zt"]
    torch.manual_seed(36); np.random.seed(36)
    cv = inner_cv_step2(lambda: diva_mt(dec, temb), X, X, Y, zt, 25, 0.2, torch.ones(3))
    ref = T["step2_cv"]; assert cv["selected_epoch"] == int(ref["selected_epoch"])
    same(cv["val_loss"], ref["mean_val_elbos"]); same(cv["val_nll"], ref["mean_val_nll_flats"]); same(cv["val_z_std"], ref["mean_z_std_per_epoch"])


def test_step2_5():
    m = DIVA(IDRNN(5, 3, 7, continuous_encoder=True, pack_padding=True), CPRNN(5, 3, 6, 4), reinit_decoder_per_block=True); m.load_state_dict(T["step2_5"]["init"])
    losses = train_step2_5(m, X, X, Y, 20, lr=5e-4)
    same(losses, T["step2_5"]["losses"]); same(m.state_dict(), T["step2_5"]["state"]); assert m.return_per_timestep is False


def rnn_mt():
    r = RNN(6, 9, 4, n_tasks=3, task_emb_dim=4); r.set_task_ids(TID); return r


def test_rnn():
    r = rnn_mt(); r.load_state_dict(T["rnn_val"]["init"])
    out = train_rnn(r, X[:3], Y[:3], 30, val=(X[3:], Y[3:])); same(out["train_loss"], T["rnn_val"]["train"]); same(out["val_loss"], T["rnn_val"]["val"])
    r = rnn_mt(); r.load_state_dict(T["rnn_final"]["init"])
    with tempfile.TemporaryDirectory() as cd:
        out = train_rnn(r, X, Y, 120, checkpoint_dir=cd); same(torch.load(f"{cd}/epoch0100.pt"), T["rnn_final"]["ckpt100"])
    same(out["train_loss"], T["rnn_final"]["train"]); same(r.state_dict(), T["rnn_final"]["state"])
    torch.manual_seed(40); np.random.seed(40)
    cv = inner_cv_rnn(rnn_mt, X, Y, 25); assert cv["selected_epoch"] == int(T["rnn_cv"]["selected_epoch"]); same(cv["val_loss"], T["rnn_cv"]["mean_val_elbos"])


def test_legacy_rnn_and_step2():
    Xs, ys, Xt, yt, pA, pAt = T["step1_legacy"]["data"]
    r = RNN(5, 4, 2); r.load_state_dict(T["rnn_legacy"]["init"])
    with tempfile.TemporaryDirectory() as cd, tempfile.TemporaryDirectory() as ld:
        train_rnn(r, Xs, ys, 100, checkpoint_dir=cd, loss_dir=ld, save_first=True)
        for ep in (1, 100):
            same(torch.load(f"{cd}/epoch{ep:04d}.pt"), T["rnn_legacy"][f"ckpt{ep}"]); same(float(np.load(f"{ld}/epoch_{ep:04d}.npy")), T["rnn_legacy"][f"loss{ep}"])
    dec = CPRNN(4, 1, 5, 2)
    for p in dec.parameters(): p.requires_grad = False
    m = DIVA(IDRNN(4, 1, 5), dec); m.load_state_dict(T["step2_legacy"]["init"]); np.random.seed(42)
    with tempfile.TemporaryDirectory() as cd, tempfile.TemporaryDirectory() as ld:
        train_step2(m, Xs.unsqueeze(1), Xs.unsqueeze(1), ys.unsqueeze(1), T["step2_legacy"]["z"], 100, 0.2, checkpoint_dir=cd, loss_dir=ld, save_first=True)
        for ep in (1, 100):
            same(torch.load(f"{cd}/epoch{ep:04d}.pt"), T["step2_legacy"][f"ckpt{ep}"]); same(float(np.load(f"{ld}/epoch_{ep:04d}.npy")), T["step2_legacy"][f"loss{ep}"])


RUNS = sorted(p.name for p in (REF / "train_runs").iterdir()) if (REF / "train_runs").exists() else []
CFG_KEYS = ["cv_selected_epoch", "cv_val_loss", "cv_val_nll", "cv_z_std_final", "step1_specificity", "step1_matched_nll", "step1_mismatched_nll",
            "step2_5_final_nll", "no_inner_cv"]


def test_cli_end_to_end():
    """Slow (one full tiny training per original run, ~10 s each)."""
    for name in RUNS:
        with tempfile.TemporaryDirectory() as d: cli_case(name, Path(d))


def cli_case(name, tmp_path):
    ref = REF / "train_runs" / name; cmd = json.load(open(ref / "cmd.json"))
    args = [str(REF / "train_runs" / a[1:]) if a.startswith("@") else a for a in cmd["args"]]
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "train.py"), *args, "--data_dir", str(REF / "train_data" / cmd["family"]),
                        "--run_dir", str(tmp_path), "--device", "cpu"], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stderr[-3000:]
    a, b = json.load(open(tmp_path / "config.json")), json.load(open(ref / "config.json"))
    for k in CFG_KEYS:
        assert (k in a) == (k in b), k
        if k in b: assert abs(float(a[k]) - float(b[k])) <= ATOL, (k, a[k], b[k])
    assert {k: v for k, v in a["model_config"].items()} == {k: v for k, v in b["model_config"].items() if k != "block_structure"}
    for f in ("step1_z_lookup.npy", "z_std_curve.npy"):
        assert (tmp_path / f).exists() == (ref / f).exists(), f
        if (ref / f).exists(): same(np.load(tmp_path / f), np.load(ref / f))
    if (ref / "frozen_decoder").exists(): same(torch.load(tmp_path / "frozen_decoder" / "policy_model.pt"), torch.load(ref / "frozen_decoder" / "policy_model.pt"))
    sel = b.get("cv_selected_epoch")              # inner-CV runs: the original also left inner-fold checkpoints beyond the selected epoch
    ck = [f for f in os.listdir(ref / "checkpoints") if sel is None or "pre_step25" in f or int(f[5:9]) <= sel]
    assert ck and set(ck) <= set(os.listdir(tmp_path / "checkpoints"))
    for f in ck: same(torch.load(tmp_path / "checkpoints" / f), torch.load(ref / "checkpoints" / f))
    for f in (os.listdir(ref / "loss") if (ref / "loss").exists() else []):
        if sel is None or int(f[6:10]) <= sel: same(float(np.load(tmp_path / "loss" / f)), float(np.load(ref / "loss" / f)))


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k, flush=True)
