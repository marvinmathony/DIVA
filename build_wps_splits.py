"""Within-participant 80/20 splits ("wps") so step-1 lookup embeddings can be evaluated on held-out trials of the
SAME participants. For every participant, 20% of their valid trials become the test set; train arrays keep the full
input sequences but mask test targets to -100 (ignored by every loss), test arrays mask the train targets. Nothing in
the source directories is touched; output = data_wps/<name>/ with the layout run_Q_model.py expects (train == test
participants, empty val).
  block    : hold out 20% of a participant's valid blocks (random, fixed seed)  — thalmann 2-armed (10-trial blocks),
             thalmann horizon (1-6 free choices per game)
  temporal : hold out the LAST 20% of valid trials within every block         — thalmann restless (200-trial sessions),
             dezfouli (6-202-trial blocks), synthetic (single 200-trial sequence)"""
import os, shutil, numpy as np, pandas as pd
rng = np.random.default_rng(7); OUT = "data_wps"; FRAC = 0.2
def split(src, name, mode, extra=(), synth=False):
    dst = f"{OUT}/{name}"; os.makedirs(dst, exist_ok=True)
    xin = np.load(f"{src}/xin_train.npy"); c = np.load(f"{src}/c_train.npy"); oh = np.load(f"{src}/choice_one_hot_train.npy")
    c2 = c if c.ndim == 3 else c[:, None]; valid = c2 >= 0; test = np.zeros_like(valid); N, Bk, T = c2.shape
    for i in range(N):
        if mode == "block":
            vb = np.where(valid[i].any(1))[0]; tb = rng.choice(vb, max(1, int(round(FRAC * len(vb)))), replace=False); test[i, tb] = valid[i, tb]
        else:
            for b in range(Bk):
                vt = np.where(valid[i, b])[0]
                if len(vt): test[i, b, vt[-max(1, int(round(FRAC * len(vt)))):]] = True
    train = valid & ~test
    c_tr = np.where(train, c2, -100).astype(c.dtype); c_te = np.where(test, c2, -100).astype(c.dtype)
    if c.ndim == 2: c_tr, c_te = c_tr[:, 0], c_te[:, 0]
    np.save(f"{dst}/xin_train.npy", xin); np.save(f"{dst}/xin_test.npy", xin); np.save(f"{dst}/c_train.npy", c_tr); np.save(f"{dst}/c_test.npy", c_te)
    np.save(f"{dst}/choice_one_hot_train.npy", oh); np.save(f"{dst}/choice_one_hot_test.npy", oh)
    for nm, arr in (("xin", xin), ("c", c), ("choice_one_hot", oh)): np.save(f"{dst}/{nm}_val.npy", arr[:0])
    df = pd.read_csv(f"{src}/df_train.csv"); df.to_csv(f"{dst}/df_train.csv", index=False); df.to_csv(f"{dst}/df_test.csv", index=False)
    for f in extra:
        if os.path.exists(f"{src}/{f}"): shutil.copy(f"{src}/{f}", f"{dst}/{f}")
    if synth and os.path.exists(f"{src}/pA_train.npy"): shutil.copy(f"{src}/pA_train.npy", f"{dst}/pA_test.npy")   # same participants
    np.save(f"{dst}/test_mask.npy", test if c.ndim == 3 else test[:, 0])
    nt = test.reshape(N, -1).sum(1); print(f"{name:14s} N={N:3d} {mode:8s} train trials {train.sum():7d} test {test.sum():6d} ({test.sum()/valid.sum():.3f})  test/participant min {nt.min()} max {nt.max()}")
split("data_sub_t0_full", "thalmann_t0", "block", extra=("task_ids_per_block.npy", "subids_full.npy"))
split("data_sub_t1_full", "thalmann_t1", "temporal", extra=("task_ids_per_block.npy", "subids_full.npy"))
split("data_sub_t2_full", "thalmann_t2", "block", extra=("task_ids_per_block.npy", "subids_full.npy"))
split("data_dezfouli_all101_fix", "dezfouli", "temporal")
for d in (0, 2, 5, 10, 17): split(f"data_dataset{d}", f"synth_d{d}", "temporal", extra=("pA_train.npy", "rewards_train.npy"), synth=True)
