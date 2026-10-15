"""Block-holdout variant of the Dezfouli within-participant split (analogue of the thalmann block splits): hold out 2 of the
12 blocks per participant (random, fixed seed 11); everything else as build_wps_splits.py. -> data_wps/dezfouli_block/"""
import os, numpy as np, pandas as pd
rng = np.random.default_rng(11); src, dst = "data_dezfouli_all101_fix", "data_wps/dezfouli_block"; os.makedirs(dst, exist_ok=True)
xin = np.load(f"{src}/xin_train.npy"); c = np.load(f"{src}/c_train.npy"); oh = np.load(f"{src}/choice_one_hot_train.npy"); valid = c >= 0; test = np.zeros_like(valid)
for i in range(c.shape[0]):
    vb = np.where(valid[i].any(1))[0]; tb = rng.choice(vb, 2, replace=False); test[i, tb] = valid[i, tb]
train = valid & ~test
np.save(f"{dst}/xin_train.npy", xin); np.save(f"{dst}/xin_test.npy", xin); np.save(f"{dst}/c_train.npy", np.where(train, c, -100).astype(c.dtype)); np.save(f"{dst}/c_test.npy", np.where(test, c, -100).astype(c.dtype))
np.save(f"{dst}/choice_one_hot_train.npy", oh); np.save(f"{dst}/choice_one_hot_test.npy", oh)
for nm, arr in (("xin", xin), ("c", c), ("choice_one_hot", oh)): np.save(f"{dst}/{nm}_val.npy", arr[:0])
df = pd.read_csv(f"{src}/df_train.csv"); df.to_csv(f"{dst}/df_train.csv", index=False); df.to_csv(f"{dst}/df_test.csv", index=False); np.save(f"{dst}/test_mask.npy", test)
nt = test.reshape(c.shape[0], -1).sum(1); print(f"dezfouli_block: test trials {test.sum()} ({test.sum()/valid.sum():.3f}); per participant min {nt.min()} max {nt.max()}")
