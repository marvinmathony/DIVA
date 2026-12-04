"""Training data of the N = 100 sample-size pools (Fig. S3c): data/processed/dataset{D}_n100/ = the 100 training agents
np.sort(default_rng(2026 + D).choice(200, 100, replace=False)) of data/processed/dataset{D} (sessions renumbered 0-99, selection in
selected_idx.npy) and the same rows of the test simulation (the legacy step-1 trainer scores test agent i with training embedding i, so the
test set may not be larger than the training set) [amort_n100_submit.build].

Usage: python experiments/synthetic/make_n100_data.py [--datasets 100 ... 109]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
from diva.paths import DATA

__all__ = ["build"]


def build(D, root=DATA / "processed"):
    src, dst = Path(root) / f"dataset{D}", Path(root) / f"dataset{D}_n100"; dst.mkdir(parents=True, exist_ok=True)
    sel = np.sort(np.random.default_rng(2026 + D).choice(200, 100, replace=False)); new = {s: i for i, s in enumerate(sel)}
    for f in ("xin_train", "c_train", "choice_one_hot_train", "pA_train", "rewards_train", "xin_test", "c_test", "choice_one_hot_test", "pA_test"):
        np.save(dst / f"{f}.npy", np.load(src / f"{f}.npy")[sel])
    for f in ("df_train", "df_test", "session_ll_df_test"):
        df = pd.read_csv(src / f"{f}.csv"); df = df[df.session.isin(sel)].copy(); df["session"] = df.session.map(new); df.to_csv(dst / f"{f}.csv", index=False)
    for f in ("true_parameter_values", "true_test_parameter_values"): pd.read_csv(src / f"{f}.csv").iloc[sel].reset_index(drop=True).to_csv(dst / f"{f}.csv", index=False)
    np.save(dst / "selected_idx.npy", sel)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--datasets", type=int, nargs="+", default=list(range(100, 110)))
    for D in ap.parse_args().datasets: build(D)
