"""Participant representations of the full-cohort multi-task pools, the inputs of trait_readout.py, coverage.py, pc1_axis.py and datascaling.py:
runs/multitask/representations/{sub}_{diva_z, rnn_h_all, rnn_h_s1}.npy, each (10 seeds, 238 participants, dim) float32.

diva_z     step-1 embeddings z (step1_z_lookup.npy) of the 10 DIVA seeds (FINAL_SEEDS[:10]), d_z = 3
rnn_h_all  hidden state of the 10 RNN seeds averaged over every trial whose input row is not padding: all blocks of both sessions, including
           the all-zero input rows of a session the participant did not do (the inputs these models were trained on)
rnn_h_s1   the same average over session-1 blocks only (identical block set for every participant; main-text convention)
The 'all available data' representation of the paper (rnn_h_all with the session-1 average for the 61 participants without session 2) is built
on the fly by common.load_rep(sub, 'rnn_h_clean'). Pools: runs/multitask/<sub>/{full_z3/diva, full/rnn}; t012 = the 3-task pool (Fig. 4b-d, S6, S7), other constellations =
the data-scaling pools (Fig. 4e, S8); RNN checkpoint = the inner-CV-selected (= last) epoch.

Inputs:  runs/multitask/<sub>/full_z3/diva/seed_S, runs/multitask/<sub>/full/rnn/seed_S, data/processed/multitask/sub_<sub>_full/
         {xin_train.npy, task_ids_per_block.npy}.
Compute: CPU, about 1 min per RNN seed and constellation (7 x 10 forward passes over 238 participants x up to 222 blocks); 16 GB memory.
Usage:   python analysis/multitask/representations.py [--subsets t012 ...] [--data data/processed/multitask] [--out runs/multitask/representations]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from diva.evaluate import load_run
from analysis.multitask.common import PROC, REP, SEEDS, SUBSETS, pool_dir, s1_blocks

__all__ = ["rnn_h_means", "main"]

@torch.no_grad()
def rnn_h_means(run, data):
    """Trial-averaged hidden state of one RNN run, over all non-padding rows and over session-1 blocks only.

    Args:
        run (Path): RNN run directory.
        data (Path): processed data directory of the pool (xin_train.npy (participant, block, trial, 5), task_ids_per_block.npy).
    Returns:
        tuple: (participant, hidden) float32 averages over all rows and over session-1 rows.
    """
    tid = np.load(data / "task_ids_per_block.npy"); xin = torch.from_numpy(np.load(data / "xin_train.npy")).float()
    h = load_run(run, "rnn", task_ids=torch.from_numpy(tid).long())(xin)[2].numpy(); N, Bk, T, H = h.shape
    valid = xin[..., 0].numpy() != -100.0; hf = h.reshape(N, Bk * T, H); out = []
    for v in (valid, valid & s1_blocks(tid)[None, :, None]):
        v, hav = v.reshape(N, -1), np.zeros((N, H), np.float32)
        for i in range(N):   # per participant: float32 mean over its rows, the summation order of the published caches
            if v[i].any(): hav[i] = hf[i, v[i]].mean(0)
        out.append(hav)
    return tuple(out)

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--subsets", nargs="+", default=SUBSETS); ap.add_argument("--data", default=str(PROC))
    ap.add_argument("--out", default=str(REP)); a = ap.parse_args(argv); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for sub in a.subsets:
        np.save(out / f"{sub}_diva_z.npy", np.stack([np.load(pool_dir(sub, "diva") / f"seed_{s}" / "step1_z_lookup.npy") for s in SEEDS]))
        h = [rnn_h_means(pool_dir(sub, "rnn") / f"seed_{s}", Path(a.data) / f"sub_{sub}_full") for s in SEEDS]
        np.save(out / f"{sub}_rnn_h_all.npy", np.stack([x[0] for x in h])); np.save(out / f"{sub}_rnn_h_s1.npy", np.stack([x[1] for x in h]))

if __name__ == "__main__":
    main()
