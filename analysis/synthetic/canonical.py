"""Posterior mean of the canonical full-cohort DIVA on its 200 training agents (Fig. 2c) -> results/synthetic/canonical/canonical_mu_train.csv.

mu = IDRNN posterior mean after the agent's last trial (return_per_timestep=False), d_z = 1. The canonical model of dataset D is read from
<models>/dataset{D}/diva (default models/synthetic: the published models; pass another root, e.g. a retrained pool's picks, to swap them).
Columns: dataset, seed (training seed of the model), agent, alpha (true learning rate), mu. Compute: CPU, seconds.

Usage: python analysis/synthetic/canonical.py [--models models/synthetic] [--out results/synthetic/canonical/canonical_mu_train.csv]
"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd, torch

from diva.data.synthetic import DATASETS_POP
from diva.evaluate import load_run
from diva.paths import DATA, MODELS, RESULTS

__all__ = ["canonical_mu"]


@torch.no_grad()
def canonical_mu(model_dir, X):
    """Final posterior mean of a DIVA model.

    Args:
        model_dir (str): DIVA run / model directory.
        X (np.ndarray): inputs (agent, trial, 4).
    Returns:
        np.ndarray: mu (agent, d_z), float32.
    """
    return load_run(model_dir, "diva").encoder(torch.from_numpy(X).float().unsqueeze(1), return_per_timestep=False)[0].numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=str(MODELS / "synthetic")); ap.add_argument("--data", default=str(DATA / "processed"))
    ap.add_argument("--datasets", type=int, nargs="+", default=DATASETS_POP); ap.add_argument("--out", default=str(RESULTS / "synthetic/canonical/canonical_mu_train.csv"))
    a = ap.parse_args(); torch.set_num_threads(1); rows = []
    for D in a.datasets:
        md, dd = Path(a.models) / f"dataset{D}" / "diva", Path(a.data) / f"dataset{D}"
        mu = canonical_mu(md, np.load(dd / "xin_train.npy")).reshape(-1)
        alpha = pd.read_csv(dd / "true_parameter_values.csv", float_precision="round_trip")["alphaP_list"].values[:len(mu)]
        rows.append(pd.DataFrame(dict(dataset=D, seed=json.load(open(md / "config.json"))["seed"], agent=np.arange(len(mu)), alpha=alpha, mu=mu.astype(np.float64))))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); pd.concat(rows, ignore_index=True).to_csv(a.out, index=False)
