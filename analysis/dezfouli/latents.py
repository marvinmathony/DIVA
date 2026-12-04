"""Step-1 embedding of the canonical full-cohort DIVA model (Fig. S4): results/dezfouli/latents/diva_step1_z_dz8.csv.

The canonical seed (412, lowest inner-validation loss of the 30 full-cohort d_z = 8 seeds) is read from
experiments/dezfouli/hyperparameters/canonical/diva_choice.json; values are the model's float32 embeddings.
Inputs:  runs/dezfouli/full_z8/diva/seed_412/step1_z_lookup.npy, data/processed/dezfouli_all101_fix/df_train.csv.
Compute: CPU, seconds.
Usage:   python analysis/dezfouli/latents.py [--out results/dezfouli/latents]
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from diva.paths import DATA, RESULTS, ROOT, RUNS

__all__ = ["main"]

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--out", default=str(RESULTS / "dezfouli" / "latents"))
    a = ap.parse_args(argv); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seed = json.load(open(ROOT / "experiments/dezfouli/hyperparameters/canonical/diva_choice.json"))["selected_seed"]
    Z = np.load(RUNS / "dezfouli" / "full_z8" / "diva" / f"seed_{seed}" / "step1_z_lookup.npy")                 # (participant, d_z) float32
    df = pd.read_csv(DATA / "processed" / "dezfouli_all101_fix" / "df_train.csv")
    df.assign(**{f"z{k + 1}": [str(v) for v in Z[:, k]] for k in range(Z.shape[1])}).to_csv(out / "diva_step1_z_dz8.csv", index=False)

if __name__ == "__main__":
    main()
