"""Raw-data loaders and builders of the processed arrays (experiments/<dataset>/prepare_data.py writes them to data/processed/)."""
from pathlib import Path

import numpy as np

__all__ = ["save"]


def save(directory, files):
    """Write {name: array | DataFrame} into `directory` as name.npy / name.csv (DataFrames without index)."""
    d = Path(directory); d.mkdir(parents=True, exist_ok=True)
    for name, x in files.items():
        if isinstance(x, np.ndarray): np.save(d / f"{name}.npy", x)
        else: x.to_csv(d / f"{name}.csv", index=False)
