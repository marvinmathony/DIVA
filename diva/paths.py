"""Repository-relative locations. Every script resolves paths through these constants, so it can be run from any working directory."""
import os
from pathlib import Path

__all__ = ["ROOT", "DATA", "RAW", "RESULTS", "MODELS", "FIGURES", "TABLES", "RUNS"]

ROOT    = Path(__file__).resolve().parents[1]
DATA    = ROOT / "data"                                   # processed arrays (built by experiments/*/prepare_data.py)
RAW     = DATA / "raw"                                    # downloaded source files (data/download.py)
RESULTS = ROOT / "results"                                # derived outputs shipped with the repository
MODELS  = ROOT / "models"                                 # canonical trained models shipped with the repository
FIGURES = ROOT / "figures" / "output"
TABLES  = ROOT / "tables" / "output"
RUNS    = Path(os.environ.get("DIVA_RUNS", ROOT / "runs"))  # training outputs (large, not shipped)
