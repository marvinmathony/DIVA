"""Hyper-parameter search spaces, fixed training flags and seed pools, frozen as used for the published models [nested_cv/config.py].

Grids (SI, Table S2): lmbd {0.001, 0.01, 0.05, 0.2}, d_z {1, 2, 3, 5, 8}, H {5, 10, 15}, step-1 epochs {200, 1000, 3000}, step-2 epochs {1000, 3000};
Dezfouli adds step-2.5 epochs {0, 400}; the RNN searches H only. d_z was anchored in every published search (synthetic 1, Dezfouli 3 (the d_z = 8
models reuse the d_z = 3 winners with d_z replaced), multi-task 3), which divides the Optuna budget by 5 (80 -> 16 trials per fold).
"""
from typing import Any, Dict, List, Optional

__all__ = ["FINAL_SEEDS", "N_FOLDS", "DIVA_GRID", "RNN_GRID", "FIXED_FLAGS", "N_TRIALS", "grid", "combo_tag", "cartesian", "path_tag", "trial_budget"]

FINAL_SEEDS = [200, 300, 400, 500, 600, 999, 2021, 2022, 2023, 2024, 2025, 401, 402, 403, 404, 405, 406, 407, 408, 409,
               410, 411, 412, 413, 414, 415, 416, 417, 418, 419]   # synthetic 30; Dezfouli per fold [:10], canonical 30; multi-task [:15] / [:10]
N_FOLDS = 3
DIVA_GRID = {"lmbd": [0.001, 0.01, 0.05, 0.2], "z": [1, 2, 3, 5, 8], "hidden": [5, 10, 15], "step1_epochs": [200, 1000, 3000], "epochs": [1000, 3000]}
RNN_GRID = {"hidden": [5, 10, 15]}
N_TRIALS = {"diva": 80, "rnn": 6}            # Optuna budget per fold before anchoring d_z

FIXED_FLAGS = {   # experiments/train.py flags shared by every trial / final run of a dataset (the original fixed flags; d_z and HPs come on top)
    "synthetic": {"diva": {"latent": True, "same_enc_dec": True}, "rnn": {"latent": False, "epochs": 3000}},
    "dezfouli":  {"diva": {"dgp": "dezfouli", "latent": True, "same_enc_dec": True, "step2_5_lr": 5e-4},
                  "rnn":  {"dgp": "dezfouli", "latent": False, "epochs": 3000}},
    "multitask": {"diva": {"dgp": "multitask", "latent": True, "task_emb_dim": 4, "same_enc_dec": False, "continuous_encoder": True},
                  "rnn":  {"dgp": "multitask", "latent": False, "epochs": 3000, "task_emb_dim": 4}},
}


def grid(dataset, arch, z=None):
    """Search grid of (dataset, arch); z anchors d_z to one value. Key order matters for the pooled random search (itertools.product order)."""
    g = dict(DIVA_GRID if arch == "diva" else RNN_GRID)
    if dataset == "dezfouli" and arch == "diva": g["step2_5_epochs"] = [0, 400]
    if z is not None and "z" in g: g["z"] = [z]
    return g


def cartesian(g):
    """All grid points as dicts, in itertools.product order of the grid's keys."""
    out = [{}]
    for k, vals in g.items(): out = [{**d, k: v} for d in out for v in vals]
    return out


def combo_tag(hp: Dict[str, Any]) -> str:
    """Filesystem tag of an HP combination, keys sorted (e.g. epochs3000_hidden10_lmbd0p2_step1_epochs3000_z1)."""
    f = lambda v: ("T" if v else "F") if isinstance(v, bool) else (("%g" % v).replace(".", "p").replace("-", "m") if isinstance(v, float) else str(v))
    return "_".join(f"{k}{f(hp[k])}" for k in sorted(hp))


def path_tag(z: Optional[int]) -> str: return f"_z{z}" if z is not None else ""


def trial_budget(arch, z=None):
    """Optuna trials per fold: 80 (DIVA; 16 with anchored d_z) and 6 (RNN: 3 combinations, duplicates answered from the study)."""
    if arch == "rnn": return min(N_TRIALS["rnn"], 2 * len(cartesian(RNN_GRID)))
    return max(6, N_TRIALS["diva"] // len(DIVA_GRID["z"])) if z is not None else N_TRIALS["diva"]
