"""Hyper-parameters and seed of the full-cohort ("canonical") models [nested_cv/select_canonical.py, apply_per_key_mode.py].

HPs come from the three per-fold winners only (outer test participants untouched):
    modal_hp      the combination that wins >= 2 of 3 folds (synthetic DIVA and RNN, Dezfouli RNN)
    per_key_mode  per HP the value chosen by most folds, a 1/1/1 split going to the fold with the lowest cv_val_loss (multi-task; the Dezfouli
                  canonical DIVA recipe equals per_key_mode of the d_z = 3 winners with d_z = 8)
pick_seed chooses the seed used for single-model figures among the trained full-cohort seeds: lowest cv_val_loss; for runs without an
inner CV (the shipped synthetic full-cohort models, trained with an earlier version of the code) the lowest training loss among the saved
loss/epoch_*.npy files.
"""
import json, os
from collections import Counter
from pathlib import Path
import numpy as np
from diva.selection.config import combo_tag

__all__ = ["modal_hp", "per_key_mode", "pick_seed"]


def _cv(w):
    for k in ("winner_mean_cv_val_loss", "winner_cv_val_loss", "winner_metric_value", "cv_val_loss"):
        if w.get(k) is not None: return float(w[k])
    return float("inf")


def modal_hp(fold_winners):
    """(hp, reason) of the combination winning at least 2 of the 3 folds, else None (the original then scanned a grid of runs no longer used)."""
    tag, n = Counter(combo_tag(w["winner"]) for w in fold_winners).most_common(1)[0]
    if n < 2: return None
    return next(w["winner"] for w in fold_winners if combo_tag(w["winner"]) == tag), f"mode (wins {n}/{len(fold_winners)} folds)"


def per_key_mode(fold_winners):
    """(hp, reasons): per key the most frequent value across folds; ties -> the value of the tied fold with the lowest cv_val_loss."""
    hps, cvs = [w["winner"] for w in fold_winners], [_cv(w) for w in fold_winners]
    out, why = {}, {}
    for k in sorted(set().union(*hps)):
        cnt = Counter(h.get(k) for h in hps if h.get(k) is not None); top = max(cnt.values()); tied = [v for v, c in cnt.items() if c == top]
        if len(tied) > 1:
            i = min(range(len(hps)), key=lambda j: cvs[j] if hps[j].get(k) in tied else float("inf")); out[k], why[k] = hps[i][k], f"tie->lowest-NLL fold{i}"
        else: out[k], why[k] = tied[0], f"mode {top}/{len(hps)}"
    return out, why


def pick_seed(runs_dir, key="cv_val_loss"):
    """(seed, score, score_key) of the best run in runs_dir/seed_*: lowest `key`, falling back to the minimum saved training loss."""
    scored = []
    for d in sorted(p for p in Path(runs_dir).iterdir() if p.name.startswith("seed_") and (p / "config.json").exists()):
        v, used = json.load(open(d / "config.json")).get(key), key
        if v is None and (d / "loss").is_dir():
            losses = [float(np.load(f)) for f in (d / "loss").glob("epoch_*.npy")]
            if losses: v, used = min(losses), "min_train_loss"
        if v is not None: scored.append((float(v), int(d.name[5:]), used))
    v, seed, used = min(scored, key=lambda s: s[0])
    return seed, v, used
