"""Inner-CV hyper-parameter searches and per-fold winners [nested_cv/optuna_search.py, select_hp.py; pooled_nested_nll.py].

Both searches train one model (seed 42) per sampled HP combination with experiments/train.py on the outer fold's training participants, and score
it by cv_val_loss, the inner-CV validation value of the training objective (DIVA: lmbd * G + (1 - lmbd) * NLL at the selected epoch; RNN: NLL).
    Optuna (synthetic, Dezfouli, multi-task 2-task S1 search): TPE (multivariate, group, constant_liar), sampler seed 100 * worker + fold, one
        SQLite study per fold, identical HP sets answered from earlier trials. The published searches ran 16 parallel workers, so their trial order
        is not reproducible; the winners are shipped in experiments/<dataset>/hyperparameters/.
    Pooled random search (multi-task per-task and joint models): 16 grid points drawn with random.Random(1000 + fold) from the d_z-anchored grid
        (the RNN: all 3); deterministic.
The published searches predate a 2026-09-05 fix of the inner-CV model factory (their inner-CV step-2 models used a per-block encoder and a
non-resetting CPRNN); rerunning them with this code gives different scores.
"""
import json, os, random, sys
from pathlib import Path
from diva.selection.config import FIXED_FLAGS, N_FOLDS, cartesian, combo_tag, grid
from diva.selection.launch import train_command, run_commands

__all__ = ["optuna_objective", "run_optuna", "optuna_winner", "pooled_configs", "pooled_search", "pooled_winner"]

TRIAL_SEED = 42


def _read(run_dir, key="cv_val_loss"):
    p = Path(run_dir) / "config.json"
    return json.load(open(p)).get(key) if p.exists() else None


def optuna_objective(dataset, arch, fold, data_dir, runs_root, z=None, extra=None):
    """Optuna objective: sample an HP set from the grid, train it once (seed 42) into runs_root/trial_<n>, return its cv_val_loss."""
    import optuna
    g = grid(dataset, arch, z)
    def objective(trial):
        hp = {k: trial.suggest_categorical(k, v) for k, v in g.items()}
        for prior in trial.study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)):
            if prior.number != trial.number and prior.params == hp: return float(prior.value)
        rd = Path(runs_root) / f"trial_{trial.number}"
        if _read(rd) is None:
            run_commands([train_command({"seed": TRIAL_SEED, "fold": fold, **FIXED_FLAGS[dataset][arch], **(extra or {}), **hp},
                                        data_dir=data_dir, run_dir=rd)])
        v = _read(rd)
        if v is None: raise optuna.TrialPruned(f"trial {trial.number}: no cv_val_loss")
        for k in ("cv_selected_epoch", "cv_val_loss", "cv_val_nll", "step1_specificity"):
            if _read(rd, k) is not None: trial.set_user_attr(k, _read(rd, k))
        return float(v)
    return objective


def run_optuna(dataset, arch, fold, data_dir, study_dir, runs_root, n_trials, z=None, worker=0, extra=None):
    """One search worker: n_trials trials of the fold's study (shared SQLite file; several workers may run concurrently)."""
    import optuna
    os.makedirs(study_dir, exist_ok=True)
    study = optuna.create_study(study_name=f"{dataset}{'_z%d' % z if z else ''}_{arch}_fold{fold}", storage=f"sqlite:///{study_dir}/{arch}_fold{fold}.db",
                                direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=100 * worker + fold, multivariate=True, group=True, constant_liar=True))
    study.optimize(optuna_objective(dataset, arch, fold, data_dir, runs_root, z, extra), n_trials=n_trials, gc_after_trial=True, catch=(Exception,))
    return study


def optuna_winner(study, z=None):
    """Per-fold winner: the completed trial with the lowest cv_val_loss (d_z merged back when anchored)."""
    import optuna
    done = sorted((t for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None), key=lambda t: t.value)
    win = dict(done[0].params)
    if z is not None: win.setdefault("z", z)
    return {"winner": win, "winner_combo_tag": combo_tag(win), "winner_cv_val_loss": float(done[0].value), "winner_trial_number": done[0].number,
            "winner_user_attrs": dict(done[0].user_attrs), "n_trials_completed": len(done)}


N_POOLED = 16


def pooled_configs(arch, fold, z=3, dataset="multitask"):
    """HP sets of the pooled random search: all 3 for the RNN, 16 of the 72-point d_z-anchored DIVA grid drawn with random.Random(1000 + fold)."""
    combos = cartesian(grid(dataset, arch, z))
    return combos if arch == "rnn" or len(combos) <= N_POOLED else random.Random(1000 + fold).sample(combos, N_POOLED)


def pooled_search(arch, data_root, runs_root, block_weight_mode="uniform", z=3, dataset="multitask", backend="local"):
    """Train every pooled-search HP set of every fold (data_root/fold{f}) into runs_root/fold{f}/<combo>."""
    cmds = [train_command({"seed": TRIAL_SEED, **FIXED_FLAGS[dataset][arch], "block_weight_mode": block_weight_mode, **hp},
                          data_dir=f"{data_root}/fold{f}", run_dir=f"{runs_root}/fold{f}/{combo_tag(hp)}")
            for f in range(N_FOLDS) for hp in pooled_configs(arch, f, z, dataset) if _read(f"{runs_root}/fold{f}/{combo_tag(hp)}") is None]
    return run_commands(cmds, backend=backend)


def pooled_winner(arch, runs_root, fold, z=3, dataset="multitask", metric="cv_val_loss"):
    """Per-fold winner of the pooled search: the trained HP set with the lowest metric (published: cv_val_loss)."""
    keys = grid(dataset, arch, z)
    cands = []
    for rd in sorted(Path(runs_root, f"fold{fold}").iterdir()):
        cfg = json.load(open(rd / "config.json")) if (rd / "config.json").exists() else {}
        if metric in cfg: cands.append((float(cfg[metric]), {**{k: cfg[k] for k in keys}, "z": z if arch == "diva" else cfg.get("z", z)}, rd.name))
    best = min(cands, key=lambda c: c[0])
    return {"winner": best[1], metric: best[0], "n_candidates": len(cands), "cfg": best[2]}
