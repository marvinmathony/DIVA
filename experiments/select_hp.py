"""Hyper-parameter selection CLI [replaces nested_cv.launch stage_a_optuna / select_hp / select_canonical, apply_per_key_mode.py, pooled_nested_nll.py].

optuna        run one Optuna worker for one (dataset, arch, outer fold): trains each sampled HP set once (seed 42) with experiments/train.py
optuna_winner write the fold's winner JSON from its study
pooled        pooled random search (16 HP sets per fold, multi-task) over data_root/fold{0,1,2}, then the per-fold winner JSONs
canonical     full-cohort HPs from the three per-fold winner JSONs: --rule modal (>= 2/3 folds) or per_key (per-HP mode)
pick          canonical seed among trained full-cohort runs (lowest cv_val_loss, else lowest saved training loss)

The published winners, specs, seed choices and tau* are frozen in experiments/<dataset>/hyperparameters/ (searches are not bit-reproducible:
parallel Optuna workers, and the published searches predate a fix of the inner-CV model factory; see diva/selection/search.py).
"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diva.selection.config import FINAL_SEEDS, N_FOLDS, combo_tag, trial_budget
from diva.selection.search import run_optuna, optuna_winner, pooled_search, pooled_winner
from diva.selection.canonical import modal_hp, per_key_mode, pick_seed

__all__ = ["main"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="mode", required=True)
    o = sp.add_parser("optuna"); w = sp.add_parser("optuna_winner")
    for p in (o, w):
        p.add_argument("--dataset", required=True, choices=["synthetic", "dezfouli", "multitask"]); p.add_argument("--arch", required=True, choices=["diva", "rnn"])
        p.add_argument("--fold", type=int, required=True); p.add_argument("--z", type=int, default=None, help="anchored d_z"); p.add_argument("--study_dir", required=True)
    o.add_argument("--data_dir", required=True); o.add_argument("--runs_root", required=True); o.add_argument("--n_trials", type=int, default=None)
    o.add_argument("--worker", type=int, default=0, help="worker index (TPE seed 100 * worker + fold)")
    w.add_argument("--out", required=True)
    q = sp.add_parser("pooled"); q.add_argument("--arch", required=True, choices=["diva", "rnn"]); q.add_argument("--data_root", required=True)
    q.add_argument("--runs_root", required=True); q.add_argument("--out_dir", required=True); q.add_argument("--block_weight_mode", default="uniform")
    q.add_argument("--z", type=int, default=3); q.add_argument("--backend", default="local", choices=["local", "slurm"])
    c = sp.add_parser("canonical"); c.add_argument("--winners", nargs=N_FOLDS, required=True); c.add_argument("--rule", choices=["modal", "per_key"], required=True)
    c.add_argument("--z", type=int, default=None); c.add_argument("--out", required=True)
    k = sp.add_parser("pick"); k.add_argument("--runs_dir", required=True); k.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dump = lambda d, p: (os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True), json.dump(d, open(p, "w"), indent=2))
    if a.mode == "optuna":
        run_optuna(a.dataset, a.arch, a.fold, a.data_dir, a.study_dir, a.runs_root, a.n_trials or trial_budget(a.arch, a.z), a.z, a.worker)
    elif a.mode == "optuna_winner":
        import optuna
        study = optuna.load_study(study_name=f"{a.dataset}{'_z%d' % a.z if a.z else ''}_{a.arch}_fold{a.fold}", storage=f"sqlite:///{a.study_dir}/{a.arch}_fold{a.fold}.db")
        dump({"dataset": a.dataset, "arch": a.arch, "fold": a.fold, "hypothesis_z": a.z, **optuna_winner(study, a.z)}, a.out)
    elif a.mode == "pooled":
        pooled_search(a.arch, a.data_root, a.runs_root, a.block_weight_mode, a.z, backend=a.backend)
        if a.backend == "local":
            for f in range(N_FOLDS): dump(pooled_winner(a.arch, a.runs_root, f, a.z), f"{a.out_dir}/fold{f}.json")
    elif a.mode == "canonical":
        w = [json.load(open(p)) for p in a.winners]
        hp, why = modal_hp(w) if a.rule == "modal" else per_key_mode(w)
        if a.z is not None and "z" in hp: hp["z"] = a.z
        dump({"hp": hp, "hp_tag": combo_tag(hp), "selection_reason": why, "per_fold_winner_tags": [combo_tag(x["winner"]) for x in w], "seeds": FINAL_SEEDS}, a.out)
    else:
        seed, v, key = pick_seed(a.runs_dir); dump({"selected_seed": seed, "selected_seed_score": v, "score_key": key}, a.out)


if __name__ == "__main__":
    main()
