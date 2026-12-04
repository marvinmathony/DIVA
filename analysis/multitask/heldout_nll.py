"""Held-out likelihoods of the multi-task data (Fig. 4a, Fig. S2, Methods tau statement, SI search budget):
results/multitask/heldout_nll/{per_participant_nll_pertask.csv, tau_star.csv, selected_hyperparameters.csv} and
results/multitask/pertask_vs_joint/{per_participant_nll_pertask_untempered.csv, per_participant_nll_joint.csv}.

Per task (t0 two-armed, t1 restless, t2 horizon; horizon scored on the first free choice of each game): DIVA at the posterior temperature
tau* of each outer fold, CPRNN (z = 0) and RNN from the evaluation CSVs of experiments/evaluate.py heldout, averaged over the seeds of a
participant's test fold; cognitive models = total NLL / scored trials of experiments/multitask/fit_cognitive.py. tau* = leave-one-fold-out
minimum of the seed-averaged NLL (diva.evaluate.lofo_tau); for the tasks in --frozen_tau (default t1) tau* is read from
experiments/multitask/hyperparameters/tau_star.csv, because the published restless values came from a 3-seed temperature sweep. The three
tasks are pooled per participant trial-weighted: sum_t NLL_t * n_t / sum_t n_t. The untempered table uses tau = 1. Joint arm: the untempered
evaluation of the jointly trained models (runs/eval/multitask/t012/heldout), cognitive columns pooled the same way (sum of total NLL / sum of scored trials).
CSV inputs are read with the pandas default parser and outputs written with pandas defaults, as in the original aggregation.

Inputs:  runs/eval/multitask/t{0,1,2}/heldout/fold{F}_seed{S}.csv (tau sweeps), runs/eval/multitask/t012/heldout/fold{F}_seed{S}.csv, runs/multitask/cognitive/fold{F}/*.csv,
         experiments/multitask/hyperparameters/{per_task/t{k}/diva/fold{F}.json, tau_star.csv}.
Compute: CPU, seconds.
Usage:   python analysis/multitask/heldout_nll.py [--out results/multitask] [--frozen_tau t1]
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from diva.evaluate import lofo_tau
from diva.paths import ROOT, RESULTS, RUNS

__all__ = ["TASKS", "MODELS", "read_eval", "tau_star", "per_task", "pool", "cognitive", "joint", "selected_hyperparameters", "main"]

TASKS  = ["t0", "t1", "t2"]
MODELS = ["diva", "cprnn", "rnn", "best_hier", "best_cp", "simplified_hier", "simplified_cp"]
HP     = ROOT / "experiments" / "multitask" / "hyperparameters"

def read_eval(task):
    """Evaluation rows of one task (or 't012'), files in sorted name order (the seed averages depend on the summation order)."""
    return pd.concat([pd.read_csv(p) for p in sorted((RUNS / "eval" / "multitask" / task).glob("fold*_seed*.csv"))], ignore_index=True)

def tau_star(evs, frozen):
    """tau* per (task, fold): leave-one-fold-out minimum, or the frozen value for the tasks in `frozen`.

    Returns:
        pd.DataFrame: task, fold, tau, n_seeds.
    """
    fz = pd.read_csv(HP / "tau_star.csv").set_index(["task", "fold"]).tau_star
    lofo = lofo_tau(pd.concat([ev.assign(task=t) for t, ev in evs.items() if t not in frozen]).rename(columns=dict(diva="nll")), ["task"])
    return pd.DataFrame([dict(task=t, fold=f, tau=float(fz[(t, f)]) if t in frozen else lofo[(t, f)], n_seeds=ev[ev.fold == f].seed.nunique())
                         for t, ev in evs.items() for f in sorted(ev.fold.unique())])

def cognitive(task_k, name):
    """Held-out cognitive-model rows of one task, folds concatenated: subid, total_nll, n_valid."""
    return pd.concat([pd.read_csv(RUNS / "multitask" / "cognitive" / f"fold{f}" / f"{name}_t{task_k}.csv")[["subid", "total_nll", "n_valid"]]
                      for f in range(3)], ignore_index=True).set_index("subid")

def per_task(t, ev, tau):
    """Seed-averaged per-participant NLL of one task at the per-fold temperatures `tau` ({fold: tau}), with the cognitive models.

    Returns:
        pd.DataFrame: index subid; columns MODELS and nvalid.
    """
    sel = ev[np.isclose(ev.tau, ev.fold.map(tau))]
    ps = sel.groupby("subid")[["diva", "cprnn", "rnn", "nvalid"]].mean()
    for m in MODELS[3:]: c = cognitive(t[-1], m); ps[m] = (c.total_nll / c.n_valid).reindex(ps.index)
    assert (np.round(ps.nvalid).astype(int) == cognitive(t[-1], "best_hier").n_valid.reindex(ps.index)).all()   # same scored trials
    return ps

def pool(pt):
    """Trial-weighted pooling over the tasks plus the per-task columns (layout of per_participant_nll_pertask.csv)."""
    subs = sorted(set.intersection(*[set(pt[t].index) for t in TASKS])); out = pd.DataFrame(index=pd.Index(subs, name="subid"))
    tot = sum(pt[t].loc[subs, "nvalid"] for t in TASKS)
    for m in MODELS: out[f"nll_{m}"] = sum(pt[t].loc[subs, m] * pt[t].loc[subs, "nvalid"] for t in TASKS) / tot
    for t in TASKS:
        for m in MODELS: out[f"nll_{m}_{t}"] = pt[t].loc[subs, m]
        out[f"nvalid_{t}"] = pt[t].loc[subs, "nvalid"].astype(int)
    out["nvalid_all"] = tot.astype(int)
    return out.reset_index()

def joint(ev):
    """Joint 3-task arm: seed-averaged DIVA / CPRNN / RNN and the pooled cognitive models (layout of per_participant_nll_joint.csv)."""
    out = ev.groupby("subid")[["diva", "cprnn", "rnn"]].mean().rename(columns=lambda m: f"nll_{m}")
    for m in MODELS[3:]:
        c = [cognitive(k, m) for k in range(3)]; out[f"nll_{m}"] = (sum(x.total_nll for x in c) / sum(x.n_valid for x in c)).reindex(out.index)
    return out.reset_index()

def selected_hyperparameters():
    """Per-fold DIVA winners of the per-task searches (experiments/select_hp.py pooled)."""
    rows = []
    for t in TASKS:
        for f in range(3):
            w = json.load(open(HP / "per_task" / t / "diva" / f"fold{f}.json")); c = w["winner"]
            rows.append(dict(task=t, fold=f, lmbd=c["lmbd"], hidden=c["hidden"], step1_epochs=c["step1_epochs"], step2_epochs=c["epochs"], d_z=c["z"],
                             n_candidates=w["n_candidates"]))
    return pd.DataFrame(rows)

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(RESULTS / "multitask")); ap.add_argument("--frozen_tau", nargs="*", default=["t1"])
    a = ap.parse_args(argv); out = Path(a.out); (out / "heldout_nll").mkdir(parents=True, exist_ok=True); (out / "pertask_vs_joint").mkdir(exist_ok=True)
    evs = {t: read_eval(f"{t}/heldout") for t in TASKS}; ts = tau_star(evs, a.frozen_tau)
    tau = {t: dict(zip(g.fold, g.tau)) for t, g in ts.groupby("task")}
    pool({t: per_task(t, evs[t], tau[t]) for t in TASKS}).to_csv(out / "heldout_nll" / "per_participant_nll_pertask.csv", index=False)
    untempered = pool({t: per_task(t, evs[t], {f: 1.0 for f in tau[t]}) for t in TASKS})
    untempered.to_csv(out / "pertask_vs_joint" / "per_participant_nll_pertask_untempered.csv", index=False)
    joint(read_eval("t012/heldout")).to_csv(out / "pertask_vs_joint" / "per_participant_nll_joint.csv", index=False)
    ts.to_csv(out / "heldout_nll" / "tau_star.csv", index=False)
    selected_hyperparameters().to_csv(out / "heldout_nll" / "selected_hyperparameters.csv", index=False)

if __name__ == "__main__":
    main()
