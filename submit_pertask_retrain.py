"""Per-task panel-a arm: retrain each single task's per-fold ELBO winners (existing
winners_pooled/t{0,1,2}, uniform block weighting) across the 15 FINAL_SEEDS for IDRNN +
vanilla. Seed-major submission order so early seeds of every (task, fold, arch) finish
first. Records job ids to runs_pooled/pertask_retrain_jobs.json for the eval chain.
A run counts as finished when its config.json carries cv_selected_epoch (config.json is
written at run START, so mere existence is not enough)."""
import json, os, sys
sys.path.insert(0, ".")
from pooled_nested_nll import REGISTRY, DGP, FINAL_SEEDS, RUN_DIR, WIN_DIR, _sbatch, _build_run_q_model_cmd

TASKS = ["t0", "t1", "t2"]; N_FOLDS = 3; JOBS = "runs_pooled/pertask_retrain_jobs.json"

def finished(rd):
    p = os.path.join(rd, "config.json")
    return os.path.exists(p) and "cv_selected_epoch" in json.load(open(p))

dry = "--dry_run" in sys.argv
jobs = json.load(open(JOBS)) if os.path.exists(JOBS) and not dry else {}
n = 0
for s in FINAL_SEEDS:
    for t in TASKS:
        for f in range(N_FOLDS):
            for arch in ("idrnn", "vanilla"):
                rd = RUN_DIR.format(tag=t, arch=arch, f=f, s=s)
                if finished(rd): continue
                hp = json.load(open(os.path.join(WIN_DIR.format(tag=t, arch=arch), f"fold{f}.json")))["winner"]
                run_args = {"seed": s, **REGISTRY[DGP].fixed_flags[arch], "dataset_id": 0,
                            "data_dir": f"data_sub_{t}/fold{f}", "block_weight_mode": "uniform", **hp}
                jid = _sbatch(name=f"rt_{arch[:3]}_{t}_f{f}_s{s}", log_prefix=f"rt_{t}_{arch}_f{f}_s{s}",
                              body=_build_run_q_model_cmd(run_args), env={"HP_RUN_DIR": rd}, dry_run=dry)
                if jid: jobs.setdefault(t, {}).setdefault(str(f), {}).setdefault(arch, {})[str(s)] = jid
                n += 1
if not dry: json.dump(jobs, open(JOBS, "w"), indent=1)
print(f"{'would submit' if dry else 'submitted'} {n} retrain jobs")
