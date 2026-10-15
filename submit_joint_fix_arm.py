"""Joint 3-task IDRNN arm WITH the 2026-09-05 make_model fix (continuous encoder + per-block
decoder reset now actually applied in step 2). Same harmonized ELBO winners as the published
joint arm (winners_pooled/t012uw_elbo), uniform block weighting, 15 seeds x 3 folds.
Vanilla is unaffected by the bug -> reuse runs_pooled/t012uw/vanilla in the evals.
Outputs: runs_pooled/t012uw_fix/{idrnn, marginal_nll}; final_plots/thalmann_z3_t012uw_fix_pooled/."""
import json, os, subprocess, sys
sys.path.insert(0, ".")
from pooled_nested_nll import REGISTRY, DGP, FINAL_SEEDS, _sbatch, _build_run_q_model_cmd
TAG = "t012uw_fix"; JOBS = f"runs_pooled/{TAG}_retrain_jobs.json"
def finished(rd):
    p = os.path.join(rd, "config.json"); return os.path.exists(p) and "cv_selected_epoch" in json.load(open(p))
jobs = {}
for s in FINAL_SEEDS:
    for f in range(3):
        rd = f"runs_pooled/{TAG}/idrnn/fold{f}/seed_{s}"
        if finished(rd): continue
        hp = json.load(open(f"winners_pooled/t012uw_elbo/idrnn/fold{f}.json"))["winner"]
        run_args = {"seed": s, **REGISTRY[DGP].fixed_flags["idrnn"], "dataset_id": 0, "data_dir": f"data_sub_t012/fold{f}",
                    "block_weight_mode": "uniform", **hp}
        jid = _sbatch(name=f"rt_idr_{TAG}_f{f}_s{s}", log_prefix=f"rt_{TAG}_idrnn_f{f}_s{s}", body=_build_run_q_model_cmd(run_args), env={"HP_RUN_DIR": rd})
        jobs.setdefault(str(f), {})[str(s)] = jid
os.makedirs(f"runs_pooled/{TAG}", exist_ok=True); json.dump(jobs, open(JOBS, "w"), indent=1)
n = sum(len(v) for v in jobs.values()); print(f"submitted {n} joint-fix IDRNN retrains")
CONDA = "source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh && conda activate RNNproject && export WANDB_MODE=offline"
def sb(args): return subprocess.check_output(["sbatch", "--parsable", *args], text=True).strip().split(";")[0]
MARG = f"runs_pooled/{TAG}/marginal_nll"; ev = []
for f in range(3):
    deps = ":".join(jobs[str(f)].values())
    ev.append(sb([f"--job-name=jf_eval_f{f}", "--partition=gpu_p", "--qos=gpu_normal", "--gres=gpu:1", "--constraint=a100_80gb|h100_80gb",
                  "--nice=10000", "--mem=16G", "--cpus-per-task=4", "--time=12:00:00", f"--dependency=afterany:{deps}",
                  f"--output=logs/jf_eval_f{f}_%j.out", f"--wrap=IDRNN_ROOT=runs_pooled/{TAG}/idrnn OUT_DIR={MARG} bash run_t012uw_eval_fold.sh {f}"]))
agg = sb(["--job-name=jf_agg", "--partition=cpu_p", "--qos=cpu_normal", "--time=00:30:00", "--cpus-per-task=2", "--mem=8G",
          f"--dependency=afterany:{':'.join(ev)}", "--output=logs/jf_agg_%j.out",
          f"--wrap={CONDA} && cd {os.getcwd()} && T012_AGG_OUT=final_plots/thalmann_z3_{TAG}_pooled T012_AGG_MARG={MARG} python aggregate_marginal_nll_t012.py"])
json.dump({"retrain": jobs, "eval": ev, "agg": agg}, open(f"runs_pooled/{TAG}_chain_jobs.json", "w"), indent=1)
print("eval jobs", ev, "agg", agg)
