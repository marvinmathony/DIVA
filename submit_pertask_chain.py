"""Submit the per-task panel-a eval + aggregation chain: one GPU eval job per (task, fold)
depending (afterany) on that cell's retrain jobs from runs_pooled/pertask_retrain_jobs.json,
then one CPU aggregation+plot job depending on all evals. Session-independent."""
import json, os, subprocess, sys
jobs = json.load(open("runs_pooled/pertask_retrain_jobs.json"))
CWD = os.getcwd(); CONDA = "source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh && conda activate RNNproject && export WANDB_MODE=offline"
def sb(args):
    out = subprocess.check_output(["sbatch", "--parsable", *args], text=True).strip(); return out.split(";")[0]
eval_ids = []
for t in ("t0", "t1", "t2"):
    for f in ("0", "1", "2"):
        deps = [j for arch in jobs.get(t, {}).get(f, {}).values() for j in arch.values()]
        dep = [f"--dependency=afterany:{':'.join(deps)}"] if deps else []
        jid = sb([f"--job-name=pt_eval_{t}_f{f}", "--partition=gpu_p", "--qos=gpu_normal", "--gres=gpu:1",
                  "--constraint=a100_80gb|h100_80gb", "--nice=10000", "--mem=16G", "--cpus-per-task=4", "--time=12:00:00",
                  *dep, f"--output=logs/pt_eval_{t}_f{f}_%j.out", f"--wrap=bash run_pertask_eval_fold.sh {t} {f}"])
        eval_ids.append(jid); print(f"eval {t} fold{f}: job {jid} (deps {len(deps)})")
agg = sb(["--job-name=pt_agg", "--partition=cpu_p", "--qos=cpu_normal", "--time=01:00:00", "--cpus-per-task=4", "--mem=16G",
          f"--dependency=afterany:{':'.join(eval_ids)}", "--output=logs/pt_agg_%j.out",
          f"--wrap={CONDA} && cd {CWD} && OMP_NUM_THREADS=1 python aggregate_marginal_nll_pertask.py && OMP_NUM_THREADS=1 python plot_pertask_panel_a.py"])
print(f"aggregation+plot job {agg}")
json.dump({"eval": eval_ids, "agg": agg}, open("runs_pooled/pertask_chain_jobs.json", "w"), indent=1)
