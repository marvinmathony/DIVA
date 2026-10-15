"""Submit the within-participant-split ("wps") step-1 arm: thalmann t0/t1/t2 (3 seeds), dezfouli (3 seeds), synthetic 5 datasets
(2 seeds) x {idrnn, vanilla}; chained CPU job evaluates + plots. Ids -> runs_pooled/wps_arm_jobs.json."""
import json, os, subprocess, sys
sys.path.insert(0, "."); from nested_cv.launch import _sbatch, _build_run_q_model_cmd
CWD = os.getcwd(); CONDA = "source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh && conda activate RNNproject && export WANDB_MODE=offline"
def finished(rd):
    p = f"{rd}/config.json"; return os.path.exists(p) and "cv_selected_epoch" in json.load(open(p))
TH_I = {"dgp": "thalmann", "latent": "True", "task_emb_dim": 4, "same_enc_dec": "False", "continuous_encoder": "True", "block_weight_mode": "uniform", "lmbd": 0.2, "z": 3, "epochs": 100, "step1_epochs": 3000, "hidden": 10}
TH_V = {"dgp": "thalmann", "latent": "False", "task_emb_dim": 4, "block_weight_mode": "uniform", "epochs": 3000, "hidden": 15, "z": 1}
DZ_I = {"dgp": "dezfouli", "latent": "True", "same_enc_dec": "True", "step2_5_lr": 5e-4, "lmbd": 0.2, "z": 3, "hidden": 10, "epochs": 100, "step1_epochs": 3000, "step2_5_epochs": 0}
DZ_V = {"dgp": "dezfouli", "latent": "False", "epochs": 3000, "hidden": 15, "z": 1}
SY_I = {"latent": "True", "same_enc_dec": "True", "lmbd": 0.2, "z": 1, "hidden": 10, "epochs": 100, "step1_epochs": 3000, "fold": 0}
SY_V = {"latent": "False", "epochs": 3000, "hidden": 15, "z": 1, "fold": 0}
JOBS = []
def sub(name, arch, args, seed, dataset_id=0):
    rd = f"runs_wps/{name}/{arch}/seed_{seed}"
    if finished(rd): return
    run_args = {"seed": seed, **args, "dataset_id": dataset_id, "data_dir": f"data_wps/{name}", "no_inner_cv": "True"}
    JOBS.append(_sbatch(name=f"wps_{arch[:3]}_{name}_s{seed}", log_prefix=f"wps_{name}_{arch}_s{seed}", body=_build_run_q_model_cmd(run_args), env={"HP_RUN_DIR": rd}))
for t in ("thalmann_t0", "thalmann_t1", "thalmann_t2"):
    for s in (200, 300, 400): sub(t, "idrnn", TH_I, s); sub(t, "vanilla", TH_V, s)
for s in (200, 300, 400): sub("dezfouli", "idrnn", DZ_I, s); sub("dezfouli", "vanilla", DZ_V, s)
for d in (0, 2, 5, 10, 17):
    for s in (200, 300): sub(f"synth_d{d}", "idrnn", SY_I, s, dataset_id=d); sub(f"synth_d{d}", "vanilla", SY_V, s, dataset_id=d)
ev = subprocess.check_output(["sbatch", "--parsable", "--job-name=wps_eval_plot", "--partition=cpu_p", "--qos=cpu_normal", "--time=03:00:00", "--cpus-per-task=8", "--mem=32G",
    f"--dependency=afterany:{':'.join(JOBS)}", "--output=logs/wps_eval_plot_%j.out",
    f"--wrap={CONDA} && cd {CWD} && OMP_NUM_THREADS=8 python eval_wps_nll.py && OMP_NUM_THREADS=1 python plot_wps_step1_nll.py"], text=True).strip().split(";")[0]
json.dump({"train": JOBS, "eval_plot": ev}, open("runs_pooled/wps_arm_jobs.json", "w"), indent=1); print(f"submitted {len(JOBS)} training jobs + eval/plot job {ev}")
