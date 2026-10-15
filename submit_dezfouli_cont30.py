"""Extend the continuous-encoder Dezfouli nested-CV pilot (runs_dezfouli_nested_cv_z3_cont, 5 seeds/fold) to the full 30 FINAL_SEEDS:
DIVA whose step-2 encoder runs as ONE sequence over all of a participant's blocks, so z is inferred causally from the entire history
(completed blocks + current block up to t-1) instead of from the current block only. Same per-fold HP winners and fixed flags as the
pilot (submit_dezfouli_fix_arms.py D3). Per-fold causal marginal eval (eval_matched_pair_heldout.py, N=200) is additive in
final_plots/dezfouli_z3_full_cont/marginal_nll; the 30-seed aggregate goes to a NEW dir final_plots/dezfouli_z3_full_cont30/.
Job ids -> runs_pooled/dezfouli_cont30_jobs.json"""
import json, os, subprocess, sys
sys.path.insert(0, "."); from nested_cv.config import REGISTRY, FINAL_SEEDS
CWD = os.getcwd(); CONDA = "export WANDB_MODE=offline && source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh && conda activate RNNproject"
GPU = ["--nodes=1", "--gres=gpu:1", "-p", "gpu_p", "--qos", "gpu_normal", "--constraint=a100_80gb|h100_80gb", "--nice=10000", "--mem=16G", "--cpus-per-task=4"]
def sb(args, wrap): return subprocess.check_output(["sbatch", "--parsable", *args, f"--wrap={CONDA} && cd {CWD} && {wrap}"], text=True).strip().split(";")[0]
def flag(k, v): return f"--{k} {'True' if v is True else 'False' if v is False else v}"
def finished(rd):
    p = f"{rd}/config.json"; return os.path.exists(p) and "cv_selected_epoch" in json.load(open(p))
fixed = REGISTRY["dezfouli"].fixed_flags["idrnn"]; ROOT = "runs_dezfouli_nested_cv_z3_cont"; MARG = "final_plots/dezfouli_z3_full_cont/marginal_nll"
J = {"retrain": {}, "eval": {}, "agg": None}
for f in range(3):
    hp = json.load(open(f"nested_cv_winners/dezfouli_z3/idrnn/fold{f}.json"))["winner"]
    for s in FINAL_SEEDS[:30]:
        rd = f"{ROOT}/fold{f}/seed_{s}"
        if finished(rd): continue
        args = {"seed": s, "fold": f, **fixed, "continuous_encoder": "True", "dataset_id": 0, "run_suffix": "nested_cv_z3_cont", **hp}
        body = f"HP_RUN_DIR={rd} python run_Q_model.py " + " ".join(flag(k, v) for k, v in args.items())
        J["retrain"].setdefault(str(f), {})[str(s)] = sb([f"--job-name=nc_dez_cont_f{f}_s{s}", *GPU, "--time=02:00:00", f"--output=logs/nc_dezfouli_cont_idrnn_f{f}_s{s}_%j.out", f"--error=logs/nc_dezfouli_cont_idrnn_f{f}_s{s}_%j.err"], body)
    deps = ":".join(J["retrain"].get(str(f), {}).values())
    J["eval"][str(f)] = sb([f"--job-name=dz_cont30eval_f{f}", *GPU, "--time=03:00:00", *([f"--dependency=afterany:{deps}"] if deps else []), f"--output=logs/dz_cont30eval_f{f}_%j.out"],
                          f"bash run_dezfouli_eval_fold.sh {f} {ROOT} {MARG}")
J["agg"] = sb(["--job-name=dz_cont30agg", "-p", "cpu_p", "--qos", "cpu_normal", "--time=00:30:00", "--cpus-per-task=2", "--mem=8G", f"--dependency=afterany:{':'.join(J['eval'].values())}", "--output=logs/dz_cont30agg_%j.out"],
              f"python aggregate_dezfouli_marginal.py --marg {MARG} --out final_plots/dezfouli_z3_full_cont30")
os.makedirs("runs_pooled", exist_ok=True); json.dump(J, open("runs_pooled/dezfouli_cont30_jobs.json", "w"), indent=1)
print("retrains:", {f: len(v) for f, v in J["retrain"].items()}, "evals:", J["eval"], "agg:", J["agg"])
