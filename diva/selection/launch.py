"""Execution of training jobs: build experiments/train.py command lines and run them.

backend='local' (default) runs the commands one after the other in subprocesses. backend='slurm' submits one sbatch job per command; cluster
options (partition, GPU, time, ...) are read from the environment variable DIVA_SBATCH_FLAGS, e.g.
    export DIVA_SBATCH_FLAGS="--partition=gpu --gres=gpu:1 --mem=16G --time=12:00:00"
(the published models were trained on single A100/H100 GPUs, one job per seed). See experiments/slurm_example.sh.
"""
import os, shlex, subprocess, sys
from pathlib import Path

__all__ = ["TRAIN", "train_command", "run_commands"]

TRAIN = Path(__file__).resolve().parents[2] / "experiments" / "train.py"


def train_command(args, data_dir, run_dir):
    """argv of one experiments/train.py run. args: {flag: value} (bools become True/False), data_dir / run_dir: paths."""
    cmd = [sys.executable, str(TRAIN), "--data_dir", str(data_dir), "--run_dir", str(run_dir)]
    for k, v in args.items(): cmd += [f"--{k}", ("True" if v else "False") if isinstance(v, bool) else str(v)]
    return cmd


def run_commands(cmds, backend="local", log_dir=None):
    """Run argv lists locally (sequentially; raises on failure) or submit them with sbatch. Returns the sbatch job ids (slurm) or []."""
    if backend == "local":
        for c in cmds: subprocess.run(c, check=True)
        return []
    flags, ids = shlex.split(os.environ.get("DIVA_SBATCH_FLAGS", "")), []
    for c in cmds:
        out = [f"--output={log_dir}/%j.out"] if log_dir else []
        ids.append(subprocess.check_output(["sbatch", "--parsable", *flags, *out, f"--wrap={shlex.join(c)}"], text=True).strip())
    return ids
