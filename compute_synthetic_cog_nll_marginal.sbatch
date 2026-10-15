#!/bin/bash
#SBATCH --job-name=cog_marg
#SBATCH --output=logs/cog_marg_%A_%a.out
#SBATCH --error=logs/cog_marg_%A_%a.err
#SBATCH --open-mode=append
#SBATCH --time=06:00:00
#SBATCH --mem=8G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH -p cpu_p
#SBATCH --qos cpu_normal
#SBATCH --nice=10000
#SBATCH --array=0-59

#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=marvin.mathony@helmholtz-munich.de

# Synthetic cog-model NLL, HUMAN-PIPELINE CONVENTION (panel-a compatibility fix):
# hierarchical EM (alpha AND beta individual, Gaussian prior, Laplace) on each
# nested-CV fold's train subjects; test NLL = 500-sample MC MARGINAL likelihood
# under the train prior (thalmann/dezfouli convention) — replaces the legacy
# MAP-plug-in evaluation of compute_synthetic_cog_nll_perfold.py.
# 60 array tasks = 20 datasets (10 original + 10 population) x 3 folds; each
# writes only its own part file under cog_nll_marg_parts/ (existing parts are
# skipped). After the array finishes, merge with:
#   python compute_synthetic_cog_nll_marginal.py --merge

set -euo pipefail
mkdir -p logs

source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh
conda activate RNNproject

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

DATASETS=(0 1 2 3 5 7 10 12 15 17 100 101 102 103 104 105 106 107 108 109)
D=${DATASETS[$((SLURM_ARRAY_TASK_ID / 3))]}
F=$((SLURM_ARRAY_TASK_ID % 3))

echo "array task ${SLURM_ARRAY_TASK_ID}: dataset ${D} fold ${F}"
python -u compute_synthetic_cog_nll_marginal.py --dataset_id "${D}" --fold "${F}"
