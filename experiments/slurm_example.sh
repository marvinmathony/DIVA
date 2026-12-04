#!/bin/bash
# EXAMPLE ONLY - adapt partition / GPU / account names to your cluster. One array task trains one seed of one model.
# Usage: sbatch --array=0-29 experiments/slurm_example.sh <experiments/train.py flags without --seed and --run_dir> -- <run root>
#   e.g. sbatch --array=0-29 experiments/slurm_example.sh --fold 0 --dataset_id 100 --data_dir data/processed/dataset100/fold0 --latent True \
#        --same_enc_dec True --hp_json experiments/synthetic/hyperparameters/per_fold/dataset100/diva/fold0.json -- runs/synthetic/dataset100/heldout_z1/diva/fold0
#SBATCH --job-name=diva
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
SEEDS=(200 300 400 500 600 999 2021 2022 2023 2024 2025 401 402 403 404 405 406 407 408 409 410 411 412 413 414 415 416 417 418 419)
FLAGS=(); while [ "$1" != "--" ]; do FLAGS+=("$1"); shift; done; ROOT=$2
S=${SEEDS[$SLURM_ARRAY_TASK_ID]}
python experiments/train.py --seed "$S" --run_dir "$ROOT/seed_$S" "${FLAGS[@]}"
