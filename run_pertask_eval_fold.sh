#!/bin/bash
# run_pertask_eval_fold.sh <task:t0|t1|t2> <fold> — marginalized+causal held-out evals for the
# per-task panel-a arm: 15 seeds of one (task, fold); resume-capable (skips existing CSVs and
# seeds whose retrains have not finished). Horizon subset (t2): first-free-choice mask with
# tid_min=0 because every block of data_sub_t2 is a horizon game.
set -uo pipefail
T="$1"; F="$2"
cd /ictstr01/home/hcai/marvin.mathony/RNNsandUncertainty
source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh
conda activate RNNproject
export WANDB_MODE=offline
OUT_DIR="runs_pooled/$T/marginal_nll"; mkdir -p "$OUT_DIR"
EXTRA=""; [ "$T" = "t2" ] && EXTRA="--horizon_first_free --horizon_tid_min 0"
for S in 200 300 400 500 600 999 2021 2022 2023 2024 2025 401 402 403 404; do
  OUT="$OUT_DIR/fold${F}_seed${S}.csv"
  [ -f "$OUT" ] && continue
  # an interim (first-5-seeds) eval job may be working on this seed: skip unless its marker is stale (>3 h)
  if [ -f "$OUT.inprogress" ] && [ -z "$(find "$OUT.inprogress" -mmin +180 2>/dev/null)" ]; then echo "skip $T fold$F seed$S: in progress elsewhere"; continue; fi
  for A in idrnn vanilla; do
    if ! python -c "import json,sys; c=json.load(open('runs_pooled/$T/$A/fold$F/seed_$S/config.json')); sys.exit(0 if 'cv_selected_epoch' in c else 1)" 2>/dev/null; then
      echo "skip $T fold$F seed$S: $A retrain not finished"; continue 2
    fi
  done
  touch "$OUT.inprogress"
  python eval_marginal_heldout.py --idrnn_dir "runs_pooled/$T/idrnn/fold$F/seed_$S" \
    --vanilla_dir "runs_pooled/$T/vanilla/fold$F/seed_$S" \
    --data "data_sub_$T" --fold "$F" --seed "$S" --out "$OUT" --N 200 $EXTRA || echo "EVAL FAILED $T fold$F seed$S"
  rm -f "$OUT.inprogress"
done
echo "$T fold $F evals done: $(ls $OUT_DIR/fold${F}_seed*.csv 2>/dev/null | wc -l) CSVs"
