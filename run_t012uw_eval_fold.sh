#!/bin/bash
# run_t012uw_eval_fold.sh <fold> — marginalized held-out evals (FFC mask) for the
# uniform-weight arm: 15 seeds of one fold; resume-capable (skips existing CSVs).
set -euo pipefail
F="$1"
cd /ictstr01/home/hcai/marvin.mathony/RNNsandUncertainty
source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh
conda activate RNNproject
export WANDB_MODE=offline
# env overrides so the ELBO-pick arm can reuse this script with its own dirs
IDRNN_ROOT="${IDRNN_ROOT:-runs_pooled/t012uw/idrnn}"
OUT_DIR="${OUT_DIR:-runs_pooled/t012uw/marginal_nll}"
mkdir -p "$OUT_DIR"
for S in 200 300 400 401 402 403 404 500 600 999 2021 2022 2023 2024 2025; do
  OUT="$OUT_DIR/fold${F}_seed${S}.csv"
  [ -f "$OUT" ] && continue
  python eval_marginal_heldout.py \
    --idrnn_dir "$IDRNN_ROOT/fold$F/seed_$S" \
    --vanilla_dir "runs_pooled/t012uw/vanilla/fold$F/seed_$S" \
    --data data_sub_t012 --fold "$F" --seed "$S" \
    --out "$OUT" --N 200 --horizon_first_free
done
echo "fold $F evals done"
