#!/bin/bash
# run_dezfouli_eval_fold.sh <fold> <runs_root> <out_dir> — panel-a estimator (eval_matched_pair_heldout.py:
# marginalized + causal, N=200, writes IDRNN + CP-RNN per-trial NLL) for every seed dir under
# <runs_root>/fold<F>/seed_*; resume-capable; skips unfinished retrains.
set -uo pipefail
F="$1"; ROOT="$2"; OUT_DIR="$3"
cd /ictstr01/home/hcai/marvin.mathony/RNNsandUncertainty
source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh
conda activate RNNproject
export WANDB_MODE=offline
mkdir -p "$OUT_DIR"
for d in $(ls -d $ROOT/fold$F/seed_* 2>/dev/null | sort); do
  S=$(basename $d | sed 's/seed_//'); OUT="$OUT_DIR/fold${F}_seed${S}.csv"
  [ -f "$OUT" ] && continue
  python -c "import json,sys; c=json.load(open('$d/config.json')); sys.exit(0 if 'cv_selected_epoch' in c else 1)" 2>/dev/null || { echo "skip fold$F seed$S: not finished"; continue; }
  python eval_matched_pair_heldout.py --run_dir "$d" --arch idrnn --data data_dezfouli --fold "$F" --out "$OUT" --N 200 || echo "EVAL FAILED fold$F seed$S"
done
echo "fold $F: $(ls $OUT_DIR/fold${F}_seed*.csv 2>/dev/null | wc -l) CSVs"
