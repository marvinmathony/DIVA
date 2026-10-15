#!/bin/bash
# run_population_replication.sh <stage>
#
# Population-level replication of the synthetic nested-CV pipeline.
# Datasets 100-109 mirror the original 10 (0,1,2,3,5,7,10,12,15,17) but each
# draws an INDEPENDENT alpha population (data_generation.py --param_seed
# 101000+10*ID; alpha ~ U(0.1,0.9), beta=3 fixed, FQ generator, reversals
# every 50 trials). Everything is ADDITIVE: new dirs/files only, nothing
# existing is overwritten.
#
# Already done (2026-07-29): data generation, fold splits, stage_a_optuna
# submission (idrnn z=1 anchored + vanilla, metric cv_val_loss — exact same
# configuration as the original nested_cv_z1 pipeline).
#
# Remaining stages — run each AFTER the previous stage's SLURM jobs finish
# (check: squeue -u $USER | grep -E 'opt_syn|nc_'):
#   bash run_population_replication.sh stage_b     # pick per-fold HP winners (CPU, immediate)
#   bash run_population_replication.sh stage_c     # submit final per-fold runs (30 seeds x 3 folds x 2 archs x 10 ds)
#   bash run_population_replication.sh test        # submit testing_script jobs (after stage_c drains)
#   bash run_population_replication.sh analyze     # per-dataset summaries -> final_plots/synthetic/nested_cv_z1_pop/
#   bash run_population_replication.sh cognll      # submit per-(dataset,fold) cognitive-model NLL jobs
#   bash run_population_replication.sh cognll_merge# merge ONLY ds100-109 parts -> cog_nll_perfold_synthetic_pop.csv
#   bash run_population_replication.sh cprnn       # CP-RNN baseline -> cp_rnn_nll_nestedcv_pop.csv
#
# Outputs (all new, original files untouched):
#   nested_cv_winners/synthetic_z1/dataset10X/            (stage_b)
#   runs_dataset10X_nested_cv_z1/, runs_vanilla_dataset10X_nested_cv/  (stage_c)
#   data_dataset10X/foldF/seed_S/{nested_cv_z1,nested_cv}/ (test)
#   final_plots/synthetic/nested_cv_z1_pop/dataset10X/nested_cv_summary.json (analyze)
#   cog_nll_perfold_parts/ds10X_foldF.csv + cog_nll_perfold_synthetic_pop.csv
#   cp_rnn_nll_nestedcv_pop.csv
#
# NOTE: do NOT run `compute_synthetic_cog_nll_perfold.py --merge` afterwards —
# it would rewrite cog_nll_perfold_synthetic.csv including the new ds100+ parts.
# Use the cognll_merge stage here instead.

set -euo pipefail
cd "$(dirname "$0")"
source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh
conda activate RNNproject
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

DATASETS=(100 101 102 103 104 105 106 107 108 109)
STAGE="${1:-}"

SBATCH_GPU="--nodes=1 --gres=gpu:1 -p gpu_p --qos gpu_normal --constraint=a100_80gb|h100_80gb --nice=10000 --mem=16G --cpus-per-task=4 --time=12:00:00 --open-mode=append --mail-type=FAIL --mail-user=marvin.mathony@helmholtz-munich.de"
SBATCH_CPU="--nodes=1 -p gpu_p --qos gpu_normal --constraint=a100_80gb|h100_80gb --nice=10000 --mem=32G --cpus-per-task=16 --time=06:00:00 --open-mode=append --mail-type=FAIL --mail-user=marvin.mathony@helmholtz-munich.de"
ENVSETUP="export WANDB_MODE=offline && source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh && conda activate RNNproject && cd $PWD"

case "$STAGE" in
  stage_b)
    for D in "${DATASETS[@]}"; do
      python -m nested_cv.select_hp --dgp synthetic --arch idrnn   --dataset_id "$D" --hypothesis_z 1
      python -m nested_cv.select_hp --dgp synthetic --arch vanilla --dataset_id "$D"
    done
    ;;
  stage_c)
    for D in "${DATASETS[@]}"; do
      python -m nested_cv.launch stage_c --dgp synthetic --arch idrnn   --dataset_id "$D" --hypothesis_z 1
      python -m nested_cv.launch stage_c --dgp synthetic --arch vanilla --dataset_id "$D"
    done
    ;;
  test)
    for D in "${DATASETS[@]}"; do
      for F in 0 1 2; do
        sbatch $SBATCH_GPU --job-name="nc_test_pop_i_d${D}_f${F}" \
          --output="logs/nc_test_pop_idrnn_d${D}_f${F}_%j.out" --error="logs/nc_test_pop_idrnn_d${D}_f${F}_%j.err" \
          --wrap="$ENVSETUP && python testing_script.py --latent True --dataset_id $D --fold $F --model_fitting False --run_suffix nested_cv_z1"
        sbatch $SBATCH_GPU --job-name="nc_test_pop_v_d${D}_f${F}" \
          --output="logs/nc_test_pop_vanilla_d${D}_f${F}_%j.out" --error="logs/nc_test_pop_vanilla_d${D}_f${F}_%j.err" \
          --wrap="$ENVSETUP && python testing_script.py --latent False --dataset_id $D --fold $F --model_fitting False --run_suffix nested_cv"
      done
    done
    ;;
  analyze)
    # --seed_select all = selection-free seed averaging (dezfouli/thalmann
    # convention), adopted 2026-07-29 after dropping specificity-based selection.
    python analyze_synthetic_nested_cv.py --dataset_ids "${DATASETS[@]}" \
      --run_suffix nested_cv_z1 --seed_select all --out_tag nested_cv_z1_pop
    ;;
  cognll)
    for D in "${DATASETS[@]}"; do
      for F in 0 1 2; do
        sbatch $SBATCH_CPU --job-name="cognll_pop_d${D}_f${F}" \
          --output="logs/cognll_pop_d${D}_f${F}_%j.out" --error="logs/cognll_pop_d${D}_f${F}_%j.err" \
          --wrap="$ENVSETUP && python compute_synthetic_cog_nll_perfold.py --dataset_id $D --fold $F"
      done
    done
    ;;
  cognll_merge)
    python - <<'PY'
import glob, pandas as pd
parts = sorted(glob.glob("cog_nll_perfold_parts/ds1??_fold*.csv"))
assert parts, "no ds100-109 parts found"
df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
df.to_csv("cog_nll_perfold_synthetic_pop.csv", index=False)
print(f"merged {len(parts)} parts -> cog_nll_perfold_synthetic_pop.csv ({len(df)} rows)")
PY
    ;;
  cprnn)
    python - <<'PY'
import pandas as pd
import compute_cp_rnn_nll_nestedcv as cp
cp.TOP_K = None   # selection-free: average over ALL seeds (dezfouli/thalmann convention)
rows = []
for D in range(100, 110):
    for fold in range(3):
        nll = cp.cp_nll_for_fold(D, fold)   # (N_test,) summed NLL per session, or None
        if nll is None:
            print(f"ds{D} fold{fold}: no top-K seeds — skip"); continue
        for s, v in enumerate(nll):
            rows.append(dict(dataset_id=D, fold=fold, session=s, nll_summed=float(v)))
        print(f"ds{D} fold{fold}: mean summed NLL = {nll.mean():.2f} (N={len(nll)})")
df = pd.DataFrame(rows)
df.to_csv("cp_rnn_nll_nestedcv_pop.csv", index=False)
print(f"-> cp_rnn_nll_nestedcv_pop.csv ({len(df)} rows)")
PY
    ;;
  *)
    sed -n '2,40p' "$0"; exit 1 ;;
esac
