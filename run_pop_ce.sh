#!/bin/bash
# Panels c+e robustness on the independent populations (datasets 100-109).
# Waits for the canonical retrains + popenvdec (which writes the stage_g picks),
# then: extract canonical latents/bundles per dataset -> panel-c stats ->
# submit 10 three-regression rollout jobs -> dependency-gated collector writes
# final_plots/synthetic/nested_cv_z1_pop/POP_CE_ROBUSTNESS.md
set -uo pipefail
cd /ictstr01/home/hcai/marvin.mathony/RNNsandUncertainty
source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh
conda activate RNNproject
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=offline
LOG=logs/pop_ce_progress.log
note() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

note "waiting for canonical retrains + popenvdec to finish"
while [ "$(squeue -u $USER -h -o '%j' | grep -c 'canon_\|popenvdec')" -gt 0 ]; do sleep 300; done
note "dependencies drained"

note "extracting canonical latents + rollout bundles for 100-109 (both archs)"
python extract_canonical_latents.py --dgp synthetic --hypothesis_z 1 \
  --dataset_ids 100 101 102 103 104 105 106 107 108 109 --arch both >> "$LOG" 2>&1

note "submitting 10 three-regression rollout jobs"
SB="--nodes=1 --gres=gpu:1 -p gpu_p --qos gpu_normal --constraint=a100_80gb|h100_80gb --nice=100 --mem=16G --cpus-per-task=4 --time=12:00:00 --open-mode=append --mail-type=FAIL --mail-user=marvin.mathony@helmholtz-munich.de"
ENVS="export WANDB_MODE=offline && source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh && conda activate RNNproject && cd $PWD"
JIDS=""
for D in 100 101 102 103 104 105 106 107 108 109; do
  JID=$(sbatch --parsable $SB --job-name=pop3r_$D --output=logs/pop3r_${D}_%j.out --error=logs/pop3r_${D}_%j.err \
    --wrap="$ENVS && python analyze_synthetic_three_regressions.py --dataset_id $D")
  JIDS="$JIDS:$JID"
done
note "rollout jobs: $JIDS"

sbatch $SB --dependency=afterany${JIDS} --job-name=pop_ce_sum \
  --output=logs/pop_ce_summary_%j.out --error=logs/pop_ce_summary_%j.err \
  --wrap="$ENVS && python collect_pop_ce.py"
note "collector queued with dependency; driver done"
