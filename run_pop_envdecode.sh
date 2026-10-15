#!/bin/bash
# Finisher: canonical retrains (canon_syn_* jobs) -> stage_g seed picks ->
# environment decoding for datasets 100-109 (both seed criteria) -> summary.
set -uo pipefail
cd /ictstr01/home/hcai/marvin.mathony/RNNsandUncertainty
source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh
conda activate RNNproject
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
LOG=logs/pop_envdecode_progress.log
note() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

note "waiting for canonical retrains (canon_) to drain"
while [ "$(squeue -u $USER -h -o '%j' | grep -c 'canon_')" -gt 0 ]; do sleep 300; done
note "canonical retrains drained"

note "stage_g canonical seed picks"
for D in 100 101 102 103 104 105 106 107 108 109; do
  python -m nested_cv.select_canonical --dgp synthetic --arch idrnn   --mode pick --dataset_id $D --hypothesis_z 1 >> "$LOG" 2>&1
  python -m nested_cv.select_canonical --dgp synthetic --arch vanilla --mode pick --dataset_id $D >> "$LOG" 2>&1
done

note "env decoding (legacy spec pick)"
python decode_environment_canonical.py --datasets 100 101 102 103 104 105 106 107 108 109 \
  --out env_decoding_canonical_pop.csv >> "$LOG" 2>&1
note "env decoding (train_loss pick)"
python decode_environment_canonical.py --datasets 100 101 102 103 104 105 106 107 108 109 \
  --idrnn_pick train_loss --out env_decoding_canonical_pop_trainlosspick.csv >> "$LOG" 2>&1

note "summary"
python3 - >> "$LOG" 2>&1 <<'PY'
import pandas as pd, numpy as np
from scipy import stats
try: from pingouin import bayesfactor_ttest
except Exception: bayesfactor_ttest=None
def fmt(bf): return "nan" if bf is None or not np.isfinite(bf) else (f"{bf:.1e}" if bf>=1000 else (f"{bf:.1f}" if bf>=10 else f"{bf:.2f}"))
def panel_d(csv):
    env=pd.read_csv(csv); env=env[env["split"]=="train_data"]
    piv=env.pivot_table(index="dataset_id",columns="model",values="acc_mean")
    a=piv["IDRNN_mu"].values; out=[]
    for k in ["IDRNN_mu","common_process_h","vanilla_h"]:
        out.append(f"{k}={np.nanmean(piv[k]):.3f}±{stats.sem(piv[k].dropna()):.3f}")
    for k in ["common_process_h","vanilla_h"]:
        b=piv[k].values; m=np.isfinite(a)&np.isfinite(b)
        t=stats.ttest_rel(a[m],b[m]).statistic
        bf=float(bayesfactor_ttest(t=abs(t),nx=int(m.sum()),paired=True)) if bayesfactor_ttest else float('nan')
        out.append(f"BF(z vs {k})={fmt(bf)}")
    return "  ".join(out)
lines=["# Env decoding: population replication vs original\n"]
lines.append("original (spec pick): "+panel_d("env_decoding_canonical.csv"))
lines.append("pop (spec pick)     : "+panel_d("env_decoding_canonical_pop.csv"))
lines.append("pop (train_loss)    : "+panel_d("env_decoding_canonical_pop_trainlosspick.csv"))
open("final_plots/synthetic/nested_cv_z1_pop/ENV_DECODING_POP.md","w").write("\n".join(lines)+"\n")
print("\n".join(lines))
PY
note "ALL DONE — final_plots/synthetic/nested_cv_z1_pop/ENV_DECODING_POP.md"
