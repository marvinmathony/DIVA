#!/bin/bash
# Autonomous finisher for the population-replication pipeline (datasets 100-109).
# Runs as a SLURM job: waits for stage_c to drain, then chains
# test -> analyze -> cognll -> cognll_merge -> cprnn and writes a summary.
set -uo pipefail
cd /ictstr01/home/hcai/marvin.mathony/RNNsandUncertainty
source /ictstr01/home/hcai/marvin.mathony/tools/apps/mamba/etc/profile.d/conda.sh
conda activate RNNproject
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
LOG=logs/pop_finish_progress.log
note() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

wait_drain() {  # wait_drain <job-name-grep> <label>
  while [ "$(squeue -u $USER -h -o '%j' | grep -c "$1")" -gt 0 ]; do sleep 300; done
  note "drained: $2"
}

note "waiting for stage_c (nc_syn/run_Q) to drain"
wait_drain "nc_syn\|run_Q" "stage_c"

note "runbook: test stage"
bash run_population_replication.sh test >> "$LOG" 2>&1
sleep 60
wait_drain "nc_test_pop" "test stage"

note "runbook: analyze stage (selection-free)"
bash run_population_replication.sh analyze >> "$LOG" 2>&1

note "runbook: cognll stage"
bash run_population_replication.sh cognll >> "$LOG" 2>&1
sleep 60
wait_drain "cognll_pop" "cognll stage"

note "runbook: cognll_merge"
bash run_population_replication.sh cognll_merge >> "$LOG" 2>&1

note "runbook: cprnn"
bash run_population_replication.sh cprnn >> "$LOG" 2>&1

note "building pop-vs-original comparison"
python3 - >> "$LOG" 2>&1 <<'PY'
import json, numpy as np, pandas as pd
from scipy import stats
try:
    from pingouin import bayesfactor_ttest
except Exception:
    bayesfactor_ttest = None
def fmt(bf):
    if bf is None or not np.isfinite(bf): return "nan"
    return f"{bf:.1e}" if bf>=1000 else (f"{bf:.1f}" if bf>=10 else f"{bf:.2f}")
def paired_bf(a,b):
    m=np.isfinite(a)&np.isfinite(b)
    if bayesfactor_ttest is None or m.sum()<3: return float("nan")
    t=stats.ttest_rel(a[m],b[m]).statistic
    return float(bayesfactor_ttest(t, m.sum(), paired=True))
def fold_mean(rec, arch, key):
    vals=[fv[arch][key] for fk,fv in rec['folds'].items() if 'error' not in fv.get(arch,{})]
    return float(np.mean(vals)) if vals else np.nan
def collect(tag, dsets, cp_csv, cog_csv):
    cp=pd.read_csv(cp_csv); cog=pd.read_csv(cog_csv)
    o={"IDRNN":[],"Vanilla":[],"RNN_CP":[],"True":[],"FQ_EM":[],"r2_idr":[],"r2_van":[]}
    for D in dsets:
        rec=json.load(open(f"final_plots/synthetic/{tag}/dataset{D}/nested_cv_summary.json"))
        s=rec["summary"]
        o["IDRNN"].append(s["nll_idrnn_mean"]*200); o["Vanilla"].append(s["nll_vanilla_mean"]*200)
        o["RNN_CP"].append(float(cp[cp["dataset_id"]==D]["nll_summed"].mean()))
        pf=cog[cog["dataset_id"]==D]
        o["True"].append(float(pf[pf["model"]=="True model"]["nll_summed"].mean()))
        o["FQ_EM"].append(float(pf[pf["model"]=="FQ (MAP)"]["nll_summed"].mean()))
        o["r2_idr"].append(fold_mean(rec,"idrnn","decode_r2_mean_across_seeds"))
        o["r2_van"].append(fold_mean(rec,"vanilla","decode_r2_mean_across_seeds"))
    return {k:np.array(v) for k,v in o.items()}
orig=collect("nested_cv_z1_allseeds",[0,1,2,3,5,7,10,12,15,17],"cp_rnn_nll_nestedcv_allseeds.csv","cog_nll_perfold_synthetic.csv")
pop =collect("nested_cv_z1_pop",     list(range(100,110)),      "cp_rnn_nll_nestedcv_pop.csv","cog_nll_perfold_synthetic_pop.csv")
lines=["# Population replication vs original (both selection-free)\n"]
for lab,k in [("IDRNN NLL","IDRNN"),("Vanilla NLL","Vanilla"),("CP-RNN NLL","RNN_CP"),
              ("FQ-EM NLL","FQ_EM"),("True NLL","True"),
              ("IDRNN decode R2","r2_idr"),("Vanilla decode R2","r2_van")]:
    lines.append(f"{lab:18s} orig {np.nanmean(orig[k]):7.3f}±{stats.sem(orig[k],nan_policy='omit'):.3f}   "
                 f"pop {np.nanmean(pop[k]):7.3f}±{stats.sem(pop[k],nan_policy='omit'):.3f}")
lines.append(f"BF Vanilla-vs-IDRNN NLL : orig {fmt(paired_bf(orig['Vanilla'],orig['IDRNN']))}  pop {fmt(paired_bf(pop['Vanilla'],pop['IDRNN']))}")
lines.append(f"BF CP-RNN-vs-IDRNN NLL  : orig {fmt(paired_bf(orig['RNN_CP'],orig['IDRNN']))}  pop {fmt(paired_bf(pop['RNN_CP'],pop['IDRNN']))}")
lines.append(f"BF IDRNN-vs-Vanilla R2  : orig {fmt(paired_bf(orig['r2_idr'],orig['r2_van']))}  pop {fmt(paired_bf(pop['r2_idr'],pop['r2_van']))}")
open("final_plots/synthetic/nested_cv_z1_pop/POP_VS_ORIGINAL.md","w").write("\n".join(lines)+"\n")
print("\n".join(lines))
PY
note "ALL DONE — see final_plots/synthetic/nested_cv_z1_pop/POP_VS_ORIGINAL.md"
