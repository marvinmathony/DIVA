"""Build runs_pooled_tau/{t}/marginal_nll/fold{f}_seed{s}.csv: the campaign's per-(task,fold,seed) held-out CSVs with the `idrnn`
column replaced by the temperature-calibrated value (final_plots/thalmann_z3_pertask_pooled/temperature/, tau*_f fitted
leave-one-fold-out), cp_rnn / vanilla / nvalid unchanged. Folds with tau* = 1 are copied verbatim. Then aggregate with
PT_AGG_RUNS=runs_pooled_tau PT_AGG_OUT=final_plots/thalmann_z3_pertask_pooled_tau python aggregate_marginal_nll_pertask.py"""
import glob, os, numpy as np, pandas as pd
TAU = {("t0",0):0.7, ("t0",1):0.5, ("t0",2):0.7, ("t1",0):0.7, ("t1",1):1.0, ("t1",2):0.7, ("t2",0):0.5, ("t2",1):0.7, ("t2",2):0.7}
T = "final_plots/thalmann_z3_pertask_pooled/temperature"; n_ok = n_copy = 0
for (t, f), tau in TAU.items():
    os.makedirs(f"runs_pooled_tau/{t}/marginal_nll", exist_ok=True)
    for p in sorted(glob.glob(f"runs_pooled/{t}/marginal_nll/fold{f}_seed*.csv")):
        d = pd.read_csv(p); s = int(d.seed.iloc[0]); out = f"runs_pooled_tau/{t}/marginal_nll/{os.path.basename(p)}"
        if tau == 1.0: d.to_csv(out, index=False); n_copy += 1; continue
        tp = f"{T}/{t}_fold{f}_seed{s}.csv"
        if not os.path.exists(tp): raise SystemExit(f"missing calibrated eval {tp}")
        cal = pd.read_csv(tp); cal = cal[np.isclose(cal.tau, tau)].set_index("subid").nll
        assert len(cal) == len(d) and set(cal.index) == set(d.subid), (t, f, s)
        d["idrnn"] = d.subid.map(cal).values; d.to_csv(out, index=False); n_ok += 1
print(f"wrote {n_ok} calibrated + {n_copy} copied CSVs under runs_pooled_tau/")
