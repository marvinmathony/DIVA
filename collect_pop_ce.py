"""Collect panel-c and panel-e robustness stats across datasets 100-109."""
import numpy as np, pandas as pd, os
from scipy.stats import pearsonr
try:
    from pingouin import bayesfactor_pearson
except Exception:
    bayesfactor_pearson = None
def fmt(bf):
    if bf is None or not np.isfinite(bf): return "nan"
    return f"{bf:.1e}" if bf>=1000 else (f"{bf:.1f}" if bf>=10 else f"{bf:.2f}")
lines = ["# Panels c+e on the 10 independent populations (canonical seed = training objective)\n"]
lines.append("## Panel c: canonical z vs true alpha (train cohort)")
rs = []
for D in range(100, 110):
    p = f"final_plots/synthetic_z1/dataset{D}/canonical/idrnn/latents_train.npy"
    if not os.path.exists(p): lines.append(f"ds{D}: MISSING latents"); continue
    z = np.load(p).reshape(-1)
    a = pd.read_csv(f"data_dataset{D}/true_parameter_values.csv")["alphaP_list"].values[:len(z)]
    r = float(np.corrcoef(a, z)[0, 1])
    bf = float(bayesfactor_pearson(r, len(z))) if bayesfactor_pearson else float("nan")
    rs.append(abs(r))
    lines.append(f"ds{D}: |r|={abs(r):.3f}  BF10={fmt(bf)}  (n={len(z)})")
if rs: lines.append(f"|r| across populations: min={min(rs):.3f} median={np.median(rs):.3f} max={max(rs):.3f}")
lines.append("\n## Panel e: marginalisation ladder (r regret vs alpha, +-bootstrap SD)")
for D in range(100, 110):
    p = f"plots_dataset{D}/step1_three_regressions.npz"
    if not os.path.exists(p): lines.append(f"ds{D}: MISSING npz"); continue
    t = np.load(p); y = t["true_alpha"]
    row = [f"ds{D}:"]
    for lab, k in [("Obs","R1_raw_mean_reward"),("R0","R0_idrnn"),("R2","R2_idrnn"),("R3","R3_idrnn")]:
        x = np.asarray(t[k]); m = np.isfinite(x)&np.isfinite(y)
        r0 = float(pearsonr(x[m], y[m])[0])
        bf = float(bayesfactor_pearson(r0, int(m.sum()))) if bayesfactor_pearson else float("nan")
        row.append(f"{lab}: r={r0:+.3f} BF={fmt(bf)}")
    lines.append("  ".join(row))
out = "final_plots/synthetic/nested_cv_z1_pop/POP_CE_ROBUSTNESS.md"
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
