"""EXACT dezfouli/thalmann-analogue step-1 decoding for the synthetic datasets.

Per dataset, per canonical seed (full-cohort retrain, all 200 participants):
  IDRNN = step-1 lookup z (200, z_dim) from the seed's own run dir
  RNN   = time-mean hidden state of the SAME-seed canonical vanilla run,
          forwarded on xin_train (200, hidden)
LOO ridge over the FULL cohort; scaler + PCA (RNN dim-matched to z_dim) +
target scaling refit inside every LOO split (leakage-free). Selection-free:
per-seed R2 averaged over all seeds + 30-seed prediction ensemble.

Output: final_plots/synthetic/canonical_step1_decoding_{tag}.csv + summary md.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, ".")
from analyze_synthetic_trainlatents_decoding import loo_ridge_pca
from extract_canonical_latents import _build_vanilla, _vanilla_hidden
from scipy import stats
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
try:
    from pingouin import bayesfactor_ttest
except Exception:
    bayesfactor_ttest = None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_ids", type=int, nargs="+", required=True)
    ap.add_argument("--tag", required=True, help="output tag, e.g. pop / orig")
    args = ap.parse_args()
    rows = []
    for D in args.dataset_ids:
        alpha = pd.read_csv(f"data_dataset{D}/true_parameter_values.csv")["alphaP_list"].to_numpy()
        xin = torch.from_numpy(np.load(f"data_dataset{D}/xin_train.npy")).float()
        idr_preds, van_preds, k_dim = [], [], 1
        # ── IDRNN: step-1 lookup z per canonical seed ──
        for sd in sorted(glob.glob(f"final_plots/synthetic_z1/dataset{D}/canonical/idrnn/runs/seed_*")):
            p = os.path.join(sd, "step1_z_lookup.npy")
            if not os.path.exists(p): continue
            z = np.load(p)
            if z.shape[0] != len(alpha): continue
            k_dim = z.shape[1]
            r, r2, preds = loo_ridge_pca(z, alpha, n_pc=k_dim, return_preds=True)
            idr_preds.append(preds)
            rows.append(dict(dataset_id=D, arch="idrnn",
                             seed=int(os.path.basename(sd).split("_")[1]), r=r, r2=r2))
        # ── RNN: same-pool canonical vanilla seeds, forwarded h ──
        for sd in sorted(glob.glob(f"final_plots/synthetic/dataset{D}/canonical/vanilla/runs/seed_*")):
            cfg_p = os.path.join(sd, "config.json")
            ck_d  = os.path.join(sd, "checkpoints")
            if not (os.path.exists(cfg_p) and os.path.isdir(ck_d)): continue
            cfg = json.load(open(cfg_p))
            eps = sorted(f for f in os.listdir(ck_d) if f.startswith("epoch") and f.endswith(".pt"))
            if not eps: continue
            m = _build_vanilla(cfg)
            m.load_state_dict(torch.load(os.path.join(ck_d, eps[-1]), map_location="cpu"), strict=False)
            m.eval()
            H = _vanilla_hidden(m, xin)
            if H.shape[0] != len(alpha): continue
            r, r2, preds = loo_ridge_pca(H, alpha, n_pc=k_dim, return_preds=True)
            van_preds.append(preds)
            rows.append(dict(dataset_id=D, arch="rnn",
                             seed=int(os.path.basename(sd).split("_")[1]), r=r, r2=r2))
        for arch, plist in [("idrnn", idr_preds), ("rnn", van_preds)]:
            if plist:
                pm = np.mean(np.stack(plist, 0), axis=0)
                rows.append(dict(dataset_id=D, arch=arch, seed=-1,
                                 r=float(pearsonr(alpha, pm)[0]), r2=float(r2_score(alpha, pm))))
        print(f"dataset {D}: idrnn seeds={len(idr_preds)}  rnn seeds={len(van_preds)}", flush=True)
    df = pd.DataFrame(rows)
    out = f"final_plots/synthetic/canonical_step1_decoding_{args.tag}.csv"
    df.to_csv(out, index=False)
    lines = [f"# Canonical full-cohort step-1 decoding ({args.tag}) — dezfouli/thalmann-analogue\n"]
    for name, sub in [("per-seed mean (selection-free)", df[df.seed >= 0]),
                      ("30-seed prediction ensemble", df[df.seed == -1])]:
        s = sub.groupby(["dataset_id", "arch"])["r2"].mean().unstack()
        i, v = s["idrnn"].values, s["rnn"].values
        if bayesfactor_ttest is not None and len(i) >= 3:
            t = stats.ttest_rel(i, v).statistic
            bf = float(bayesfactor_ttest(t, len(i), paired=True))
        else:
            bf = float("nan")
        lines.append(f"{name}: IDRNN R2={np.nanmean(i):.3f}±{stats.sem(i):.3f}  "
                     f"RNN R2={np.nanmean(v):.3f}±{stats.sem(v):.3f}  paired BF10={bf:.2f}  "
                     f"IDRNN wins {int((i > v).sum())}/{len(i)}")
    md = f"final_plots/synthetic/canonical_step1_decoding_{args.tag}.md"
    open(md, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print(f"Saved -> {out} / {md}")

if __name__ == "__main__":
    main()
