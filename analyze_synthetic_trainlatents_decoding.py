"""Panel-b variant: decode alpha from TRAINING-cohort latents (dezfouli/thalmann
convention) with a fully leakage-free LOO pipeline.

Motivation: the published synthetic panel b decodes held-out subjects'
encoder-inferred latents (nested-CV fold test cohorts).  The human datasets
instead decode the training cohort's step-1 lookup embeddings with a
cross-validated readout.  This script runs the synthetic analog:

  IDRNN   = step-1 lookup z of the fold's TRAIN subjects
            (runs_dataset{D}_nested_cv_z1/fold{F}/seed_{S}/step1_z_lookup.npy)
  Vanilla = time-mean hidden state of the SAME train subjects
            (data_dataset{D}/fold{F}/seed_{S}/nested_cv/latents_tensorvanilla_traindata.pt)

Leakage control (per user spec): within EVERY leave-one-out split, the
StandardScaler, the PCA (vanilla dim-matched to the IDRNN z_dim), the target
z-scoring, and the RidgeCV are all fit on the N-1 training subjects only.

Seed handling: selection-free — every available seed, per-seed LOO R2/r, mean
across seeds within fold, mean across folds per dataset (matches the
--seed_select all convention of analyze_synthetic_nested_cv.py).

Output: final_plots/synthetic/trainlatents_decoding/trainlatents_decoding.csv
        (+ per-dataset rows printed).  Purely additive.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

N_FOLDS = 3


def loo_ridge_pca(Z, y, n_pc, return_preds=False):
    """LOO ridge with scaler+PCA+target-scaling fit per split (no leakage)."""
    preds = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.ones(len(y), bool); tr[i] = False
        scaler = StandardScaler().fit(Z[tr])
        Ztr = scaler.transform(Z[tr]); Zte = scaler.transform(Z[[i]])
        k = min(n_pc, Ztr.shape[1], Ztr.shape[0] - 1)
        if k < Ztr.shape[1]:
            pca = PCA(n_components=k).fit(Ztr)
            Ztr, Zte = pca.transform(Ztr), pca.transform(Zte)
        mu_y, sd_y = y[tr].mean(), y[tr].std() + 1e-8
        clf = RidgeCV(alphas=[0.1, 1, 10, 100, 1000])
        clf.fit(Ztr, (y[tr] - mu_y) / sd_y)
        preds[i] = clf.predict(Zte)[0] * sd_y + mu_y
    r = float(pearsonr(y, preds)[0])
    if return_preds:
        return r, float(r2_score(y, preds)), preds
    return r, float(r2_score(y, preds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_ids", type=int, nargs="+",
                    default=[0, 1, 2, 3, 5, 7, 10, 12, 15, 17])
    ap.add_argument("--run_suffix", default="nested_cv_z1")
    ap.add_argument("--out_dir", default="final_plots/synthetic/trainlatents_decoding")
    ap.add_argument("--idrnn_source", choices=["step1", "encoder"], default="step1",
                    help="IDRNN train-latent object: step-1 lookup z (default, "
                         "dezfouli/thalmann analog) or step-2 encoder mu on the "
                         "training subjects (time-mean of _traindata tensor).")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []

    for D in args.dataset_ids:
        for fold in range(N_FOLDS):
            alpha = pd.read_csv(
                f"data_dataset{D}/fold{fold}/true_param_train.csv")["alphaP_list"].to_numpy()

            # ── IDRNN: step-1 lookup z OR encoder traindata mu, every seed ──
            z_dims = []
            idr_preds, van_preds = [], []
            for sd in sorted(glob.glob(
                    f"runs_dataset{D}_{args.run_suffix}/fold{fold}/seed_*")):
                if args.idrnn_source == "step1":
                    p = os.path.join(sd, "step1_z_lookup.npy")
                    if not os.path.exists(p):
                        continue
                    z = np.load(p)
                else:
                    seed_n = os.path.basename(sd).split("_")[1]
                    p = (f"data_dataset{D}/fold{fold}/seed_{seed_n}/"
                         f"{args.run_suffix}/latents_tensorlatentmodel_traindata.pt")
                    if not os.path.exists(p):
                        continue
                    t = torch.load(p, map_location="cpu")
                    t = t.detach().numpy() if hasattr(t, "detach") else np.asarray(t)
                    if t.ndim != 3:
                        continue
                    z = t.mean(axis=1)
                if z.shape[0] != len(alpha):
                    continue
                z_dims.append(z.shape[1])
                r, r2, preds = loo_ridge_pca(z, alpha, n_pc=z.shape[1],
                                             return_preds=True)
                idr_preds.append(preds)
                rows.append(dict(dataset_id=D, fold=fold, arch="idrnn",
                                 seed=int(os.path.basename(sd).split("_")[1]),
                                 r=r, r2=r2))
            match_dim = int(np.median(z_dims)) if z_dims else 1

            # ── Vanilla: time-mean train h, every seed, PCA→z_dim per LOO split ──
            for sd in sorted(glob.glob(
                    f"data_dataset{D}/fold{fold}/seed_*/nested_cv")):
                p = os.path.join(sd, "latents_tensorvanilla_traindata.pt")
                if not os.path.exists(p):
                    continue
                h = torch.load(p, map_location="cpu")
                h = h.detach().numpy() if hasattr(h, "detach") else np.asarray(h)
                if h.ndim != 3 or h.shape[0] != len(alpha):
                    continue
                Z = h.mean(axis=1)
                r, r2, preds = loo_ridge_pca(Z, alpha, n_pc=match_dim,
                                             return_preds=True)
                van_preds.append(preds)
                rows.append(dict(dataset_id=D, fold=fold, arch="vanilla",
                                 seed=int(sd.split("seed_")[1].split("/")[0]),
                                 r=r, r2=r2))
            # Seed-ENSEMBLE score (dezfouli convention): average the 30 seeds'
            # LOO predictions per subject, then score once.
            for arch, plist in [("idrnn", idr_preds), ("vanilla", van_preds)]:
                if plist:
                    pm = np.mean(np.stack(plist, 0), axis=0)
                    rows.append(dict(dataset_id=D, fold=fold, arch=arch, seed=-1,
                                     r=float(pearsonr(alpha, pm)[0]),
                                     r2=float(r2_score(alpha, pm))))
        print(f"dataset {D} done ({len([r for r in rows if r['dataset_id']==D])} rows)")

    df = pd.DataFrame(rows)
    out = os.path.join(args.out_dir, "trainlatents_decoding.csv")
    df.to_csv(out, index=False)
    # dataset-level summary: mean over seeds within fold, then over folds
    summ = (df.groupby(["dataset_id", "arch", "fold"])["r2"].mean()
              .groupby(["dataset_id", "arch"]).mean().unstack())
    print(summ.round(3).to_string())
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
