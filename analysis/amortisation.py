"""Step-1 embeddings versus step-2 posteriors (Supplementary Fig. S3, Section 3) -> results/{synthetic,dezfouli,multitask}/amortisation/.

Notation: z = step-1 lookup embedding (step1_z_lookup.npy), mu = step-2 posterior mean (IDRNN), h = RNN hidden state averaged over trials.
fid (fidelity) = LOO ridge R^2 of the standardised z predicted from mu, averaged over embedding dimensions.

  synthetic_training  -> synthetic/amortisation/training_agents_alpha_r2.csv (Fig. S3a): per-fold models of datasets 100-109 ("main") and 0-17
      ("further"), every seed, read out on the fold's TRAINING agents: alpha LOO R^2 from z, from mu (time-averaged causal posterior mean of
      experiments/evaluate.py synthetic_fold) and from h projected to 1 PC inside every LOO split; averaged over folds and seeds.
      Inputs RUNS/synthetic/dataset{D}/heldout_z1/diva/fold{F}/seed_*, RUNS/eval/synthetic/dataset{D}/heldout/fold{F}/{diva,rnn}/seed_*. CPU: about 5 min on 8 cores.
  synthetic_pools     -> synthetic/amortisation/{dz,n100,curve}.csv (Fig. S3b/c): full-cohort models trained with the canonical recipe, seeds
      FINAL_SEEDS[:5], read out on their training agents (mu = per-trial posterior mean averaged over trials):
        dz    RUNS/synthetic/dataset{D}/full_z{k}/diva/seed_S, k in {1, 2, 3, 5, 8} (the d_z ablation pools of Fig. S9)
        n100  RUNS/synthetic/dataset{D}/n100_z{k}/diva/seed_S, k in {1, 3}: the same recipe trained on 100 agents drawn with
              numpy default_rng(2026 + D) (pool "n100"), and the N = 200 dz pool scored on the same 100 agents ("n200_same")
        curve the N = 200 dz pool (k in {1, 3}) with mu computed from the first 10, 20, 50, 100, 200 trials only
      CPU: about 4 min on 8 cores.
  human               -> {dezfouli,multitask}/amortisation/{readout_summary,fidelity}.csv (Fig. S3d): the same participants' z and mu of the
      full-cohort models and the RNN h, read out with the main-text procedures and training-set bootstraps (paired across representations):
        dezfouli   z of RUNS/dezfouli/full_z8/diva/seed_S, mu of RUNS/dezfouli/full_z8_packed/diva/seed_S (step 2 retrained with pack_padding on
                   the same step 1), h of RUNS/dezfouli/full/rnn/seed_S; S = FINAL_SEEDS (30); diagnosis macro-AUC of Fig. 3b (balanced
                   multinomial logistic LOO, PCA to d_z = 8 inside every split, seed-averaged class probabilities); B = 1,000 resamples
                   numpy default_rng(2026).integers(0, 101, (B, 101)).
        multitask  z of RUNS/multitask/t012/full_z3_fix/diva/seed_S (step-1 retrain of the full-cohort models), mu of RUNS/multitask/t012/full_z3_packed/
                   diva/seed_S, h (session-1 blocks only) of RUNS/multitask/t012/full/rnn/seed_S; S = FINAL_SEEDS[:10]; trait LOO ridge R^2 of
                   Fig. 4b (PCA to 3, seed-averaged predictions) for the working-memory composite and openness (questionnaire scored WITHOUT
                   reversing the reverse-keyed items, as in the original analysis); session-1 participants with a finite target; B = 500
                   resamples of the training rows, default_rng(SeedSequence(j).spawn(B)), j = 0 openness, 1 working memory.
      CPU: Dezfouli about 13 s, multi-task about 5 s per resample and representation (11 h and 3 h on one core); --B limits the number
      of resamples (the first k resamples are identical to the full run's first k).

Usage: python analysis/amortisation.py synthetic_training | synthetic_pools [--pool dz n100 curve] | human --dataset dezfouli|multitask [--B 1000]
       common options: --runs RUNS --data data/processed --n_jobs 8 --out results
"""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score

from analysis.synthetic.alpha_decoding import ALPHAS, loo_ridge, tmean
from diva.data.multitask import cohort, load_raw, load_traits
from diva.data.synthetic import DATASETS_ORIG, DATASETS_POP
from diva.evaluate import load_run
from diva.paths import DATA, RAW, RESULTS, RUNS
from diva.selection.config import FINAL_SEEDS

__all__ = ["loo_r2", "zhat_loo", "fidelity", "posterior_mean", "training_unit", "pool_unit", "dezfouli_auc", "trait_r2", "summarise"]

SEEDS5, N_CURVE = FINAL_SEEDS[:5], [10, 20, 50, 100, 200]
S1_BLOCKS = np.r_[0:30, 60, 62:142]   # session-1 blocks of the 222-block multi-task layout (two-armed 0-29, restless 60, horizon 62-141)


def loo_r2(X, y, n_pc=None):
    """R^2 = 1 - SSE / SST of the LOO ridge predictions (analysis.synthetic.alpha_decoding.loo_ridge)."""
    yh = loo_ridge(X, y, n_pc); return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))


def zhat_loo(mu, z):
    """Standardised embedding zs (n, d_z) and its LOO ridge prediction from mu (n, d_mu) [amort_synthetic_analysis.zhat_loo]."""
    zs = (z - z.mean(0)) / (z.std(0) + 1e-8); n = len(zs); zh = np.empty_like(zs); idx = np.arange(n)
    for i in range(n):
        tr = idx != i; mx, sx = mu[tr].mean(0), mu[tr].std(0) + 1e-8
        zh[i] = RidgeCV(alphas=ALPHAS).fit((mu[tr] - mx) / sx, zs[tr]).predict((mu[i:i + 1] - mx) / sx)[0]
    return zs, zh


def fidelity(zs, zh): return float(np.mean(1 - ((zs - zh) ** 2).sum(0) / ((zs - zs.mean(0)) ** 2).sum(0)))


@torch.no_grad()
def posterior_mean(run_dir, X, tid=None, per_trial=False):
    """IDRNN posterior mean of a DIVA run: after the last real trial (agent, d_z), or averaged over the per-trial means (per_trial=True).

    Args:
        X (np.ndarray): inputs (P, trial, d) or (P, block, trial, d).
        tid (torch.Tensor, optional): task id per block.
    """
    X = torch.from_numpy(X).float(); X = X.unsqueeze(1) if X.dim() == 3 else X
    mu = load_run(run_dir, "diva", task_ids=tid).encoder(X, return_per_timestep=per_trial)[0]
    return mu.squeeze(1).numpy().mean(1) if per_trial else mu.numpy()


# ---------------------------------------------------------------------------------------------------------------- synthetic
def training_unit(runs, data, cohort_name, D, F):
    """Fig. S3a rows of one dataset and outer fold: alpha R^2 on the training agents for every seed [compute_synthetic_latent_grid.unit]."""
    y = pd.read_csv(Path(data) / f"dataset{D}/fold{F}/true_param_train.csv")["alphaP_list"].to_numpy()   # default parser, as the original
    ev, rows = Path(runs) / "eval" / "synthetic" / f"dataset{D}" / "heldout" / f"fold{F}", []
    for zp in sorted((Path(runs) / "synthetic" / f"dataset{D}" / "heldout_z1" / "diva" / f"fold{F}").glob("seed_*/step1_z_lookup.npy")):
        S = zp.parent.name; need = [ev / "diva" / S / "latents_tensorlatentmodel_traindata.pt", ev / "rnn" / S / "latents_tensorvanilla_traindata.pt"]
        if not all(p.exists() for p in need): continue
        z1 = np.load(zp); mu_tr, h_tr = (tmean(p) for p in need)
        for k, v in (("step1_z", loo_r2(z1, y)), ("step2_mu", loo_r2(mu_tr, y)), ("RNN_h_1PC", loo_r2(h_tr, y, n_pc=1))):
            rows.append(dict(cohort=cohort_name, dataset=D, fold=F, seed=int(S[5:]), variant=k, r2=v))
    return rows


def pool_unit(runs, data, pool, D):
    """Fig. S3b/c rows of one dataset [amort_synthetic_analysis.unit_dz / unit_n100 / unit_curve]: r2_z, r2_mu, fid per (d_z, seed[, trials])."""
    dd = Path(data) / f"dataset{D}"; X = np.load(dd / "xin_train.npy"); alpha = pd.read_csv(dd / "true_parameter_values.csv")["alphaP_list"].values
    run = lambda tag, k, s: Path(runs) / "synthetic" / f"dataset{D}" / f"{tag}_z{k}" / "diva" / f"seed_{s}"

    def score(rd, x, y, rows=None):
        z = np.load(rd / "step1_z_lookup.npy"); z = z if rows is None else z[rows]; mu = posterior_mean(rd, x, per_trial=True)
        return dict(n=len(y), r2_z=loo_r2(z, y), r2_mu=loo_r2(mu, y), fid=fidelity(*zhat_loo(mu, z)))
    if pool == "dz":
        return [dict(pool="dz", d_z=k, dataset=D, seed=s, **score(run("full", k, s), X, alpha)) for k in (1, 2, 3, 5, 8) for s in SEEDS5]
    if pool == "n100":
        sel = np.sort(np.random.default_rng(2026 + D).choice(200, 100, replace=False))
        return [dict(pool=p, d_z=k, dataset=D, seed=s, **score(run(tag, k, s), X[sel], alpha[sel], rows))
                for k in (1, 3) for s in SEEDS5 for p, tag, rows in (("n100", "n100", None), ("n200_same", "full", sel))]
    return [dict(pool=f"t200_on{N}", n_trials=N, d_z=k, dataset=D, seed=s, **score(run("full", k, s), X[:, :N], alpha)) for N in N_CURVE for k in (1, 3) for s in SEEDS5]


# ---------------------------------------------------------------------------------------------------------------- human
def dezfouli_auc(R, y, boot, k=8):
    """Macro one-vs-rest AUC of the Fig. 3b diagnosis read-out on one training-set resample [z_ablation_dezfouli.replicate].

    Args:
        R (np.ndarray): representation (seed, participant, dim).
        y (np.ndarray): diagnosis 0/1/2 (participant,).
        boot (np.ndarray): resampled participant indices (participant,); participant i is predicted from the resample without i.
    """
    S, n, D = R.shape; P = np.zeros((n, 3))
    for i in range(n):
        tr = boot[boot != i]; preds = np.zeros((S, 3))
        for s in range(S):
            Xtr, Xte = R[s, tr], R[s, i:i + 1]
            if D > k: p = PCA(n_components=k).fit(Xtr); Ztr, Zte = p.transform(Xtr), p.transform(Xte)
            else: m = Xtr.mean(0, keepdims=True); Ztr, Zte = Xtr - m, Xte - m
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Ztr, y[tr]); pr = clf.predict_proba(Zte)[0]
            for j, c in enumerate(clf.classes_): preds[s, int(c)] = pr[j]
        P[i] = preds.mean(0)
    return float(np.mean([roc_auc_score((y == c).astype(int), P[:, c]) for c in range(3)]))


def _loo_yhat(Z, y, T=None, k=3):
    """LOO ridge predictions of a trait, on the n - 1 other rows (T=None) or on the bootstrap rows T[i] [compute_s1extract_panel.loo_yhat]."""
    n = len(y); yhat = np.empty(n); idx = np.arange(n); alphas = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
    for i in range(n):
        tr = idx[idx != i] if T is None else T[i]; Ztr, ytr, zte = Z[tr], y[tr], Z[i]
        if Ztr.shape[1] > k: p = PCA(n_components=k).fit(Ztr); Ztr = p.transform(Ztr); zte = p.transform(zte[None])[0]
        mz, sz = Ztr.mean(0), Ztr.std(0) + 1e-8; my, sy = ytr.mean(), ytr.std() + 1e-8
        yhat[i] = RidgeCV(alphas=alphas).fit((Ztr - mz) / sz, (ytr - my) / sy).predict(((zte - mz) / sz)[None])[0] * sy + my
    return yhat


def trait_r2(R, y, ss=None):
    """R^2 of the seed-averaged LOO trait prediction; with a SeedSequence, on one training-row resample T (n, n - 1) [compute_s1extract_panel.draw_T]."""
    T = None
    if ss is not None: n = len(y); raw = np.random.default_rng(ss).integers(0, n - 1, size=(n, n - 1)); T = raw + (raw >= np.arange(n)[:, None])
    yh = np.mean([_loo_yhat(Z, y, T) for Z in R], axis=0); return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)


def summarise(boot, point, target):
    """One row per representation and per paired contrast (bootstrap mean, s.d., 95 % percentile interval, P(difference > 0))."""
    q = lambda x: np.nanpercentile(x, [2.5, 97.5]); rows = []
    for k, x in boot.items():
        rows.append(dict(target=target, kind="rep", name=k, point=point[k], mean=np.nanmean(x), sd=np.nanstd(x, ddof=1), lo=q(x)[0], hi=q(x)[1], p_gt=np.nan))
    for a, b in (("z_step1", "mu_step2"), ("z_step1", "h_rnn"), ("mu_step2", "h_rnn")):
        d = boot[a] - boot[b]; rows.append(dict(target=target, kind="pair", name=f"{a} - {b}", point=point[a] - point[b], mean=np.nanmean(d), sd=np.nanstd(d, ddof=1),
                                                lo=q(d)[0], hi=q(d)[1], p_gt=np.nanmean(d > 0)))
    return rows


@torch.no_grad()
def mean_hidden(run_dir, X, tid=None, blocks=None):
    """RNN hidden state averaged over a participant's real trials (optionally of some blocks only): (P, hid) float32."""
    h = load_run(run_dir, "rnn", task_ids=tid)(torch.from_numpy(X).float())[2].numpy(); P, B, T, H = h.shape
    valid = X[..., 0] != -100.0
    if blocks is not None: valid = valid & np.isin(np.arange(B), blocks)[None, :, None]
    hf, vf = h.reshape(P, B * T, H), valid.reshape(P, -1); out = np.zeros((P, H), np.float32)
    for i in range(P):
        if vf[i].any(): out[i] = hf[i, vf[i]].mean(0)
    return out


def representations(dataset, runs, data, data_multitask):
    """z, mu, h stacks (seed, participant, dim) of the human full-cohort models and the participants' targets."""
    R = Path(runs)
    if dataset == "dezfouli":
        d = Path(data) / "dezfouli_all101_fix"; X = np.load(d / "xin_train.npy"); seeds = sorted(f"seed_{s}" for s in FINAL_SEEDS)   # string order, as published
        reps = dict(z_step1=np.stack([np.load(R / "dezfouli" / "full_z8" / "diva" / s / "step1_z_lookup.npy") for s in seeds]),
                    mu_step2=np.stack([posterior_mean(R / "dezfouli" / "full_z8_packed" / "diva" / s, X) for s in seeds]),
                    h_rnn=np.stack([mean_hidden(R / "dezfouli" / "full" / "rnn" / s, X) for s in seeds]))
        diag = pd.read_csv(d / "df_train.csv")["diag"].astype(str).values
        return reps, {"diagnosis_macroAUC": np.array([["Healthy", "Depression", "Bipolar"].index(x) for x in diag])}
    d, df = Path(data_multitask) / "sub_t012_full", Path(data_multitask) / "sub_t012_full_fixpad"; seeds = FINAL_SEEDS[:10]
    tid, tidf = (torch.from_numpy(np.load(p / "task_ids_per_block.npy")).long() for p in (d, df))
    reps = dict(z_step1=np.stack([np.load(R / "multitask" / "t012" / "full_z3_fix" / "diva" / f"seed_{s}" / "step1_z_lookup.npy") for s in seeds]),
                mu_step2=np.stack([posterior_mean(R / "multitask" / "t012" / "full_z3_packed" / "diva" / f"seed_{s}", np.load(df / "xin_train.npy"), tidf) for s in seeds]),
                h_rnn=np.stack([mean_hidden(R / "multitask" / "t012" / "full" / "rnn" / f"seed_{s}", np.load(d / "xin_train.npy"), tid, S1_BLOCKS) for s in seeds]))
    raw = load_raw(); coh = cohort(raw); sub = coh.subid.values; q = [pd.read_csv(RAW / f"finalQuestionnaireDataSession{s}.csv").set_index("ID").reindex(sub) for s in (1, 2)]
    openness = pd.concat([x[[f"BIG_5_{i}" for i in range(6)]].mean(axis=1) for x in q], axis=1).mean(axis=1).values   # reverse-keyed items not reversed
    has_s1 = coh.has_s1.values == 1
    return reps, {"BIG5_open_R2": (openness, has_s1), "WM_composite_R2": (load_traits(sub)["WM_composite"].values, has_s1)}


def human(dataset, runs, data, data_multitask, B, n_jobs):
    """Read-out summary and fidelity table of one human dataset."""
    reps, targets = representations(dataset, runs, data, data_multitask)
    out = [zhat_loo(m, z) for z, m in zip(reps["z_step1"], reps["mu_step2"])]; tot = lambda a: float(np.sqrt(((a - a.mean(0)) ** 2).sum(1).mean()))
    fid = pd.DataFrame(dict(seed=np.arange(len(out)), fid=[fidelity(a, b) for a, b in out], sd_ratio=[tot(m) / tot(z) for z, m in zip(reps["z_step1"], reps["mu_step2"])]))
    rows = []
    if dataset == "dezfouli":
        y = targets["diagnosis_macroAUC"]; n = len(y); idx = np.random.default_rng(2026).integers(0, n, size=(1000, n))[:B]
        point = {k: dezfouli_auc(R, y, np.arange(n)) for k, R in reps.items()}
        res = Parallel(n_jobs=n_jobs)(delayed(lambda b: {k: dezfouli_auc(R, y, b) for k, R in reps.items()})(b) for b in idx)
        rows += summarise({k: np.array([r[k] for r in res]) for k in reps}, point, "diagnosis_macroAUC")
    else:
        for j, (key, (y, has_s1)) in enumerate(targets.items()):
            sel = has_s1 & np.isfinite(y); y = y[sel]; rs = {k: R[:, sel] for k, R in reps.items()}
            point = {k: trait_r2(R, y) for k, R in rs.items()}
            res = Parallel(n_jobs=n_jobs)(delayed(lambda ss: {k: trait_r2(R, y, ss) for k, R in rs.items()})(ss) for ss in np.random.SeedSequence(j).spawn(500)[:B])
            rows += summarise({k: np.array([r[k] for r in res]) for k in rs}, point, key)
    return pd.DataFrame(rows), fid


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("synthetic_training"); p = sp.add_parser("synthetic_pools"); p.add_argument("--pool", nargs="+", default=["dz", "n100", "curve"])
    h = sp.add_parser("human"); h.add_argument("--dataset", choices=["dezfouli", "multitask"], required=True); h.add_argument("--B", type=int, default=None)
    for q in sp.choices.values():
        q.add_argument("--runs", default=str(RUNS)); q.add_argument("--data", default=str(DATA / "processed")); q.add_argument("--out", default=str(RESULTS))
        q.add_argument("--data_multitask", default=str(DATA / "processed" / "multitask"))
        q.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    a = ap.parse_args(); torch.set_num_threads(1); O = Path(a.out)
    if a.cmd == "synthetic_training":
        units = [(c, D, F) for c, ds in (("further", DATASETS_ORIG), ("main", DATASETS_POP)) for D in ds for F in range(3)]   # the original's order
        raw = pd.DataFrame(sum(Parallel(n_jobs=a.n_jobs)(delayed(training_unit)(a.runs, a.data, *u) for u in units), []))
        (O / "synthetic/amortisation").mkdir(parents=True, exist_ok=True)
        raw.groupby(["cohort", "dataset", "variant"], sort=False).r2.mean().reset_index().to_csv(O / "synthetic/amortisation/training_agents_alpha_r2.csv", index=False)
    elif a.cmd == "synthetic_pools":
        (O / "synthetic/amortisation").mkdir(parents=True, exist_ok=True)
        for pool in a.pool: pd.DataFrame(sum(Parallel(n_jobs=a.n_jobs)(delayed(pool_unit)(a.runs, a.data, pool, D) for D in DATASETS_POP), [])).to_csv(
            O / f"synthetic/amortisation/{pool}.csv", index=False)
    else:
        summ, fid = human(a.dataset, a.runs, a.data, a.data_multitask, a.B or (1000 if a.dataset == "dezfouli" else 500), a.n_jobs)
        (O / a.dataset / "amortisation").mkdir(parents=True, exist_ok=True)
        summ.to_csv(O / a.dataset / "amortisation" / "readout_summary.csv", index=False); fid.to_csv(O / a.dataset / "amortisation" / "fidelity.csv", index=False)
