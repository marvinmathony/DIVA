"""Per-fold cognitive-model NLL for the synthetic nested-CV datasets —
HUMAN-PIPELINE CONVENTION (hierarchical EM + MC marginal likelihood).

Replaces the legacy compute_synthetic_cog_nll_perfold.py convention
(alpha-only empirical Bayes; test NLL = plug-in at the posterior MODE fit on
the full test session) with the exact convention of thalmann_cog_model.py /
dezfouli_cog_model.py:

  - EM on fold train subjects: per-subject unconstrained params
    theta = (logit_alpha, log_beta) — BOTH alpha and beta individual —
    Gaussian group prior N(m, v) (diagonal), Laplace posterior per subject,
    prior updated via update_group_prior.
  - Test NLL: Monte-Carlo MARGINAL likelihood under the train prior
    (500 samples, marginal_loglik_mc convention) — never the MAP plug-in,
    so no parameter is ever fit on the trials being scored.
  - CP: single theta jointly ML-fit on train (3 restarts), evaluated on test.
  - True-model NLL from the stored generating probabilities (unchanged).

The Q/FQ likelihood is a faithful port of RL_fittingfunctions2.qlearning_full
for {asymmetric_alpha: False, choice_trace: False}, no context, Q_init = 0:
  p(c=0) = softmax(beta*Q)[0]; per-trial likelihood clipped to [1e-5, 0.99999];
  FQ ("fixed" forgetting) decays BOTH arms by (1 - alpha), then the chosen arm
  is overwritten with pre-decay Q + alpha*(r - pre-decay Q), i.e. forgetting
  effectively hits the unchosen arm only.

All NLLs are SUMMED over each session's trials (matches the panel-a axis;
every synthetic session has 200 valid trials — divide by 200 for the human
figures' per-trial scale).

Writes ONLY new files (legacy results untouched):
  cog_nll_marg_parts/ds{D}_fold{F}.csv
  cog_nll_marg_parts/ds{D}_fold{F}_{q|fq}_em_state.npz
  cog_nll_perfold_synthetic_marginal.csv        (datasets < 100, via --merge)
  cog_nll_perfold_synthetic_marginal_pop.csv    (datasets >= 100, via --merge)
Columns: dataset_id, fold, session, model, nll_summed
Model keys: "Q (CP)", "Q (EM)", "FQ (CP)", "FQ (EM)", "True model".

Usage:
  python compute_synthetic_cog_nll_marginal.py --dataset_id 5 --fold 1   # one pair (SLURM array)
  python compute_synthetic_cog_nll_marginal.py --merge                   # concat parts -> final CSVs
Existing part files are skipped, so reruns/resumes are cheap.
"""
import argparse
import glob
import os

# Cap BLAS threads BEFORE numpy import — the login/notebook nodes kill
# sessions above 200% CPU (see project memory).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

DATASETS_ORIG = [0, 1, 2, 3, 5, 7, 10, 12, 15, 17]
DATASETS_POP  = list(range(100, 110))
DATASETS_ALL  = DATASETS_ORIG + DATASETS_POP
N_FOLDS = 3

PARTS_DIR    = "cog_nll_marg_parts"
OUT_CSV_ORIG = "cog_nll_perfold_synthetic_marginal.csv"
OUT_CSV_POP  = "cog_nll_perfold_synthetic_marginal_pop.csv"

# Same init prior as thalmann_cog_model.py ILLSPEC_SPEC: alpha≈0.5, beta≈1, broad
INIT_M = np.array([0.0, 0.0])
INIT_V = np.array([4.0, 4.0])
PARAM_NAMES = ["logit_alpha", "log_beta"]

MODELS = [("Q", False), ("FQ", True)]   # (name, forgetting)


# ══════════════════════════════════════════════════════════════════════════════
# Q / FQ likelihood (port of qlearning_full), batched over parameter vectors
# and sessions
# ══════════════════════════════════════════════════════════════════════════════
def ll_q_batch(theta, C, R, forgetting):
    """theta: (K, 2) unconstrained [logit_alpha, log_beta];
    C: (S, T) int choices in {-1, 0, 1} (-1 = missed); R: (S, T) float rewards.
    Returns (K, S) log-likelihood summed over trials."""
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    K = theta.shape[0]
    S, T = C.shape
    alpha = 1.0 / (1.0 + np.exp(-np.clip(theta[:, 0], -15, 15)))   # (K,)
    beta  = np.exp(np.clip(theta[:, 1], -10, 10))                  # (K,)
    aF    = alpha if forgetting else np.zeros(K)

    a  = alpha[:, None]        # (K, 1)
    af = aF[:, None]
    b  = beta[:, None]
    Q  = np.zeros((K, S, 2))
    ll = np.zeros((K, S))
    sidx = np.arange(S)

    for t in range(T):
        ct    = C[:, t]                      # (S,)
        valid = ct >= 0
        cs    = np.where(valid, ct, 0)
        d     = b * (Q[:, :, 0] - Q[:, :, 1])                       # (K, S)
        p0    = 1.0 / (1.0 + np.exp(-np.clip(d, -700, 700)))        # P(c=0)
        lik   = np.where(cs[None, :] == 0, p0, 1.0 - p0)
        lik   = np.clip(lik, 1e-5, 0.99999)
        ll   += np.where(valid[None, :], np.log(lik), 0.0)

        if t < T - 1:
            Qc    = Q[:, sidx, cs]                                  # (K, S) pre-decay chosen
            delta = R[:, t][None, :] - Qc
            Qnew  = Q * (1.0 - af[..., None])
            Qnew[:, sidx, cs] = Qc + a * delta
            Q = np.where(valid[None, :, None], Qnew, Q)             # missed: carry forward
    return ll


# ══════════════════════════════════════════════════════════════════════════════
# EM + CP machinery — ported from thalmann_cog_model.py
# ══════════════════════════════════════════════════════════════════════════════
def neg_log_posterior(theta, c_p, r_p, m, v, forgetting):
    ll = ll_q_batch(theta[None, :], c_p, r_p, forgetting)[0, 0]
    log_prior = np.sum(norm.logpdf(theta, loc=m, scale=np.sqrt(v)))
    return -(ll + log_prior)


def hessian_diag(fun, x, eps=1e-4):
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    f0 = fun(x)
    diag = np.zeros(n)
    for j in range(n):
        xp = x.copy(); xp[j] += eps
        xm = x.copy(); xm[j] -= eps
        diag[j] = (fun(xp) - 2 * f0 + fun(xm)) / (eps ** 2)
    return diag


def estimate_individual(m, v, c_p, r_p, forgetting, n_restarts=1, maxiter=200):
    obj = lambda th: neg_log_posterior(th, c_p, r_p, m, v, forgetting)
    res0 = minimize(obj, x0=m.copy(), method="L-BFGS-B",
                    options=dict(maxiter=maxiter, ftol=1e-6))
    best_val, best_x = res0.fun, res0.x.copy()
    for _ in range(n_restarts - 1):
        x0 = m + np.random.randn(len(m)) * np.sqrt(v) * 0.5
        res = minimize(obj, x0=x0, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, ftol=1e-6))
        if res.fun < best_val:
            best_val, best_x = res.fun, res.x.copy()
    H_diag = hessian_diag(obj, best_x)
    var_i  = np.where(H_diag > 1e-6, 1.0 / H_diag, v)
    var_i  = np.clip(var_i, 1e-4, 10.0)
    return best_x, var_i


def update_group_prior(h_all, var_all):
    m = h_all.mean(0)
    v = (h_all ** 2 + var_all).mean(0) - m ** 2
    v = np.clip(v, 1e-4, 10.0)
    return m, v


def run_em(name, C_tr, R_tr, forgetting, n_iter=20, seed=0):
    m = INIT_M.copy()
    v = INIT_V.copy()
    P = C_tr.shape[0]
    h_all   = np.zeros((P, 2))
    var_all = np.zeros((P, 2))
    m_hist, v_hist = [m.copy()], [v.copy()]

    np.random.seed(seed)
    for it in range(n_iter):
        for p in range(P):
            h_all[p], var_all[p] = estimate_individual(
                m, v, C_tr[p:p + 1], R_tr[p:p + 1], forgetting)
        m, v = update_group_prior(h_all, var_all)
        m_hist.append(m.copy()); v_hist.append(v.copy())
        if it % 5 == 0 or it == n_iter - 1:
            print(f"  [{name}] EM iter {it+1:3d}/{n_iter}  "
                  f"m={np.array2string(m, precision=3, suppress_small=True)}  "
                  f"v={np.array2string(v, precision=3, suppress_small=True)}",
                  flush=True)
    return m, v, h_all, var_all, np.array(m_hist), np.array(v_hist)


def marginal_loglik_mc(m, v, c_p, r_p, forgetting, n_samples=500, seed=0):
    rng = np.random.default_rng(seed)
    samples = rng.normal(loc=m, scale=np.sqrt(v), size=(n_samples, len(m)))
    lls = ll_q_batch(samples, c_p, r_p, forgetting)[:, 0]
    return float(np.logaddexp.reduce(lls) - np.log(n_samples))


def fit_cp(name, C_tr, R_tr, forgetting, n_restarts=3, maxiter=500, seed=0):
    """Common-process fit: single theta ML-fit jointly on all training subjects."""
    def neg_joint(th):
        return -ll_q_batch(th[None, :], C_tr, R_tr, forgetting)[0].sum()

    np.random.seed(seed)
    best_val, best_x = np.inf, INIT_M.copy()
    for r in range(n_restarts):
        x0 = (INIT_M if r == 0
              else INIT_M + np.random.randn(2) * np.sqrt(INIT_V) * 0.5)
        res = minimize(neg_joint, x0=x0, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, ftol=1e-6))
        if res.fun < best_val:
            best_val, best_x = res.fun, res.x.copy()
    print(f"  [{name}] CP fit: joint_nll={best_val:.1f}  "
          f"theta={np.array2string(best_x, precision=3, suppress_small=True)}  "
          f"(alpha={1/(1+np.exp(-best_x[0])):.3f}, beta={np.exp(best_x[1]):.3f})",
          flush=True)
    return best_x


def eval_em_on_test(name, m, v, C_te, R_te, forgetting, n_mc_samples=500, seed=0):
    """MAP + Laplace per test subject (diagnostics only) + MC marginal (reported)."""
    P = C_te.shape[0]
    h_te   = np.zeros((P, 2))
    var_te = np.zeros((P, 2))
    ll_map = np.zeros(P)
    ll_mrg = np.zeros(P)
    for p in range(P):
        h_te[p], var_te[p] = estimate_individual(
            m, v, C_te[p:p + 1], R_te[p:p + 1], forgetting,
            n_restarts=3, maxiter=500)
        ll_map[p] = ll_q_batch(h_te[p][None, :], C_te[p:p + 1], R_te[p:p + 1],
                               forgetting)[0, 0]
        ll_mrg[p] = marginal_loglik_mc(m, v, C_te[p:p + 1], R_te[p:p + 1],
                                       forgetting, n_samples=n_mc_samples,
                                       seed=seed + p)
    return h_te, var_te, ll_map, ll_mrg


# ══════════════════════════════════════════════════════════════════════════════
# Data + True-model reference
# ══════════════════════════════════════════════════════════════════════════════
def df_to_arrays(df):
    """Returns (session_ids, C (S,T) int, R (S,T) float), trial-ordered."""
    sess_ids, C_rows, R_rows = [], [], []
    for session, grp in df.groupby("session"):
        grp = grp.sort_values("trial")
        sess_ids.append(session)
        C_rows.append(grp["c"].values.astype(np.int64))
        R_rows.append(grp["r"].values.astype(np.float64))
    return sess_ids, np.stack(C_rows), np.stack(R_rows)


def true_model_nll(df_test: pd.DataFrame) -> pd.DataFrame:
    """Summed NLL of the generative choice probabilities, exactly as
    sim_Q_data.simulate_Qlearning stores it (identical to the legacy script)."""
    rows = []
    for session, grp in df_test.groupby("session"):
        c, p = grp["c"].values, grp["p"].values
        nll = -float(np.sum(np.log(np.where(c == 0, p, 1 - p))))
        rows.append({"session": session, "nll_summed": nll, "model": "True model"})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# Per-(dataset, fold) driver
# ══════════════════════════════════════════════════════════════════════════════
def run_pair(D, F, n_em_iter=20, n_mc_samples=500, seed=0,
             parts_dir=PARTS_DIR, limit_train=None, limit_test=None):
    os.makedirs(parts_dir, exist_ok=True)
    part = os.path.join(parts_dir, f"ds{D}_fold{F}.csv")
    if os.path.exists(part):
        print(f"dataset{D} fold{F}: {part} exists — skip")
        return
    fold_dir = f"data_dataset{D}/fold{F}"
    if not os.path.isdir(fold_dir):
        print(f"dataset{D} fold{F}: {fold_dir}/ missing — skip")
        return
    print(f"=== dataset{D} fold{F} ===", flush=True)
    df_train = pd.read_csv(f"{fold_dir}/df_train.csv")
    df_test  = pd.read_csv(f"{fold_dir}/df_test.csv")

    tr_ids, C_tr, R_tr = df_to_arrays(df_train)
    te_ids, C_te, R_te = df_to_arrays(df_test)
    if limit_train:   # smoke-testing only
        tr_ids, C_tr, R_tr = tr_ids[:limit_train], C_tr[:limit_train], R_tr[:limit_train]
    if limit_test:
        te_ids, C_te, R_te = te_ids[:limit_test], C_te[:limit_test], R_te[:limit_test]
    n_valid = (C_te >= 0).sum(axis=1)
    print(f"  train subjects: {len(tr_ids)}, test subjects: {len(te_ids)}, "
          f"T={C_tr.shape[1]}", flush=True)

    rows = []
    for name, forgetting in MODELS:
        print(f"\n-- [{name}] CP fit --", flush=True)
        theta_cp = fit_cp(name, C_tr, R_tr, forgetting, seed=seed)
        ll_cp_te = ll_q_batch(theta_cp[None, :], C_te, R_te, forgetting)[0]
        print(f"  [{name}_CP] NLL/trial: mean={(-ll_cp_te / n_valid).mean():.4f}",
              flush=True)
        for s, ll in zip(te_ids, ll_cp_te):
            rows.append({"session": s, "nll_summed": -float(ll),
                         "model": f"{name} (CP)"})

        print(f"-- [{name}] EM on train --", flush=True)
        m, v, h_tr, var_tr, m_hist, v_hist = run_em(
            name, C_tr, R_tr, forgetting, n_iter=n_em_iter, seed=seed)
        for i, pname in enumerate(PARAM_NAMES):
            print(f"  {pname:12s}  m={m[i]:+.4f}  v={v[i]:.4f}", flush=True)

        print(f"-- [{name}] Test MAP (diag) + MC marginal (reported) --", flush=True)
        h_te, var_te, ll_map, ll_mrg = eval_em_on_test(
            name, m, v, C_te, R_te, forgetting,
            n_mc_samples=n_mc_samples, seed=seed)
        print(f"  [{name}_EM] marginal NLL/trial: "
              f"mean={(-ll_mrg / n_valid).mean():.4f}   "
              f"(MAP plug-in would be {(-ll_map / n_valid).mean():.4f})", flush=True)
        for s, ll in zip(te_ids, ll_mrg):
            rows.append({"session": s, "nll_summed": -float(ll),
                         "model": f"{name} (EM)"})

        np.savez(os.path.join(parts_dir, f"ds{D}_fold{F}_{name.lower()}_em_state.npz"),
                 m=m, v=v, m_hist=m_hist, v_hist=v_hist,
                 h_train=h_tr, var_train=var_tr,
                 h_test=h_te, var_test=var_te,
                 train_ids=np.array(tr_ids), test_ids=np.array(te_ids),
                 ll_map=ll_map, ll_mrg=ll_mrg,
                 theta_cp=theta_cp, ll_cp_te=ll_cp_te)

    out = pd.concat([pd.DataFrame(rows), true_model_nll(df_test)],
                    ignore_index=True)
    out.insert(0, "fold", F)
    out.insert(0, "dataset_id", D)

    tmp = part + ".tmp"          # atomic write: no partial part files on kill
    out.to_csv(tmp, index=False)
    os.replace(tmp, part)
    print(f"\ndataset{D} fold{F}: wrote {len(out)} rows "
          f"({out['model'].nunique()} models × {out['session'].nunique()} sessions)",
          flush=True)


def merge():
    parts = sorted(glob.glob(os.path.join(PARTS_DIR, "ds*_fold*.csv")))
    expected = {(D, F) for D in DATASETS_ALL for F in range(N_FOLDS)}
    have = set()
    dfs = []
    for p in parts:
        d = pd.read_csv(p)
        dfs.append(d)
        have |= set(zip(d["dataset_id"], d["fold"]))
    missing = expected - have
    if missing:
        print(f"WARNING: merging with {len(missing)} pairs missing: {sorted(missing)}")
    if not dfs:
        raise SystemExit("No part files found — nothing to merge.")
    merged = pd.concat(dfs, ignore_index=True)
    for out_csv, sel in [(OUT_CSV_ORIG, merged["dataset_id"] < 100),
                         (OUT_CSV_POP,  merged["dataset_id"] >= 100)]:
        sub = merged[sel]
        if not len(sub):
            print(f"{out_csv}: no rows — skipped")
            continue
        sub.to_csv(out_csv, index=False)
        print(f"Merged → {out_csv} ({len(sub)} rows, "
              f"{sub['model'].nunique()} models, "
              f"{sub.groupby(['dataset_id','fold']).ngroups} (dataset, fold) pairs)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_id", type=int, default=None)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--n_em_iter", type=int, default=20)
    ap.add_argument("--n_mc_samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parts_dir", default=PARTS_DIR)
    ap.add_argument("--limit_train", type=int, default=None, help="smoke only")
    ap.add_argument("--limit_test", type=int, default=None, help="smoke only")
    args = ap.parse_args()

    if args.merge:
        merge()
        return
    if args.dataset_id is not None and args.fold is not None:
        run_pair(args.dataset_id, args.fold,
                 n_em_iter=args.n_em_iter, n_mc_samples=args.n_mc_samples,
                 seed=args.seed, parts_dir=args.parts_dir,
                 limit_train=args.limit_train, limit_test=args.limit_test)
        return
    for D in DATASETS_ALL:
        for F in range(N_FOLDS):
            run_pair(D, F, n_em_iter=args.n_em_iter,
                     n_mc_samples=args.n_mc_samples, seed=args.seed,
                     parts_dir=args.parts_dir)
    merge()


if __name__ == "__main__":
    main()
