"""thalmann_cog_model_3task.py — cognitive baselines on POOLED S1+S2 data, ALL THREE tasks.

Extends thalmann_cog_model_pooled.py (whose task-0/1 likelihoods are imported verbatim)
with the horizon task, modelled as in the source study (Wilson et al.; see screenshot in
paper notes): ONLY the first free choice (trial 5) of each game is modelled. Per game,
E_j(t=5) = mean of rewards observed for arm j during the four forced choices and
I_j(t=5) = number of times arm j was forced. Choice model = logistic regression with
HORIZON-SPECIFIC parameters (bias_h, beta_E_h, beta_I_h for h in {5,10}):
    logit(choose arm 0) = bias_h + beta_E_h * (E0-E1) + beta_I_h * (I0-I1)/4
(the /4 makes the information regressor take levels -0.5, 0, +0.5 as in the source).
Exploration = the parameter differences between horizons; here we only need the
likelihood for held-out NLL.

Proper 3-task model  : 7 params (Kalman/Gershman 2-armed + Kalman-UCB restless) + 6
                       horizon params = 13 per subject.
Ill-specified 3-task : the same 2-param shared Q-learner (alpha, beta), extended to
                       horizon games (Q reset per game, updated over the 4 forced
                       trials, softmax on the first free choice).

EVAL-SET CONVENTION (must match the RNN-side panel-a eval): the horizon task
contributes ONLY first-free-choice trials to every model's NLL; tasks 0/1 contribute
all trials. Per-subject NLL is normalised by that subject's own valid count
(AB blocks*10 + RB trajs*200 + n_horizon_games).

Fitting mirrors thalmann_cog_model_pooled.py exactly: per fold, hierarchical EM on the
training subjects (held-out marginal NLL via MC over the group prior) and a common-
process (CP) fit (one theta on train, evaluated on test).

Reads fold subject ids from data_sub_t012/fold{F}/df_{train,test}.csv.
Writes cog3_model_results / cog3_model_cp_results / illspec3_em_results /
illspec3_cp_results .csv into that fold dir.

Usage: python thalmann_cog_model_3task.py --fold 0 [--only all]
"""
import argparse
from math import exp, log
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from thalmann_cog_model_pooled import (
    ll_2armed, ll_restless, ll_q_2armed, ll_q_restless,
    load_subject_data, AB_BLOCK_LEN, RB_N_TRIALS, REWARD_MAX,
    unpack_ill, hess_diag,
)

HZ_N_FORCED = 4
N_PARAMS_COG3, N_PARAMS_ILL3 = 13, 2


# ── horizon data ───────────────────────────────────────────────────────────────
def load_horizon_data(subids, df_h):
    """Per subject: list of games (E_diff, I_diff4, horizon, c5).
    E_diff = E0(5)-E1(5); I_diff4 = (I0-I1)/4 in {-0.5, 0, +0.5}; c5 in {0,1}."""
    HZ = []
    for sid in subids:
        d = df_h[df_h["ID"] == sid]
        games = []
        for (sess, blk), g in d.groupby(["session", "block"]):
            g = g.sort_values("trial")
            if len(g) < HZ_N_FORCED + 1:
                continue
            cf = g["chosen"].values[:HZ_N_FORCED]
            rf = g["reward"].values[:HZ_N_FORCED]
            c5 = g["chosen"].values[HZ_N_FORCED]
            if np.isnan(cf).any() or np.isnan(c5):
                continue
            cf = cf.astype(int)
            E = np.zeros(2); I = np.zeros(2)
            for j in (0, 1):
                m = cf == j
                I[j] = m.sum()
                if I[j] > 0:
                    E[j] = rf[m].mean()
            if I[0] == 0 or I[1] == 0:      # both arms are always forced >=1x; guard anyway
                continue
            games.append((E[0] - E[1], (I[0] - I[1]) / 4.0,
                          int(g["Horizon"].values[0]), int(c5)))
        HZ.append(games)
    return HZ


def ll_horizon(hp, hz_games):
    """hp = [bias5, bE5, bI5, bias10, bE10, bI10]; logit is evidence for arm 0."""
    ll = 0.0
    for e_diff, i_diff4, hor, c5 in hz_games:
        o = 0 if hor == 5 else 3
        logit = np.clip(hp[o] + hp[o + 1] * e_diff + hp[o + 2] * i_diff4, -30, 30)
        ll += -np.log1p(np.exp(-(1 - 2 * c5) * logit))
    return float(ll)


def ll_q_horizon(pv, hz_raw):
    """Ill-spec Q on horizon games: Q reset per game, updated over the 4 forced
    trials, softmax beta on the first free choice. hz_raw = list of (cf, rf, c5)."""
    a, beta = unpack_ill(pv)
    ll = 0.0
    for cf, rf, c5 in hz_raw:
        q = [0.5, 0.5]
        for t in range(len(cf)):
            c = int(cf[t]); q[c] += a * (rf[t] / REWARD_MAX - q[c])
        u = [beta * qi for qi in q]; um = max(u)
        logZ = um + log(sum(exp(ui - um) for ui in u))
        ll += u[int(c5)] - logZ
    return float(ll)


def load_horizon_raw(subids, df_h):
    """Raw forced sequences for the ill-spec model: per subject list of (cf, rf, c5)."""
    HZR = []
    for sid in subids:
        d = df_h[df_h["ID"] == sid]
        games = []
        for (sess, blk), g in d.groupby(["session", "block"]):
            g = g.sort_values("trial")
            if len(g) < HZ_N_FORCED + 1:
                continue
            cf = g["chosen"].values[:HZ_N_FORCED]
            rf = g["reward"].values[:HZ_N_FORCED]
            c5 = g["chosen"].values[HZ_N_FORCED]
            if np.isnan(cf).any() or np.isnan(c5):
                continue
            games.append((cf.astype(int), rf.astype(float), int(c5)))
        HZR.append(games)
    return HZR


# ── combined specs; subject data D = (ab_c, ab_r, rb_list, hz, hz_raw) ─────────
def ll_cog3(pv, D):
    ab_c, ab_r, rb, hz, _ = D
    return ll_2armed(pv[:7], ab_c, ab_r) + ll_restless(pv[:7], rb) + ll_horizon(pv[7:13], hz)


def ll_ill3(pv, D):
    ab_c, ab_r, rb, _, hzr = D
    return ll_q_2armed(pv, ab_c, ab_r) + ll_q_restless(pv, rb) + ll_q_horizon(pv, hzr)


COG3_SPEC = dict(name="cog3", n_params=N_PARAMS_COG3, ll_fn=ll_cog3,
                 init_m=np.array([0., .05, .1, np.log(.1), .3, 4., 50.,
                                  0., .1, 1., 0., .1, 1.]),
                 init_v=np.array([1., 1., 1., 1., 1., 1., 100.,
                                  1., 1., 4., 1., 1., 4.]))
ILL3_SPEC = dict(name="illspec3", n_params=N_PARAMS_ILL3, ll_fn=ll_ill3,
                 init_m=np.array([0., 0.]), init_v=np.array([4., 4.]))


# ── EM / CP machinery (pooled versions, generalised to the D tuple) ────────────
def neg_post(pv, D, m, v, ll_fn):
    return -(ll_fn(pv, D) + np.sum(norm.logpdf(pv, m, np.sqrt(v))))


def estimate_individual(spec, m, v, D, n_restarts=1, maxiter=200):
    obj = lambda pv: neg_post(pv, D, m, v, spec["ll_fn"])
    res = minimize(obj, m.copy(), method="L-BFGS-B", options=dict(maxiter=maxiter, ftol=1e-6))
    bv, bx = res.fun, res.x.copy()
    for _ in range(n_restarts - 1):
        r = minimize(obj, m + np.random.randn(spec["n_params"]) * np.sqrt(v) * .5,
                     method="L-BFGS-B", options=dict(maxiter=maxiter, ftol=1e-6))
        if r.fun < bv:
            bv, bx = r.fun, r.x.copy()
    hd = hess_diag(obj, bx)
    var = np.where(hd > 1e-6, 1.0 / np.clip(hd, 1e-6, None), v)
    return bx, np.clip(var, 1e-4, 10.0)


def run_em(spec, DS, n_iter=20, seed=0):
    m, v = spec["init_m"].copy(), spec["init_v"].copy()
    P = len(DS); n_p = spec["n_params"]
    h = np.zeros((P, n_p)); va = np.zeros((P, n_p)); np.random.seed(seed)
    for it in range(n_iter):
        for p in range(P):
            h[p], va[p] = estimate_individual(spec, m, v, DS[p])
        m = h.mean(0); v = np.clip((h ** 2 + va).mean(0) - m ** 2, 1e-4, 10.0)
        if it % 5 == 0 or it == n_iter - 1:
            print(f"  [{spec['name']}] EM {it+1}/{n_iter} "
                  f"m={np.array2string(m, precision=3, suppress_small=True)}", flush=True)
    return m, v, h, va


def marg_ll_mc(spec, m, v, D, n_samples=500, seed=0):
    rng = np.random.default_rng(seed)
    S = rng.normal(m, np.sqrt(v), size=(n_samples, len(m)))
    lls = np.array([spec["ll_fn"](S[s], D) for s in range(n_samples)])
    return float(np.logaddexp.reduce(lls) - np.log(n_samples))


def fit_cp(spec, DS, n_restarts=3, maxiter=500, seed=0):
    nj = lambda pv: -sum(spec["ll_fn"](pv, D) for D in DS)
    np.random.seed(seed); bv, bx = np.inf, spec["init_m"].copy()
    for r in range(n_restarts):
        x0 = spec["init_m"] if r == 0 else \
            spec["init_m"] + np.random.randn(spec["n_params"]) * np.sqrt(spec["init_v"]) * .5
        res = minimize(nj, x0, method="L-BFGS-B", options=dict(maxiter=maxiter, ftol=1e-6))
        if res.fun < bv:
            bv, bx = res.fun, res.x.copy()
    print(f"  [{spec['name']}] CP joint_nll={bv:.1f}", flush=True)
    return bx


def save_csv(out, ids, ll_total, nvalid, model):
    pd.DataFrame({"subid": ids, "normalized_likelihood": -ll_total / nvalid,
                  "total_nll": -ll_total, "model": model}).to_csv(out, index=False)
    print(f"  saved -> {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--n_em_iter", type=int, default=20)
    ap.add_argument("--n_mc_samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", choices=["cog3", "illspec3", "all"], default="all")
    args = ap.parse_args()
    FD = f"data_sub_t012/fold{args.fold}"
    print(f"=== 3-TASK cog baselines — fold {args.fold} ===", flush=True)
    tr = pd.read_csv(f"{FD}/df_train.csv")["subid"].values
    te = pd.read_csv(f"{FD}/df_test.csv")["subid"].values
    df_ab = pd.concat([pd.read_csv("data/final2armedBanditSession1.csv"),
                       pd.read_csv("data/final2armedBanditSession2.csv")], ignore_index=True)
    df_rb = pd.concat([pd.read_csv("data/finalRestlessSession1.csv"),
                       pd.read_csv("data/finalRestlessSession2.csv")], ignore_index=True)
    df_h = pd.concat([pd.read_csv("data/finalHorizonSession1.csv"),
                      pd.read_csv("data/finalHorizonSession2.csv")], ignore_index=True)

    def build(subids):
        AC, AR, RB, _ = load_subject_data(subids, df_ab, df_rb)
        HZ = load_horizon_data(subids, df_h)
        HZR = load_horizon_raw(subids, df_h)
        DS = [(AC[p], AR[p], RB[p], HZ[p], HZR[p]) for p in range(len(subids))]
        NV = np.array([AC[p].shape[0] * AB_BLOCK_LEN + len(RB[p]) * RB_N_TRIALS + len(HZ[p])
                       for p in range(len(subids))])
        return DS, NV

    DS_tr, NV_tr = build(tr)
    DS_te, NV_te = build(te)
    n_games = [len(D[3]) for D in DS_te]
    print(f"  train {len(tr)} test {len(te)}; horizon games/te min/median/max="
          f"{min(n_games)}/{int(np.median(n_games))}/{max(n_games)}; "
          f"nvalid/te median={int(np.median(NV_te))}", flush=True)
    specs = [COG3_SPEC, ILL3_SPEC] if args.only == "all" else \
            [COG3_SPEC] if args.only == "cog3" else [ILL3_SPEC]
    for spec in specs:
        nm = spec["name"]; print(f"\n=== {nm} ===", flush=True)
        m, v, h, va = run_em(spec, DS_tr, n_iter=args.n_em_iter, seed=args.seed)
        ll_mrg = np.array([marg_ll_mc(spec, m, v, DS_te[p],
                                      n_samples=args.n_mc_samples, seed=args.seed + p)
                           for p in range(len(te))])
        save_csv(f"{FD}/{'cog3_model_results' if nm=='cog3' else 'illspec3_em_results'}.csv",
                 te, ll_mrg, NV_te, "CogModel3_EM" if nm == "cog3" else "IllSpec3_EM")
        theta = fit_cp(spec, DS_tr, seed=args.seed)
        ll_cp = np.array([spec["ll_fn"](theta, DS_te[p]) for p in range(len(te))])
        save_csv(f"{FD}/{'cog3_model_cp_results' if nm=='cog3' else 'illspec3_cp_results'}.csv",
                 te, ll_cp, NV_te, "CogModel3_CP" if nm == "cog3" else "IllSpec3_CP")
    print(f"\nDone -> {FD}/", flush=True)
