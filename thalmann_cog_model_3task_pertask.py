"""thalmann_cog_model_3task_pertask.py — cognitive baselines fitted INDEPENDENTLY PER
TASK (user directive 2026-08-03: no cross-task fits for cognitive models, not even
joint bookkeeping).

Per task and per fold, hierarchical EM (individual MAP under a diagonal Gaussian
group prior; held-out = MC marginal over the prior) and a common-process (CP) fit:
  task 0 (2-armed) : proper = Kalman/logistic  [b0, b1, b2]          ill = Q [a, beta]
  task 1 (restless): proper = Kalman-UCB       [tau, buc, lam, cdec] ill = Q [a, beta]
  task 2 (horizon) : proper = Wilson first-free-choice logistic
                              [bias5, bE5, bI5, bias10, bE10, bI10]  ill = Q [a, beta]
The ill-specified model is thus per-task Q-learning: "ill-specified" refers to the
wrong LEARNING PROCESS, not to parameter sharing (which no longer exists anywhere).

Outputs into data_sub_t012/fold{F}/:
  per task    : cog3pt_t{K}_em.csv / cog3pt_t{K}_cp.csv / illpt_t{K}_em.csv / illpt_t{K}_cp.csv
                (subid, total_nll, nvalid, normalized_likelihood)
  combined    : cog3_model_results.csv / cog3_model_cp_results.csv /
                illspec3_em_results.csv / illspec3_cp_results.csv
                (sum of per-task NLLs over the SAME eval set as before — horizon =
                first free choice only — so the panel-a aggregator is unchanged.
                Pre-existing joint-fit CSVs must be renamed *_jointfit.csv first.)

Usage: python thalmann_cog_model_3task_pertask.py --fold F
"""
import argparse
import numpy as np
import pandas as pd

from thalmann_cog_model_pooled import (
    ll_2armed, ll_restless, ll_q_2armed, ll_q_restless,
    load_subject_data, AB_BLOCK_LEN, RB_N_TRIALS,
)
from thalmann_cog_model_3task import (
    ll_horizon, ll_q_horizon, load_horizon_data, load_horizon_raw,
    estimate_individual, run_em, marg_ll_mc, fit_cp, save_csv,
)

# ── per-task specs (D = task-specific data payload; ll_fn(pv, D)) ─────────────
def _pad7(pv3=None, pv4=None):
    """Embed task-specific params into the 7-slot layout ll_2armed/ll_restless read."""
    full = np.zeros(7)
    if pv3 is not None:
        full[:3] = pv3
    if pv4 is not None:
        full[3:7] = pv4
    return full


SPECS = {
    "cog_t0": dict(name="cog_t0", n_params=3,
                   ll_fn=lambda pv, D: ll_2armed(_pad7(pv3=pv), D[0], D[1]),
                   init_m=np.array([0., .05, .1]), init_v=np.array([1., 1., 1.])),
    "cog_t1": dict(name="cog_t1", n_params=4,
                   ll_fn=lambda pv, D: ll_restless(_pad7(pv4=pv), D[0]),
                   init_m=np.array([np.log(.1), .3, 4., 50.]),
                   init_v=np.array([1., 1., 1., 100.])),
    "cog_t2": dict(name="cog_t2", n_params=6,
                   ll_fn=lambda pv, D: ll_horizon(pv, D[0]),
                   init_m=np.array([0., .1, 1., 0., .1, 1.]),
                   init_v=np.array([1., 1., 4., 1., 1., 4.])),
    "ill_t0": dict(name="ill_t0", n_params=2,
                   ll_fn=lambda pv, D: ll_q_2armed(pv, D[0], D[1]),
                   init_m=np.array([0., 0.]), init_v=np.array([4., 4.])),
    "ill_t1": dict(name="ill_t1", n_params=2,
                   ll_fn=lambda pv, D: ll_q_restless(pv, D[0]),
                   init_m=np.array([0., 0.]), init_v=np.array([4., 4.])),
    "ill_t2": dict(name="ill_t2", n_params=2,
                   ll_fn=lambda pv, D: ll_q_horizon(pv, D[0]),
                   init_m=np.array([0., 0.]), init_v=np.array([4., 4.])),
}


def fit_task(key, DS_tr, DS_te, te, nv_te, out_prefix, n_em_iter, n_mc, seed):
    spec = SPECS[key]
    print(f"\n=== {key} ===", flush=True)
    m, v, _, _ = run_em(spec, DS_tr, n_iter=n_em_iter, seed=seed)
    ll_em = np.array([marg_ll_mc(spec, m, v, DS_te[p], n_samples=n_mc, seed=seed + p)
                      for p in range(len(te))])
    save_csv(f"{out_prefix}_em.csv", te, ll_em, nv_te, f"{key}_EM")
    theta = fit_cp(spec, DS_tr, seed=seed)
    ll_cp = np.array([spec["ll_fn"](theta, DS_te[p]) for p in range(len(te))])
    save_csv(f"{out_prefix}_cp.csv", te, ll_cp, nv_te, f"{key}_CP")
    return ll_em, ll_cp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--n_em_iter", type=int, default=20)
    ap.add_argument("--n_mc_samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    FD = f"data_sub_t012/fold{args.fold}"
    print(f"=== PER-TASK cog baselines — fold {args.fold} ===", flush=True)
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
        d_t0 = [(AC[p], AR[p]) for p in range(len(subids))]
        d_t1 = [(RB[p],) for p in range(len(subids))]
        d_t2c = [(HZ[p],) for p in range(len(subids))]
        d_t2i = [(HZR[p],) for p in range(len(subids))]
        nv = {0: np.array([AC[p].shape[0] * AB_BLOCK_LEN for p in range(len(subids))]),
              1: np.array([len(RB[p]) * RB_N_TRIALS for p in range(len(subids))]),
              2: np.array([len(HZ[p]) for p in range(len(subids))])}
        return d_t0, d_t1, d_t2c, d_t2i, nv

    t0_tr, t1_tr, t2c_tr, t2i_tr, _ = build(tr)
    t0_te, t1_te, t2c_te, t2i_te, NV = build(te)
    print(f"  train {len(tr)} test {len(te)}; nvalid/te per task medians: "
          f"{[int(np.median(NV[k])) for k in (0, 1, 2)]}", flush=True)

    lls = {}
    for key, DS_tr, DS_te in [("cog_t0", t0_tr, t0_te), ("cog_t1", t1_tr, t1_te),
                              ("cog_t2", t2c_tr, t2c_te),
                              ("ill_t0", t0_tr, t0_te), ("ill_t1", t1_tr, t1_te),
                              ("ill_t2", t2i_tr, t2i_te)]:
        task = int(key[-1])
        pref = f"{FD}/{'cog3pt' if key.startswith('cog') else 'illpt'}_t{task}"
        lls[key] = fit_task(key, DS_tr, DS_te, te, NV[task], pref,
                            args.n_em_iter, args.n_mc_samples, args.seed)

    # combined (same eval set/denominators as before → aggregator-compatible)
    NVT = NV[0] + NV[1] + NV[2]
    for cls, keys, base_em, base_cp, tag in [
            ("cog", ["cog_t0", "cog_t1", "cog_t2"],
             "cog3_model_results.csv", "cog3_model_cp_results.csv", "CogModel3pt"),
            ("ill", ["ill_t0", "ill_t1", "ill_t2"],
             "illspec3_em_results.csv", "illspec3_cp_results.csv", "IllSpec3pt")]:
        ll_em = sum(lls[k][0] for k in keys)
        ll_cp = sum(lls[k][1] for k in keys)
        save_csv(f"{FD}/{base_em}", te, ll_em, NVT, f"{tag}_EM")
        save_csv(f"{FD}/{base_cp}", te, ll_cp, NVT, f"{tag}_CP")
    print(f"\nDone -> {FD}/", flush=True)
