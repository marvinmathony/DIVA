"""Cognitive models of the multi-task data (Witte, Thalmann & Schulz), fitted independently per task. Sessions 1 and 2 are pooled.

Best models (task-specific, as in the source study):
  t0, two-armed bandit (10-trial blocks): Kalman filter per arm (prior mean 50, variance 100, noise variance 16, no innovation);
      p(arm 0) = sigmoid(b0 + b1 (E_0 - E_1) + b2 (sqrt V_0 - sqrt V_1))                       theta = (b0, b1, b2)
  t1, four-armed restless bandit (200 trials): Kalman filter with innovation variance 7.84 and noise variance 16; after each update
      every mean decays towards c, E <- lambda E + (1 - lambda) c; softmax over tau E_j + b_UCB sqrt(V_j + 7.84)
                                                                                                 theta = (log tau, b_UCB, logit lambda, c)
  t2, horizon task, first free choice of each game only (Wilson et al. 2014, J Exp Psychol Gen 143:2074):
      logit p(arm 0) = bias_h + bE_h (E_0 - E_1) + bI_h (I_0 - I_1) / 4 for horizon h in {5, 10}, E/I from the four forced trials
                                                                                                 theta = (bias, bE, bI) x (h5, h10)
Simplified models: Q-learning (Q_0 = 0.5, rewards / 100; reset per block / game) with softmax beta,   theta = (logit alpha, log beta).
Task 2 is scored on the first free choice only; the Q learner is updated over the four forced trials.
"""
from math import exp, log, sqrt

import numpy as np
import pandas as pd

from diva.cognitive.em import Model

__all__ = ["ll_kalman_2armed", "ll_kalman_ucb_restless", "ll_wilson_horizon", "ll_q_2armed", "ll_q_restless", "ll_q_horizon",
           "MODELS", "participants"]

AB_LEN, RB_LEN, HZ_FORCED = 10, 200, 4
E_INIT, V_INIT, REWARD_MAX = 50.0, 100.0, 100.0
NOISE_AB, INNOV_RB, NOISE_RB = 16.0, 7.84, 16.0


def ll_kalman_2armed(theta, d):
    """d = (choices (B, 10) int, rewards (B, 10)) of the participant's B two-armed blocks."""
    ab_c, ab_r = d; b0, b1, b2 = np.asarray(theta, float)[:3]; B = ab_c.shape[0]
    if B == 0: return 0.0
    E = np.full((B, 2), E_INIT); V = np.full((B, 2), V_INIT); rix = np.arange(B); ll = 0.0
    for t in range(AB_LEN):
        logit = np.clip(b0 + b1 * (E[:, 0] - E[:, 1]) + b2 * (np.sqrt(V[:, 0]) - np.sqrt(V[:, 1])), -30, 30)
        c = ab_c[:, t]; ll += -np.log1p(np.exp(-(1 - 2 * c) * logit)).sum()
        pV = V[rix, c]; K = pV / (pV + NOISE_AB)
        E[rix, c] += K * (ab_r[:, t] - E[rix, c]); V[rix, c] = (1 - K) * pV
    return ll


def _restless_one(theta, c_arr, r_arr):
    theta = np.asarray(theta, float)
    tau, buc, lam, cdec = np.exp(np.clip(theta[0], -10, 10)), theta[1], 1 / (1 + np.exp(-np.clip(theta[2], -15, 15))), theta[3]
    e = [E_INIT] * 4; v = [V_INIT] * 4; ll = 0.0
    for t in range(len(c_arr)):
        u = [tau * e[i] + buc * sqrt(v[i] + INNOV_RB) for i in range(4)]; um = max(u)
        c = int(c_arr[t]); ll += u[c] - (um + log(sum(exp(ui - um) for ui in u)))
        pV = v[c] + INNOV_RB; K = pV / (pV + NOISE_RB); e[c] += K * (r_arr[t] - e[c]); v[c] = (1 - K) * pV
        for i in range(4):
            if i != c: v[i] += INNOV_RB
            e[i] = lam * e[i] + (1 - lam) * cdec
    return ll

def ll_kalman_ucb_restless(theta, d):
    """d = [(choices (200,), rewards (200,)), ...], one entry per session."""
    return sum(_restless_one(theta, c, r) for c, r in d)


def ll_wilson_horizon(theta, d):
    """d = [(E_0 - E_1, (I_0 - I_1) / 4, horizon, first free choice), ...], one entry per game; logit is the evidence for arm 0."""
    ll = 0.0
    for e_diff, i_diff4, hor, c5 in d:
        o = 0 if hor == 5 else 3
        ll += -np.log1p(np.exp(-(1 - 2 * c5) * np.clip(theta[o] + theta[o + 1] * e_diff + theta[o + 2] * i_diff4, -30, 30)))
    return float(ll)


def _alpha_beta(theta):
    theta = np.asarray(theta, float); return 1 / (1 + np.exp(-np.clip(theta[0], -15, 15))), np.exp(np.clip(theta[1], -10, 10))

def ll_q_2armed(theta, d):
    a, beta = _alpha_beta(theta); ab_c, ab_r = d; B = ab_c.shape[0]
    if B == 0: return 0.0
    Q = np.full((B, 2), 0.5); rix = np.arange(B); ll = 0.0
    for t in range(AB_LEN):
        u = beta * Q; um = u.max(1, keepdims=True); logZ = um.squeeze(1) + np.log(np.exp(u - um).sum(1))
        c = ab_c[:, t]; ll += (u[rix, c] - logZ).sum()
        Q[rix, c] += a * (ab_r[:, t] / REWARD_MAX - Q[rix, c])
    return ll

def _q_softmax(beta, q, c):
    u = [beta * qi for qi in q]; um = max(u); return u[c] - (um + log(sum(exp(ui - um) for ui in u)))

def _q_restless_one(theta, c_arr, r_arr):
    a, beta = _alpha_beta(theta); q = [0.5] * 4; ll = 0.0
    for t in range(len(c_arr)):
        c = int(c_arr[t]); ll += _q_softmax(beta, q, c); q[c] += a * (r_arr[t] / REWARD_MAX - q[c])
    return ll

def ll_q_restless(theta, d): return sum(_q_restless_one(theta, c, r) for c, r in d)

def ll_q_horizon(theta, d):
    """d = [(forced choices (4,), forced rewards (4,), first free choice), ...]."""
    a, beta = _alpha_beta(theta); ll = 0.0
    for cf, rf, c5 in d:
        q = [0.5, 0.5]
        for t in range(len(cf)):
            c = int(cf[t]); q[c] += a * (rf[t] / REWARD_MAX - q[c])
        ll += _q_softmax(beta, q, int(c5))
    return float(ll)


MODELS = {"cog_t0": Model("cog_t0", ll_kalman_2armed,       [0., .05, .1],                  [1., 1., 1.]),
          "cog_t1": Model("cog_t1", ll_kalman_ucb_restless, [np.log(.1), .3, 4., 50.],      [1., 1., 1., 100.]),
          "cog_t2": Model("cog_t2", ll_wilson_horizon,      [0., .1, 1., 0., .1, 1.],       [1., 1., 4., 1., 1., 4.]),
          "ill_t0": Model("ill_t0", ll_q_2armed,            [0., 0.],                       [4., 4.]),
          "ill_t1": Model("ill_t1", ll_q_restless,          [0., 0.],                       [4., 4.]),
          "ill_t2": Model("ill_t2", ll_q_horizon,           [0., 0.],                       [4., 4.])}


def participants(subids, raw):
    """Per-participant model data of every task.

    Args:
        subids (array-like): Participant ids.
        raw (dict): Raw trial tables, diva.data.multitask.load_raw().

    Returns:
        dict: task (0, 1, 2) -> list over participants. Task 0: (choices (B, 10), rewards (B, 10)) of the complete two-armed blocks;
            task 1: [(choices (200,), rewards (200,)), ...] of the complete restless sessions; task 2: {"cog": Wilson game summaries,
            "ill": raw forced sequences} (see ll_wilson_horizon / ll_q_horizon); "nvalid": task -> scored trials per participant (P,).
    """
    df_ab, df_rb, df_h = (pd.concat([raw[(t, 1)], raw[(t, 2)]], ignore_index=True) for t in ("2armedBandit", "Restless", "Horizon"))
    out = {0: [], 1: [], 2: {"cog": [], "ill": []}}
    for sid in subids:
        blocks = [g.sort_values("trial") for _, g in df_ab[df_ab["ID"] == sid].groupby(["session", "block"])]
        blocks = [(g["chosen"].values[:AB_LEN].astype(np.int64), g["reward"].values[:AB_LEN].astype(np.float64)) for g in blocks if len(g) >= AB_LEN]
        out[0].append((np.array([b[0] for b in blocks]), np.array([b[1] for b in blocks])) if blocks
                      else (np.zeros((0, AB_LEN), np.int64), np.zeros((0, AB_LEN), np.float64)))
        sess = [g.sort_values("trial") for _, g in df_rb[df_rb["ID"] == sid].groupby("session")]
        out[1].append([(g["chosen"].values[:RB_LEN].astype(np.int64), g["reward"].values[:RB_LEN].astype(np.float64)) for g in sess if len(g) >= RB_LEN])
        cog, ill = [], []
        for _, g in df_h[df_h["ID"] == sid].groupby(["session", "block"]):
            g = g.sort_values("trial")
            if len(g) < HZ_FORCED + 1: continue
            cf, rf, c5 = g["chosen"].values[:HZ_FORCED], g["reward"].values[:HZ_FORCED], g["chosen"].values[HZ_FORCED]
            if np.isnan(cf).any() or np.isnan(c5): continue
            ill.append((cf.astype(int), rf.astype(float), int(c5)))
            cf = cf.astype(int); E = np.zeros(2); I = np.zeros(2)
            for j in (0, 1):
                I[j] = (cf == j).sum()
                if I[j] > 0: E[j] = rf[cf == j].mean()
            if I[0] > 0 and I[1] > 0: cog.append((E[0] - E[1], (I[0] - I[1]) / 4.0, int(g["Horizon"].values[0]), int(c5)))
        out[2]["cog"].append(cog); out[2]["ill"].append(ill)
    out["nvalid"] = {0: np.array([d[0].shape[0] * AB_LEN for d in out[0]]), 1: np.array([len(d) * RB_LEN for d in out[1]]),
                     2: np.array([len(d) for d in out[2]["cog"]])}
    return out
