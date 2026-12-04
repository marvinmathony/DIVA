"""Simulated two-armed bandit (paper section "Simulated data"; port of the generator behind datasets 0-17 and 100-109).

Every agent gets its own reward schedule in one of three environments drawn uniformly: lean (p_high ~ U(0.1, 0.3), p_low = p_high - U(0.05,
0.15)), standard (0.8 / 0.2) and rich (p_high ~ U(0.7, 0.95), p_low = max(0.05, p_high - U(0.2, 0.4))); the better arm reverses every
`interval` trials. Agents are Q-learners with forgetting (FQ; alpha_P = alpha_N = alpha_F = alpha ~ U(0.1, 0.9), beta = 3, Q_0 = 0).

Reproducibility: the environment draws and Bernoulli rewards use np.random seeded with `seed`, but the lean/rich p_high and gap values were
drawn with Python's `random` module, which the original data generation never seeded. Those values (hence the schedules of all lean and rich
agents, about two thirds of each dataset) cannot be regenerated; the published datasets are shipped in data/synthetic/ instead. `py_seed=None`
reproduces the original behaviour (fresh entropy), an integer makes new datasets reproducible.
"""
import random

import numpy as np
import pandas as pd

__all__ = ["reward_schedule", "parameters", "simulate_fq", "inputs", "session_table"]


def reward_schedule(seed, T=200, interval=50, N=200, py_seed=None):
    """Per-agent Bernoulli reward schedules.

    Returns:
        tuple: rewards (N, 2, T) float64 in {0, 1}; environment per agent (N,) in {"low", "normal", "high"}.
    """
    rs, pr = np.random.RandomState(seed), random.Random(py_seed)
    rs.dirichlet([1, 1, 1])                    # drawn and unused by the original generator; kept so that the stream is identical
    rewards, envs = np.zeros((N, 2, T)), []
    for n in range(N):
        env = rs.choice(["low", "normal", "high"]); envs.append(env)
        if env == "low": p_high = pr.uniform(0.1, 0.3); p_low = p_high - pr.uniform(0.05, 0.15)
        elif env == "normal": p_high, p_low = 0.8, 0.2
        else: p_high = pr.uniform(0.7, 0.95); p_low = max(0.05, p_high - pr.uniform(0.2, 0.4))
        for t in range(T):
            good = 0 if t % (interval * 2) < interval else 1
            rewards[n, good, t] = 1 if rs.rand() < p_high else 0
            rewards[n, 1 - good, t] = 1 if rs.rand() < p_low else 0
    return rewards, np.array(envs)


def parameters(seed, N=200):
    """True FQ parameters: alpha (N,) ~ U(0.1, 0.9) from np.random.seed(seed) as a list; beta = 3. Returns the parameter table of the
    original generator (columns alphaP_list, alphaN_list, alphaF_list, beta_list, phi_list, tau_list)."""
    alpha = np.random.RandomState(seed).uniform(0.1, 0.9, N).tolist()
    return pd.DataFrame(dict(alphaP_list=alpha, alphaN_list=alpha, alphaF_list=alpha, beta_list=[3.0] * N, phi_list=[0] * N, tau_list=[0] * N))


def simulate_fq(rewards, alpha, beta, seed=None, choices=None):
    """Simulate (or replay) FQ agents.

    Args:
        rewards (np.ndarray): Reward schedules (N, 2, T); only the chosen arm is read when replaying.
        alpha (list): Learning / forgetting rate per agent (N,).
        beta (list): Inverse temperature per agent (N,).
        seed (int): RandomState seed of the choice draws (agent by agent, trial by trial, np.random.choice([0, 1], p=[p, 1 - p])).
        choices (np.ndarray, optional): Choices to replay (N, T) instead of sampling.

    Returns:
        tuple: c (N, T) int64, r (N, T) float64, p (N, T) float64 = p(choose arm 0).
    """
    rs = np.random.RandomState(seed); N, _, T = rewards.shape
    c, r, p = np.zeros((N, T), dtype=int), np.zeros((N, T)), np.zeros((N, T))
    for n in range(N):
        a, b, Q = alpha[n], beta[n], np.zeros((2, T))
        for t in range(T):
            p[n, t] = np.exp(b * Q[0, t]) / np.exp(b * Q[:, t]).sum()
            c[n, t] = rs.choice([0, 1], p=[p[n, t], 1 - p[n, t]]) if choices is None else choices[n, t]
            r[n, t] = rewards[n, c[n, t], t]
            if t < T - 1:
                Q[:, t + 1] = (1 - a) * Q[:, t]
                Q[c[n, t], t + 1] = Q[c[n, t], t] + a * (r[n, t] - Q[c[n, t], t])
    return c, r, p


def inputs(c, r):
    """Network inputs (N, T, 4) float64 from the previous trial: [chose 0 and rewarded, chose 1 and rewarded, chose 0, chose 1]; first trial 0.
    Also returns the one-hot choices (N, T, 2) float32."""
    xin = np.zeros(c.shape + (4,))
    xin[:, 1:] = np.stack([(c == 0) & (r == 1), (c == 1) & (r == 1), c == 0, c == 1], -1)[:, :-1]
    return xin, np.eye(2, dtype=np.float32)[c]


def session_table(c, r, p):
    """Trial table (session, trial, c, r, p, CT_0, CT_1, model) and the true-model NLL per session (session, normalized_likelihood, model);
    `normalized_likelihood` holds the summed NLL, as in the original files."""
    N, T = c.shape
    df = pd.DataFrame(dict(session=np.repeat(np.arange(N), T), trial=np.tile(np.arange(T), N), c=c.ravel(), r=r.ravel(), p=p.ravel(),
                           CT_0=0.0, CT_1=0.0, model="Q-learning"))
    nll = [-np.sum(np.log(np.where(c[n] == 0, p[n], 1 - p[n]))) for n in range(N)]
    return df, pd.DataFrame(dict(session=np.arange(N), normalized_likelihood=nll, model="True model"))
