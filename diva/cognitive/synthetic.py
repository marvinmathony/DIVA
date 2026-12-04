"""Cognitive models of the simulated two-armed bandit: Q-learning (Q, the simplified model) and Q-learning with forgetting (FQ, the
generative model), both with individual learning rate alpha and inverse temperature beta, theta = (logit alpha, log beta).

Q starts at 0; p(c = 0) = sigmoid(beta (Q_0 - Q_1)), per-trial likelihood clipped to [1e-5, 1 - 1e-5]. FQ decays both arms by (1 - alpha)
and then overwrites the chosen arm with Q_c + alpha (r - Q_c) computed from the pre-decay value, so forgetting acts on the unchosen arm only
(the generative process of diva.simulate.synthetic with alpha_F = alpha). NLLs are summed over each session's 200 trials.
"""
import numpy as np
import pandas as pd

from diva.cognitive.em import Model

__all__ = ["ll_q", "Q", "FQ", "MODELS", "sessions", "true_model_nll"]


def ll_q(theta, C, R, forgetting):
    """Log-likelihood of Q / FQ.

    Args:
        theta (np.ndarray): Unconstrained parameters [logit alpha, log beta] (K, 2) or (2,).
        C (np.ndarray): Choices in {0, 1}, -1 = missed (S, T).
        R (np.ndarray): Rewards (S, T).
        forgetting (bool): FQ if True, Q otherwise.

    Returns:
        np.ndarray: Log-likelihood summed over trials (K, S).
    """
    theta = np.atleast_2d(np.asarray(theta, dtype=float)); K = theta.shape[0]; S, T = C.shape
    alpha = 1.0 / (1.0 + np.exp(-np.clip(theta[:, 0], -15, 15)))
    beta  = np.exp(np.clip(theta[:, 1], -10, 10))
    a, af, b = alpha[:, None], (alpha if forgetting else np.zeros(K))[:, None], beta[:, None]
    Q = np.zeros((K, S, 2)); ll = np.zeros((K, S)); sidx = np.arange(S)
    for t in range(T):
        ct = C[:, t]; valid = ct >= 0; cs = np.where(valid, ct, 0)
        p0 = 1.0 / (1.0 + np.exp(-np.clip(b * (Q[:, :, 0] - Q[:, :, 1]), -700, 700)))
        lik = np.clip(np.where(cs[None, :] == 0, p0, 1.0 - p0), 1e-5, 0.99999)
        ll += np.where(valid[None, :], np.log(lik), 0.0)
        if t < T - 1:
            Qc = Q[:, sidx, cs]
            Qnew = Q * (1.0 - af[..., None]); Qnew[:, sidx, cs] = Qc + a * (R[:, t][None, :] - Qc)
            Q = np.where(valid[None, :, None], Qnew, Q)
    return ll


def _model(name, forgetting):
    # the original CP objective summed the (1, S) batch with numpy (pairwise), not participant by participant
    return Model(name, lambda th, d: ll_q(th[None, :], d[0], d[1], forgetting)[0, 0], [0.0, 0.0], [4.0, 4.0],
                 joint=lambda th, data: ll_q(th[None, :], np.concatenate([d[0] for d in data]), np.concatenate([d[1] for d in data]), forgetting)[0].sum())

Q, FQ = _model("Q", False), _model("FQ", True)
MODELS = {"Q": Q, "FQ": FQ}


def sessions(df):
    """Split a simulated-session table (columns session, trial, c, r) into session ids and per-session data [(C (1, T), R (1, T)), ...]."""
    ids, data = [], []
    for s, g in df.groupby("session"):
        g = g.sort_values("trial"); ids.append(s); data.append((g["c"].values.astype(np.int64)[None], g["r"].values.astype(np.float64)[None]))
    return ids, data


def true_model_nll(df):
    """Summed NLL of the generative choice probabilities stored in the session table (column p = p(c = 0)) per session."""
    return pd.DataFrame([dict(session=s, nll_summed=-float(np.sum(np.log(np.where(g["c"].values == 0, g["p"].values, 1 - g["p"].values)))),
                              model="True model") for s, g in df.groupby("session")])
