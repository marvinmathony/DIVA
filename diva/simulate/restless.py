"""Reward schedules of the multi-task restless four-armed bandit (task 1; Daw et al. 2006, Nature 441:876) for generative roll-outs (Fig. 4f).

Arm means follow mu_{t+1} = lambda mu_t + (1 - lambda) theta + N(0, 7.84) with lambda = 0.9836, theta = 50, started from the stationary
distribution; rewards ~ N(mu, 4^2) over T = 200 trials. Walks are redrawn until every arm is the best on >= 10 % of trials and no arm is
the best for more than 40 consecutive trials.
"""
import numpy as np

__all__ = ["T", "K", "simulate_restless_bandit"]

T, K = 200, 4
LAMBDA, THETA, SIGMA_INNOV, SIGMA_REWARD = 0.9836, 50.0, np.sqrt(7.84), 4.0
MIN_FRAC_BEST, MAX_RUN_BEST = 0.10, 40
SIGMA_STAT = SIGMA_INNOV / np.sqrt(1.0 - LAMBDA ** 2)


def _sample_walks(rng):
    mu = np.empty((T, K)); mu[0] = rng.normal(THETA, SIGMA_STAT, size=K)
    for t in range(1, T): mu[t] = LAMBDA * mu[t - 1] + (1.0 - LAMBDA) * THETA + rng.normal(0.0, SIGMA_INNOV, size=K)
    return mu


def _walks_pass(mu):
    best = mu.argmax(axis=1)
    if (np.bincount(best, minlength=K) / T < MIN_FRAC_BEST).any(): return False
    run = max_run = 1
    for t in range(1, T):
        run = run + 1 if best[t] == best[t - 1] else 1; max_run = max(max_run, run)
    return max_run <= MAX_RUN_BEST


def simulate_restless_bandit(seed):
    """One schedule drawn with np.random.default_rng(seed).

    Returns:
        dict: mu (T, K) latent means; rewards (T, K) continuous rewards of every arm; rewards_bin (T, K) int8, reward above the arm's mean
            over the 200 trials; arm_means (K,); best_arm (T,); attempt (number of walk draws).
    """
    rng = np.random.default_rng(seed); mu = _sample_walks(rng); attempt = 1
    while not _walks_pass(mu): mu = _sample_walks(rng); attempt += 1
    rewards = rng.normal(mu, SIGMA_REWARD); arm_means = rewards.mean(axis=0)
    return {"mu": mu, "rewards": rewards, "rewards_bin": (rewards > arm_means[None, :]).astype(np.int8), "arm_means": arm_means,
            "best_arm": mu.argmax(axis=1), "attempt": attempt}
