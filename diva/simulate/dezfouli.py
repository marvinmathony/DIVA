"""Reward schedules of the Dezfouli et al. (2019) two-armed bandit for generative roll-outs (Fig. 3c).

12 blocks; in each block one arm is better, with reward probability 0.25, 0.125 or 0.08, the other arm always 0.05; the six (better arm,
probability) pairs appear twice each in random order. Block lengths are not fixed in the task, so the caller passes them (in the paper the
held-out participant's own block lengths).
"""
import numpy as np

__all__ = ["N_BLOCKS", "GOOD_PROBS", "BAD_PROB", "simulate_dezfouli_bandit"]

N_BLOCKS, GOOD_PROBS, BAD_PROB = 12, (0.25, 0.125, 0.08), 0.05


def simulate_dezfouli_bandit(seed, block_lengths):
    """One reward schedule drawn with np.random.default_rng(seed).

    Args:
        seed (int): Generator seed.
        block_lengths (array-like): Trials per block (12,).

    Returns:
        tuple: rewards of both arms (12, max T, 2) float32 (-100 after a block's end), better arm per block (12,) int, its probability (12,).
    """
    block_lengths = np.asarray(block_lengths, dtype=int); rng = np.random.default_rng(seed)
    configs = [(a, p) for a in (0, 1) for p in GOOD_PROBS] * 2; rng.shuffle(configs)
    rewards = np.full((N_BLOCKS, int(block_lengths.max()), 2), -100.0, dtype=np.float32)
    good_arm, good_prob = np.empty(N_BLOCKS, dtype=int), np.empty(N_BLOCKS, dtype=float)
    for b, (arm, p) in enumerate(configs):
        T = int(block_lengths[b]); probs = [BAD_PROB, BAD_PROB]; probs[arm] = p
        rewards[b, :T, 0] = (rng.random(T) < probs[0]).astype(np.float32)
        rewards[b, :T, 1] = (rng.random(T) < probs[1]).astype(np.float32)
        good_arm[b], good_prob[b] = arm, p
    return rewards, good_arm, good_prob
