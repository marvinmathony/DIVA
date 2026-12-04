"""Reward schedules of the multi-task two-armed bandit (task 0) for generative roll-outs (Fig. 4f); Fan et al. / Gershman design with the
generative parameters of the source study, scale calibrated to the real schedule (overall mean about 47, SD about 23).

30 blocks of 10 trials with a new pair of arms per block. Block condition uniform over SS / SF / FS / FF (stable / fluctuating arms). Block
baseline ~ N(47, 24); second arm offset by +-clip(N(8, 2), 0.5, 15). Fluctuating arms follow a Gaussian random walk (SD 2), stable arms are
constant; walks are redrawn (up to 100 times) until the block-mean difference is <= 15 and both means stay in [1, 95]. Rewards =
round(mean + N(0, 1)) clipped to [1, 95].
"""
import numpy as np

__all__ = ["N_BLOCKS", "BLOCK_LEN", "CONDS", "simulate_two_armed_bandit"]

N_BLOCKS, BLOCK_LEN, A = 30, 10, 2
SIGMA_OBS, SIGMA_WALK, DELTA_MEAN, DELTA_SD, MAX_DIFF = 1.0, 2.0, 8.0, 2.0, 15.0
MU_BASE, SD_BASE, REWARD_LO, REWARD_HI = 47.0, 24.0, 1.0, 95.0
CONDS = ("SS", "SF", "FS", "FF")


def _sample_block(rng, cond):
    delta = np.clip(rng.normal(DELTA_MEAN, DELTA_SD), 0.5, MAX_DIFF); sign = rng.choice([-1.0, 1.0])
    mu1 = rng.normal(MU_BASE, SD_BASE); mu2 = mu1 + sign * delta
    f1, f2 = cond[0] == "F", cond[1] == "F"
    for _ in range(100):
        m1 = mu1 + (np.cumsum(rng.normal(0, SIGMA_WALK, BLOCK_LEN)) if f1 else np.zeros(BLOCK_LEN))
        m2 = mu2 + (np.cumsum(rng.normal(0, SIGMA_WALK, BLOCK_LEN)) if f2 else np.zeros(BLOCK_LEN))
        if abs(m1.mean() - m2.mean()) <= MAX_DIFF and min(m1.min(), m2.min()) >= REWARD_LO and max(m1.max(), m2.max()) <= REWARD_HI: break
    r1 = np.clip(np.round(m1 + rng.normal(0, SIGMA_OBS, BLOCK_LEN)), REWARD_LO, REWARD_HI)
    r2 = np.clip(np.round(m2 + rng.normal(0, SIGMA_OBS, BLOCK_LEN)), REWARD_LO, REWARD_HI)
    return np.stack([r1, r2], -1).astype(np.float32), np.stack([m1, m2], -1).astype(np.float32)


def simulate_two_armed_bandit(seed):
    """One schedule drawn with np.random.default_rng(seed): {rewards (30, 10, 2) float32, true_means (30, 10, 2) float32, cond (30,) int32}."""
    rng = np.random.default_rng(seed)
    rewards, means, cond = np.zeros((N_BLOCKS, BLOCK_LEN, A), np.float32), np.zeros((N_BLOCKS, BLOCK_LEN, A), np.float32), np.zeros(N_BLOCKS, np.int32)
    for b in range(N_BLOCKS):
        cond[b] = int(rng.integers(len(CONDS))); rewards[b], means[b] = _sample_block(rng, CONDS[cond[b]])
    return {"rewards": rewards, "true_means": means, "cond": cond}
