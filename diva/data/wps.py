"""Within-participant splits: hold out part of every participant's scored trials so that step-1 embeddings can be evaluated on unseen
trials of the same participants (Supplementary Fig. S1). Inputs are unchanged; the train targets mask the held-out trials with -100 and
the test targets mask the training trials.
  temporal: the last 20 % of the scored trials of every block (restless bandit, Dezfouli, simulated data)
  block:    20 % of a participant's blocks with scored trials, drawn with `rng` (two-armed bandit, horizon task), or `n_blocks` of them
"""
import numpy as np

__all__ = ["split"]


def split(c, mode, rng=None, frac=0.2, n_blocks=None):
    """Train / test targets of a within-participant split.

    Args:
        c (np.ndarray): Targets (P, blocks, T) or (P, T); -100 = not scored.
        mode (str): "temporal" or "block".
        rng (np.random.Generator): Block draws (mode "block"); consumed participant by participant.
        frac (float): Held-out fraction.
        n_blocks (int, optional): Fixed number of held-out blocks per participant instead of `frac`.

    Returns:
        tuple: c_train, c_test (shape and dtype of c), test_mask (bool, shape of c).
    """
    c2 = c if c.ndim == 3 else c[:, None]; valid = c2 >= 0; test = np.zeros_like(valid)
    for i in range(c2.shape[0]):
        if mode == "block":
            vb = np.where(valid[i].any(1))[0]
            tb = rng.choice(vb, n_blocks or max(1, int(round(frac * len(vb)))), replace=False); test[i, tb] = valid[i, tb]
        else:
            for b in range(c2.shape[1]):
                vt = np.where(valid[i, b])[0]
                if len(vt): test[i, b, vt[-max(1, int(round(frac * len(vt)))):]] = True
    train = valid & ~test; sq = (lambda x: x) if c.ndim == 3 else (lambda x: x[:, 0])
    return sq(np.where(train, c2, -100).astype(c.dtype)), sq(np.where(test, c2, -100).astype(c.dtype)), sq(test)
