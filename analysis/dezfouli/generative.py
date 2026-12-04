"""Perseveration in observed and DIVA-simulated behaviour (Fig. 3c): results/dezfouli/generative/perseveration.csv.

Observed: within-block probability of repeating the previous choice (Methods, Eq. perseverance) from each participant's choices.
Env.+noise marginalised: the step-1 CPRNN of the canonical full-cohort DIVA model (d_z = 8, seed 412), conditioned on the participant's
step-1 embedding, plays 100 reward schedules drawn from the task's generative rules (diva.simulate.dezfouli, the participant's own block
lengths; schedule k of participant i uses seed 20,000,000 i + k), one roll-out per schedule with choices sampled from the policy (torch
generator seeded 505 + i); the statistic is averaged over the 100 roll-outs. The CPRNN restarts from z2h0(z) at every block, and its input is
(previous choice, previous reward), zero on a block's first trial.

Inputs:  runs/dezfouli/full_z8/diva/seed_412 (config.json, frozen_decoder/policy_model.pt, step1_z_lookup.npy; seed from
         experiments/dezfouli/hyperparameters/canonical/diva_choice.json),
         data/processed/dezfouli_all101_fix/{c_train.npy, df_train.csv}.
Compute: GPU about 1 min (the published values were drawn on a GPU; the torch sampling stream differs on CPU), CPU about 3 min.
Usage:   python analysis/dezfouli/generative.py [--out results/dezfouli/generative] [--device cuda] [--n_participants k (first k only, quick check)]
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from diva.evaluate import load_step1
from diva.paths import DATA, RESULTS, ROOT, RUNS
from diva.simulate.dezfouli import simulate_dezfouli_bandit

__all__ = ["observed_perseveration", "rollout_perseveration", "main"]

SEED = json.load(open(ROOT / "experiments/dezfouli/hyperparameters/canonical/diva_choice.json"))["selected_seed"]   # 412
N_ENVS = 100

def observed_perseveration(c):
    """Within-block repeat probability of the observed choices.

    Args:
        c (np.ndarray): choices (participant, block, trial), -100 = padding.

    Returns:
        np.ndarray: float32 (participant,).
    """
    valid = c >= 0; stay = (c[:, :, 1:] == c[:, :, :-1]) & valid[:, :, 1:]
    return (stay.sum((1, 2)) / np.maximum(valid[:, :, 1:].sum((1, 2)), 1)).astype(np.float32)

@torch.no_grad()
def rollout_perseveration(z, envs, decoder, block_lengths, gen):
    """Repeat probability of B independent CPRNN roll-outs with a fixed z [analyze_dezfouli_three_regressions.rollout_idrnn_batch].

    Args:
        z (np.ndarray): embedding (z_dim,).
        envs (np.ndarray): rewards of both arms per roll-out (B, block, trial, 2).
        decoder (diva.models.CPRNN): step-1 CPRNN.
        block_lengths (np.ndarray): trials per block (block,).
        gen (torch.Generator): sampling generator on the model's device.

    Returns:
        np.ndarray: float32 (B,).
    """
    dev = gen.device; B = envs.shape[0]
    envs = torch.as_tensor(envs, dtype=torch.float32, device=dev); z = torch.as_tensor(z, dtype=torch.float32, device=dev).unsqueeze(0).expand(B, -1).contiguous()
    stay, n_opp = torch.zeros(B, device=dev), 0
    for b, T in enumerate(int(t) for t in block_lengths):
        if T == 0: continue
        h, x, prev = decoder.z2h0(z).unsqueeze(0), torch.zeros(B, 1, 2, device=dev), None
        for t in range(T):
            logits, h = decoder(x, z, hidden=h)
            arm = torch.multinomial(F.softmax(logits[:, 0], dim=-1), num_samples=1, generator=gen).squeeze(-1)
            r = envs[torch.arange(B, device=dev), b, t, arm]
            if prev is not None: stay += (arm == prev).float(); n_opp += 1
            prev, x = arm, torch.stack([arm.float(), r.round()], dim=-1).unsqueeze(1)
    return (stay / max(n_opp, 1)).cpu().numpy()

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--out", default=str(RESULTS / "dezfouli" / "generative"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--n_participants", type=int, default=None)
    a = ap.parse_args(argv); dev = torch.device(a.device); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = DATA / "processed" / "dezfouli_all101_fix"; c = np.load(d / "c_train.npy"); diag = pd.read_csv(d / "df_train.csv")
    run = RUNS / "dezfouli" / "full_z8" / "diva" / f"seed_{SEED}"
    decoder, Z = load_step1(run, device=dev).decoder, np.load(run / "step1_z_lookup.npy").astype(np.float32)
    lengths = (c >= 0).sum(2)                                                                   # (participant, block)
    n = a.n_participants or len(c); sim = np.full(n, np.nan, np.float32)
    for i in range(n):
        envs = np.stack([simulate_dezfouli_bandit(20_000_000 * i + k, lengths[i])[0] for k in range(N_ENVS)])
        gen = torch.Generator(device=dev); gen.manual_seed(505 + i)
        sim[i] = rollout_perseveration(Z[i], envs, decoder, lengths[i], gen).mean()
    pd.DataFrame(dict(subid=diag.subid[:n], diag=diag.diag[:n], perseveration_observed=[str(v) for v in observed_perseveration(c)[:n]],
                      perseveration_env_noise_marg=[str(v) for v in sim])).to_csv(out / "perseveration.csv", index=False)

if __name__ == "__main__":
    main()
