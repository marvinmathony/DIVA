"""Generative cross-task transfer (Fig. 4f, Table S3 4f): results/multitask/generative/regret_per_participant.csv.

Model: the step-1 CPRNN, task embedding and participant embeddings z of the two-task full-cohort DIVA (two-armed + restless bandit; the
horizon task is never seen), seed chosen by the canonical rule (lowest inner-CV validation loss; seed 401 of 15). For each of 100 two-armed
schedules drawn from the design distribution (diva.simulate.two_armed.simulate_two_armed_bandit(e), e = 0..99) the CPRNN, conditioned on each
participant's z, plays all 30 blocks (state restarted from z at every block, choices sampled from the softmax over the two arms with a
torch.Generator seeded e * 9973 + 11, all participants in one batch); regret = max arm reward - obtained reward, averaged over trials and
schedules (regret_2armed_diva). Observed: session-1 two-armed regret (regret_2armed_observed) and the first-free-choice regret of the horizon
games of both sessions (all games, short, long), as in the source study's design.

Inputs:  runs/multitask/s2/full_z3/diva/seed_S (config.json, frozen_decoder/policy_model.pt), data/raw task CSVs.
Compute: GPU or CPU, about 1 min. The published values were rolled out on an NVIDIA V100 and are reproduced exactly there; torch's
         multinomial sampling depends on the device (H100: differences up to 0.007; CPU: a different Monte-Carlo draw, r = 0.99).
Usage:   python analysis/multitask/generative.py [--out results/multitask] [--seed S] [--device cuda]
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from diva.evaluate import load_step1
from diva.paths import RAW, RUNS
from diva.simulate.two_armed import simulate_two_armed_bandit
from analysis.multitask.common import MT, participants

__all__ = ["canonical_seed", "roll_two_armed", "diva_regret", "observed_regret", "main"]

POOL, N_ENV, A, REWARD_MAX = RUNS / "multitask" / "s2" / "full_z3" / "diva", 100, 4, 100.0

def canonical_seed(pool=POOL):
    """Seed of the run with the lowest inner-CV validation loss (config.json cv_val_loss)."""
    runs = sorted(pool.glob("seed_*")); return int(min(runs, key=lambda d: json.load(open(d / "config.json"))["cv_val_loss"]).name[5:])

@torch.no_grad()
def roll_two_armed(m, z, env, seed, gen):
    """Rewards of one two-armed schedule played by the step-1 CPRNN.

    Args:
        m (Step1Model): step-1 model (decoder, task embedding).
        z (torch.Tensor): participant embeddings (participant, z_dim).
        env (torch.Tensor): rewards (block, trial, 2).
        seed (int): seed of the sampling generator.
        gen (torch.Generator): generator on the model's device.
    Returns:
        torch.Tensor: obtained rewards (participant, block, trial).
    """
    M, (nb, bl, _) = z.shape[0], env.shape; dev = z.device
    temb = m.task_embedding.weight[0].unsqueeze(0).expand(M, -1); h0 = m.decoder.z2h0(z).unsqueeze(0).contiguous()
    rew, ar = torch.empty(M, nb, bl, device=dev), torch.arange(M, device=dev); gen.manual_seed(seed)
    for b in range(nb):
        h, prev = h0.clone(), torch.cat([torch.zeros(M, 5, device=dev), temb], -1)
        for t in range(bl):
            logits, h = m.decoder(prev.unsqueeze(1), z, hidden=h)
            arm = torch.multinomial(F.softmax(logits[:, 0, :2], -1), 1, generator=gen).squeeze(1)
            r = env[b, t][arm]; rew[:, b, t] = r
            prev = torch.cat([F.one_hot(arm, A).float(), (r / REWARD_MAX).unsqueeze(1), temb], -1)
    return rew

def diva_regret(run, device):
    """Expected two-armed regret per participant (participant,) float64, marginalised over N_ENV schedules and choice noise."""
    m = load_step1(run, device=device); z = m.encoder.embed.weight.detach(); gen = torch.Generator(device=device); acc = np.zeros(z.shape[0])
    for e in range(N_ENV):
        env = torch.as_tensor(simulate_two_armed_bandit(e)["rewards"], device=device)
        acc += (env.max(-1).values.unsqueeze(0) - roll_two_armed(m, z, env, e * 9973 + 11, gen)).mean(dim=(1, 2)).cpu().numpy()
    return acc / N_ENV

def observed_regret(subids):
    """Session-1 two-armed regret (float64) and horizon first-free-choice regret, all / short / long games (float32), per participant."""
    ab = pd.read_csv(RAW / "final2armedBanditSession1.csv")
    r1 = {int(s): float((g[["reward1", "reward2"]].values.astype(float).max(1) - g.reward.values).mean()) for s, g in ab.groupby("ID")}
    hz = pd.concat([pd.read_csv(RAW / f"finalHorizonSession{s}.csv") for s in (1, 2)], ignore_index=True).dropna(subset=["chosen"])
    h = {}
    for s, g in hz[hz.trial == 5].groupby("ID"):
        reg = g[["reward1", "reward2"]].values.max(1) - g.reward.values; short = g.Horizon.values == 5
        h[int(s)] = (reg.mean(), reg[short].mean() if short.any() else np.nan, reg[~short].mean() if (~short).any() else np.nan)
    names = ("regret_horizon", "regret_horizon_short", "regret_horizon_long")
    out = {k: np.array([h.get(int(s), (np.nan,) * 3)[j] for s in subids], np.float32) for j, k in enumerate(names)}
    return np.array([r1.get(int(s), np.nan) for s in subids]), out

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(MT)); ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); a = ap.parse_args(argv)
    sub = participants().subid.values; r1, hz = observed_regret(sub); out = Path(a.out) / "generative"; out.mkdir(parents=True, exist_ok=True)
    r4 = diva_regret(POOL / f"seed_{a.seed or canonical_seed()}", torch.device(a.device))
    pd.DataFrame(dict(subid=sub, regret_2armed_observed=r1, regret_2armed_diva=r4, **{k: v.astype(float) for k, v in hz.items()})).to_csv(
        out / "regret_per_participant.csv", index=False)

if __name__ == "__main__":
    main()
