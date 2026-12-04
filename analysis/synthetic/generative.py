"""Regret of the observed choices and of DIVA's environment- and noise-marginalised simulations (Fig. 2e)
-> results/synthetic/generative/regret_dataset{D}.csv (the paper shows D = 107).

regret_observed: mean over the 200 trials of (best arm's reward - obtained reward) in the agent's own reward schedule (training simulation).
regret_env_noise_marg: DIVA's step-1 CPRNN conditioned on the agent's canonical posterior mean mu plays 100 environments drawn from the task's
generator (seed 99 + D, shared by all agents) with policy noise default_rng(k * 7919 + agent + 11) in environment k; mean regret over the 100
roll-outs [analyze_synthetic_three_regressions.py, R1 and R3_idrnn]. At every trial the CPRNN receives its own previous choice and reward.

Inputs: <models>/dataset{D}/diva (default models/synthetic, the published canonical model), data/processed/dataset{D}/{df_train.csv,
rewards_train.npy, true_parameter_values.csv}. Compute: CPU, about 1 min per dataset (the 100 environments are rolled out as one batch).

Usage: python analysis/synthetic/generative.py [--datasets 107] [--models models/synthetic] [--out results/synthetic/generative]
"""
import argparse, os, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd, torch, torch.nn.functional as F

from analysis.synthetic.canonical import canonical_mu
from diva.evaluate import load_run
from diva.paths import DATA, MODELS, RESULTS

__all__ = ["marginal_environments", "observed_regret", "rollout_regret"]


def marginal_environments(seed, T=200, interval=50, N=100):
    """Reward schedules (N, 2, T) float32 of the environment distribution [analyze_synthetic_three_regressions.gen_reward_seq].

    Same environment draws as diva.simulate.synthetic.reward_schedule, but numpy AND Python's random are seeded with `seed` and the
    2 T uniforms of an agent are drawn at once, so the schedules are reproducible (the original analysis used this variant).
    """
    rs, pr = np.random.RandomState(seed), random.Random(seed); rs.dirichlet([1, 1, 1]); out = np.zeros((N, 2, T), np.float32)
    for n in range(N):
        env = rs.choice(["low", "normal", "high"])
        if env == "low": p_high = pr.uniform(0.1, 0.3); p_low = p_high - pr.uniform(0.05, 0.15)
        elif env == "normal": p_high, p_low = 0.8, 0.2
        else: p_high = pr.uniform(0.7, 0.95); p_low = max(0.05, p_high - pr.uniform(0.2, 0.4))
        u = rs.rand(2 * T).reshape(2, T); good = (np.arange(T) % (interval * 2) >= interval).astype(int)   # better arm: 0, then 1, ...
        out[n, good, np.arange(T)] = u[0] < p_high; out[n, 1 - good, np.arange(T)] = u[1] < p_low
    return out


def observed_regret(df, rewards):
    """Mean regret per agent (agent,) of the observed choices; df: trial table (session, trial, c, r), rewards (agent, 2, T)."""
    obs = df.pivot(index="session", columns="trial", values="r").sort_index().to_numpy(dtype=np.float32)
    return (rewards.astype(np.float32).max(axis=1) - obs).mean(axis=1)


@torch.no_grad()
def rollout_regret(decoder, z, envs, agent, offset=11, mult=7919):
    """Mean regret of on-policy CPRNN roll-outs of one agent in every environment.

    Args:
        decoder (CPRNN): step-1 CPRNN.
        z (np.ndarray): the agent's latent (d_z,).
        envs (np.ndarray): environments (K, 2, T).
        agent (int): agent index (enters the policy-noise seeds).
    Returns:
        float: regret averaged over trials and environments.
    """
    K, _, T = envs.shape; rngs = [np.random.default_rng(k * mult + agent + offset) for k in range(K)]
    zt = torch.as_tensor(z, dtype=torch.float32).unsqueeze(0).expand(K, -1); h = decoder.z2h0(zt).unsqueeze(0)
    x, rew = torch.zeros(K, 1, 4), np.zeros((K, T), np.float32)
    for t in range(T):
        logits, h = decoder(x, zt, hidden=h); p = F.softmax(logits[:, 0], dim=-1).numpy()
        arm = np.array([g.choice(2, p=pk) for g, pk in zip(rngs, p)]); rew[:, t] = envs[np.arange(K), arm, t]
        x = torch.zeros(K, 1, 4); x[np.arange(K), 0, arm] = torch.from_numpy(rew[:, t]); x[np.arange(K), 0, 2 + arm] = 1.0   # previous choice and reward
    tot = 0.0
    for k in range(K): tot += (envs[k].max(axis=0) - rew[k]).mean()   # sequential float32 means, as the original
    return tot / K


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=str(MODELS / "synthetic")); ap.add_argument("--data", default=str(DATA / "processed"))
    ap.add_argument("--datasets", type=int, nargs="+", default=[107]); ap.add_argument("--agents", type=int, default=200, help="first n agents (for checks)")
    ap.add_argument("--out", default=str(RESULTS / "synthetic/generative"))
    a = ap.parse_args(); torch.set_num_threads(1); os.makedirs(a.out, exist_ok=True)
    for D in a.datasets:
        dd, md = Path(a.data) / f"dataset{D}", Path(a.models) / f"dataset{D}" / "diva"
        X = np.load(dd / "xin_train.npy")[:a.agents]; mu = canonical_mu(md, X); dec = load_run(md, "diva").decoder; envs = marginal_environments(99 + D)
        alpha = pd.read_csv(dd / "true_parameter_values.csv")["alphaP_list"].values[:len(X)]   # default parser (last digit), as the original
        out = pd.DataFrame(dict(agent=np.arange(len(X)), alpha=alpha,
                                regret_observed=observed_regret(pd.read_csv(dd / "df_train.csv"), np.load(dd / "rewards_train.npy"))[:len(X)].astype(np.float64),
                                regret_env_noise_marg=[rollout_regret(dec, mu[s], envs, s) for s in range(len(X))]))
        out.to_csv(Path(a.out) / f"regret_dataset{D}.csv", index=False)
