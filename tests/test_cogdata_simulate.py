"""Simulators draw exactly what the original simulators drew for the same seeds (reference: md5 of every output array of the original
simulate_dezfouli_bandit.py, simulate_two_armed_bandit.py, simulate_restless_bandit.py and sim_Q_data.py for seeds 0-4; the synthetic
reward schedules with Python's `random` seeded to 1000 + seed, 20 agents).

Run: python tests/test_cogdata_simulate.py (or pytest).
"""
import hashlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from diva.simulate import dezfouli, restless, synthetic, two_armed

REF = pd.read_csv(Path(__file__).parent / "reference" / "cogdata_simulators_md5.csv").set_index(["simulator", "seed", "output"])["md5"]


def _md5(x): b = io.BytesIO(); np.save(b, np.asarray(x)); return hashlib.md5(b.getvalue()).hexdigest()


def test_bandits():
    for s in range(5):
        out = dict(zip(("rewards", "good_arm", "good_prob"), dezfouli.simulate_dezfouli_bandit(s, np.random.default_rng(s).integers(6, 203, 12))))
        for name, d in (("dezfouli", out), ("two_armed", two_armed.simulate_two_armed_bandit(s)), ("restless", restless.simulate_restless_bandit(s))):
            assert {k for (sim, seed, k) in REF.index if sim == name and seed == s} == set(d)
            for k, x in d.items(): assert _md5(x) == REF[(name, s, k)], (name, s, k)


def test_synthetic():
    for s in range(5):
        rw, _ = synthetic.reward_schedule(s, N=20, py_seed=1000 + s); assert _md5(rw) == REF[("synthetic_rewards", s, "rewards")]
        par = synthetic.parameters(s, N=20); assert _md5(par["alphaP_list"].tolist()) == REF[("synthetic_params", s, "alpha")]
        c, r, p = synthetic.simulate_fq(rw, par["alphaP_list"].tolist(), par["beta_list"].tolist(), seed=s); xin, oh = synthetic.inputs(c, r)
        for k, x in zip(("c", "r", "p", "xin", "choice_one_hot"), (c, r, p, xin, oh)): assert _md5(x) == REF[("synthetic_agents", s, k)], (s, k)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok  ", k)
