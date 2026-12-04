"""Within-participant splits (Fig. S1, Supplementary Section 1) -> results/{synthetic,dezfouli,multitask}/within_participant/.

Every model of the within-participant arm (experiments/<dataset>/README.md, "Within-participant-split step-1 arm") is scored on the held-out
trials of the participants it was trained on: the step-1 model (CPRNN conditioned on the participant's own embedding, step1_z_lookup.npy),
the same CPRNN with z = 0, and the unconstrained RNN of the same seed; the CPRNN restarts from z2h0(z) at every block. NLL per held-out trial.

Splits (data directories wps/<split> written by experiments/<dataset>/prepare_data.py; runs RUNS/wps/<split>/{diva,rnn}/seed_*):
  synthetic  synth_d0, d2, d5, d10, d17 (last 40 of 200 trials)          -> synthetic/within_participant/per_participant_nll.csv
  dezfouli   dezfouli (last 20 % of each block), dezfouli_block (2 of 12)  -> dezfouli/within_participant/{last20,heldout_blocks}_per_participant_nll.csv,
                                                                             heldout_blocks_by_position.csv (trials 1-10, 11-50, >50 of a held-out block)
  multitask  t0, t1, t2 (two-armed, restless, horizon; data root --data_multitask)
                                                                          -> multitask/within_participant/per_participant_nll.csv (tasks combined, weighted by
                                                                             held-out trials), per_task_per_participant_nll.csv, horizon_by_position.csv,
                                                                             horizon_first_free_choice_per_participant_nll.csv
Per-seed tables are kept in RUNS/within_participant/{split}_seed{S}.csv (the per-task table is aggregated from them).
Compute: CPU, about 2 min for everything (forward passes only).

Usage: python analysis/within_participant.py [--runs RUNS] [--data data/processed] [--data_multitask data/processed/multitask] [--out results]
"""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch, torch.nn.functional as F

from diva.evaluate import load_run, load_step1
from diva.paths import DATA, RESULTS, RUNS

__all__ = ["SPLITS", "TASKS", "load_split", "logits", "per_participant", "evaluate_split", "block_positions", "horizon_positions"]

SPLITS = {"synthetic": [f"synth_d{d}" for d in (0, 2, 5, 10, 17)], "dezfouli": ["dezfouli", "dezfouli_block"], "multitask": ["t0", "t1", "t2"]}
TASKS = {"t0": "two_armed", "t1": "restless", "t2": "horizon"}
REN = dict(idrnn_step1="step1_model", cp_rnn="CPRNN", vanilla="RNN", nvalid="n_trials")


def load_split(data_dir):
    """Held-out arrays of one split: inputs (P, block, trial, d), targets (P, block, trial) with -100 = not held out, task ids or None, subids."""
    d = Path(data_dir); X, c = torch.from_numpy(np.load(d / "xin_test.npy")).float(), torch.from_numpy(np.load(d / "c_test.npy")).float()
    if X.dim() == 3: X, c = X[:, None], c[:, None]
    tid = torch.from_numpy(np.load(d / "task_ids_per_block.npy")).long() if (d / "task_ids_per_block.npy").exists() else None
    sub = pd.read_csv(d / "df_train.csv"); sub = sub["subid" if "subid" in sub.columns else "session"].unique()
    return X, c, tid, (sub if len(sub) == X.shape[0] else np.arange(X.shape[0]))


@torch.no_grad()
def logits(diva_dir, rnn_dir, X, tid):
    """Policy logits (P, block, trial, A) of the step-1 model (own embedding), its CPRNN (z = 0) and the RNN of one seed."""
    s1 = load_step1(diva_dir, task_ids=tid); z = torch.from_numpy(np.load(Path(diva_dir) / "step1_z_lookup.npy")).float()
    blk = lambda zz: torch.stack([s1.decoder(s1.append_task(X[:, b], b), zz)[0] for b in range(X.shape[1])], 1)
    rnn = load_run(rnn_dir, "rnn", task_ids=tid); lr = rnn(X if X.shape[1] > 1 else X[:, 0])[0]
    return dict(idrnn_step1=blk(z), cp_rnn=blk(torch.zeros_like(z)), vanilla=lr if lr.dim() == 4 else lr[:, None])


def per_participant(lg, c, mask=None):
    """NLL per scored trial of every participant (P,) float32 and the number of scored trials (P,); mask restricts the scored trials."""
    valid = (c >= 0) if mask is None else mask; ll = F.log_softmax(lg, -1).gather(-1, c.clamp(min=0).long().unsqueeze(-1)).squeeze(-1) * valid
    n = valid.reshape(c.shape[0], -1).sum(1); return (-ll.reshape(c.shape[0], -1).sum(1) / n.float()).numpy(), n.numpy().astype(int)


def evaluate_split(name, data_dir, runs, seed_dir):
    """Per-seed tables (written to seed_dir) and the seed-averaged per-participant table of one split (index subid)."""
    X, c, tid, sub = load_split(data_dir); frames = []
    for rd in sorted((Path(runs) / "wps" / name / "diva").glob("seed_*")):
        lg = logits(rd, Path(runs) / "wps" / name / "rnn" / rd.name, X, tid); res = {k: per_participant(v, c) for k, v in lg.items()}
        df = pd.DataFrame(dict(subid=sub, seed=int(rd.name[5:]), **{k: v[0] for k, v in res.items()}, nvalid=res["idrnn_step1"][1]))
        df.to_csv(Path(seed_dir) / f"{name}_seed{rd.name[5:]}.csv", index=False); frames.append(df)
    mg = pd.concat(frames); ps = mg.groupby("subid")[["idrnn_step1", "cp_rnn", "vanilla", "nvalid"]].mean(); ps["n_seeds"] = mg.groupby("subid").seed.nunique()
    return ps


def block_positions(data_dir, runs, name="dezfouli_block"):
    """Seed-averaged NLL of held-out-block trials by position inside the block (1-10, 11-50, >50), per participant [eval_wps_context_check.py]."""
    X, c, tid, sub = load_split(data_dir); acc = {k: 0 for k in ("idrnn_step1", "cp_rnn", "vanilla")}; rds = sorted((Path(runs) / "wps" / name / "diva").glob("seed_*"))
    for rd in rds:
        for k, v in logits(rd, Path(runs) / "wps" / name / "rnn" / rd.name, X, tid).items():
            acc[k] = acc[k] - F.log_softmax(v, -1).gather(-1, c.clamp(min=0).long().unsqueeze(-1)).squeeze(-1) / len(rds)
    nll, te = {k: v.numpy() for k, v in acc.items()}, (c >= 0).numpy(); N = te.shape[0]; pos = te.cumsum(-1) * te; rows = []
    for lbl, m in (("1–10", (pos >= 1) & (pos <= 10)), ("11–50", (pos >= 11) & (pos <= 50)), (">50", pos > 50)):
        n = m.reshape(N, -1).sum(1); per = {k: (v * m).reshape(N, -1).sum(1) / np.maximum(n, 1) for k, v in nll.items()}
        gap = ((nll["vanilla"] - nll["idrnn_step1"]) * m).reshape(N, -1).sum(1) / np.maximum(n, 1)
        rows.append(pd.DataFrame(dict(subid=sub, position=lbl, n_trials=n, step1_model=per["idrnn_step1"], CPRNN=per["cp_rnn"], RNN=per["vanilla"], gap_rnn_minus_step1=gap)))
    return pd.concat(rows)


def horizon_positions(data_dir, runs, name="t2"):
    """Horizon split scored by free-choice position (first, first of six-choice games, choices 2-6, all) per participant [eval_wps_horizon_position.py]."""
    X, c, tid, sub = load_split(data_dir); valid = c >= 0; pos = valid.cumsum(-1) * valid; h6 = (valid.sum(-1, keepdim=True) == 6).expand_as(valid)
    masks = {"first": pos == 1, "first_h6": (pos == 1) & h6, "later": pos >= 2, "all": valid}; frames = []
    for rd in sorted((Path(runs) / "wps" / name / "diva").glob("seed_*")):
        lg = logits(rd, Path(runs) / "wps" / name / "rnn" / rd.name, X, tid)
        for pk, m in masks.items():
            res = {k: per_participant(v, c, m) for k, v in lg.items()}
            frames.append(pd.DataFrame({"seed": int(rd.name[5:]), "position": pk, "subid": np.arange(c.shape[0]), **{k: v[0] for k, v in res.items()},
                                        "nvalid": res["vanilla"][1]}))
    ps = pd.concat(frames).groupby(["position", "subid"])[["idrnn_step1", "cp_rnn", "vanilla", "nvalid"]].mean().reset_index(); ps["subid"] = sub[ps.subid.values]
    return ps


def combine(parts):
    """Tasks combined per participant, weighted by held-out trials (participants present in every part)."""
    common = sorted(set.intersection(*[set(p.index) for p in parts])); n = sum(p.loc[common, "nvalid"] for p in parts)
    out = pd.DataFrame({k: sum(p.loc[common, k] * p.loc[common, "nvalid"] for p in parts) / n for k in ("idrnn_step1", "cp_rnn", "vanilla")}, index=common)
    return out, n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(RUNS)); ap.add_argument("--data", default=str(DATA / "processed"))
    ap.add_argument("--data_multitask", default=str(DATA / "processed" / "multitask")); ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args(); torch.set_num_threads(1); O = Path(a.out); sd = Path(a.runs) / "within_participant"; sd.mkdir(parents=True, exist_ok=True)
    for ds in SPLITS: (O / ds / "within_participant").mkdir(parents=True, exist_ok=True)
    root = lambda name: Path(a.data_multitask if name in TASKS else a.data) / "wps" / name
    ps = {name: evaluate_split(name, root(name), a.runs, sd) for names in SPLITS.values() for name in names}

    syn = pd.concat([ps[n].reset_index().assign(dataset=int(n[7:])) for n in SPLITS["synthetic"]]).rename(columns=dict(subid="agent", **REN))
    syn[["dataset", "agent", "step1_model", "CPRNN", "RNN", "n_trials", "n_seeds"]].to_csv(O / "synthetic/within_participant/per_participant_nll.csv", index=False)
    for n, f in (("dezfouli", "last20"), ("dezfouli_block", "heldout_blocks")):
        ps[n].reset_index().rename(columns=REN).to_csv(O / f"dezfouli/within_participant/{f}_per_participant_nll.csv", index=False)
    block_positions(root("dezfouli_block"), a.runs).to_csv(O / "dezfouli/within_participant/heldout_blocks_by_position.csv", index=False)

    comb, n = combine([ps[t] for t in TASKS]); comb["nvalid"] = n
    comb.rename_axis("subid").reset_index().rename(columns=REN).to_csv(O / "multitask/within_participant/per_participant_nll.csv", index=False)
    rd = lambda t: pd.concat([pd.read_csv(p, float_precision="round_trip") for p in sorted(sd.glob(f"{t}_seed*.csv"))])
    pt = []
    for t, task in TASKS.items():
        mg = rd(t); p = mg.groupby("subid")[["idrnn_step1", "cp_rnn", "vanilla", "nvalid"]].mean(); p["n_seeds"] = mg.groupby("subid").seed.nunique()
        pt.append(p.reset_index().assign(task=task))
    pd.concat(pt).rename(columns=REN)[["task", "subid", "step1_model", "CPRNN", "RNN", "n_trials", "n_seeds"]].to_csv(
        O / "multitask/within_participant/per_task_per_participant_nll.csv", index=False)
    hp = horizon_positions(root("t2"), a.runs)
    hp.rename(columns=REN).to_csv(O / "multitask/within_participant/horizon_by_position.csv", index=False)
    first = hp[hp.position == "first"].set_index("subid")[["idrnn_step1", "cp_rnn", "vanilla", "nvalid"]]                       # main-text horizon convention
    t01 = [pd.concat([pd.read_csv(p) for p in sorted(sd.glob(f"{t}_seed*.csv"))]).groupby("subid")[["idrnn_step1", "cp_rnn", "vanilla", "nvalid"]].mean()
           for t in ("t0", "t1")]
    comb, _ = combine(t01 + [first])
    comb.rename_axis("subid").reset_index().rename(columns=REN).to_csv(O / "multitask/within_participant/horizon_first_free_choice_per_participant_nll.csv", index=False)
