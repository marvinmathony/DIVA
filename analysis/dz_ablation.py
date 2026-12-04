"""d_z ablation of every dataset (Figs. S9, S10): results/{synthetic,dezfouli,multitask}/dz_ablation/*.csv.

Only DIVA is retrained with d_z = k (all other hyper-parameters as published); the RNN, the cognitive models and the data are those of the
main analyses. Subcommands (--out = results root; files go to <out>/<dataset>/dz_ablation/):

  nll        held-out likelihoods (Fig. S10)                                                          CPU, seconds
             dezfouli:  per-fold padded DIVA pools runs/dezfouli/heldout_z{k}/diva (10 seeds per fold), tau sweeps runs/eval/dezfouli/heldout_z{k}/,
                        leave-one-fold-out tau*, seed means (analysis/dezfouli/heldout_nll.py); RNN and best hier. from
                        results/dezfouli/heldout_nll/per_participant_nll.csv
             multitask: per-task padded DIVA pools runs/multitask/t{t}/heldout_z{k}/diva (5 seeds per fold; k = 3: the first 5 seeds), tau
                        sweeps runs/eval/multitask/t{t}/heldout_z{k}/ (horizon task: first free choice of every game), tau* leave-one-fold-out per task,
                        seed means per task pooled over the three tasks weighted by each participant's number of scored trials
                        (analysis/multitask/heldout_nll.py); RNN = the per-task RNN of the same 5 seeds (rnn column of the evaluations);
                        best hier. from runs/multitask/cognitive (experiments/multitask/fit_cognitive.py)
             synthetic: full-cohort pools runs/synthetic/dataset{D}/full_z{k}/diva (seeds 200-600) and the canonical RNN of the same seeds,
                        untempered evaluation of the 200 test agents runs/eval/synthetic/dataset{D}/full_z{k}/seed{S}.csv; NLL summed over the 200
                        trials, mean over seeds and agents; cognitive models and true model from runs/synthetic/cognitive/ds{D}_full.csv
  synthetic  decoding on the simulated data (Fig. S9a-c), canonical pools, seeds 200-600                CPU, about 10 min
             alpha_decoding.csv: per seed, time-averaged step-2 posterior mean of the 200 test agents (and RNN hidden state), standardised and
                        projected to k PCs fitted on the 200 training agents, LOO ridge regression of alpha (analysis/synthetic/alpha_decoding.py);
                        r_pc1 = Pearson r of alpha with the first projected component
             env_decoding.csv: canonical seed per dataset and d_z (lowest training loss, diva.selection.canonical.pick_seed), environment
                        condition decoded from DIVA z, CPRNN h and RNN h (PCA to k) of the training agents (analysis/synthetic/environment_decoding.py)
             step1_alpha_r2_training_agents.csv: LOO ridge R^2 of alpha from the step-1 embeddings of the 200 training agents
  multitask_pc1      pc1_correlations.csv, rnn_pc1_reference.csv (Fig. S9f): pooled-PCA axis of the 10 full-cohort 3-task seeds per d_z
                     (runs/multitask/t012/full_z{k}/diva; analysis/multitask/pc1_axis.py), r with working memory and overall switch rate   CPU, seconds
  multitask_readout  wm_readout.csv (Fig. S9e): LOO R^2 of the working-memory composite, DIVA vs. RNN session-1 hidden state (PCA to k),
                     B = 500 training-set bootstrap, permutation p; --dz k writes <--parts>/wm_readout_dz{k}.csv, merged when all d_z exist
                     CPU, about 30 min per d_z (one core; run the d_z as parallel jobs)
             Multi-task inputs: runs/multitask/representations/t012_rnn_h_s1.npy (analysis/multitask/representations.py),
             results/multitask/traits/trait_targets.csv, data/processed/multitask (switch rates), data/raw (cohort).
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from pingouin import bayesfactor_pearson
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from analysis.dezfouli.heldout_nll import diva_columns, read_eval
import analysis.multitask.common as mtc
import analysis.multitask.heldout_nll as mt
from analysis.multitask.pc1_axis import pc1, rr
from analysis.synthetic.alpha_decoding import loo_ridge
from analysis.synthetic.environment_decoding import cv_accuracy, env_labels, representations
from diva.evaluate import lofo_tau
from diva.paths import DATA, RESULTS, ROOT, RUNS
from diva.selection.canonical import pick_seed

__all__ = ["dezfouli_nll", "multitask_nll", "synthetic_nll", "synthetic_decoding", "multitask_stack", "multitask_readout", "multitask_pc1", "main"]

DZ = dict(synthetic=[1, 2, 3, 5, 8], dezfouli=[1, 2, 3, 5, 8, 10, 12], multitask=[1, 2, 3, 5, 8])
DZ_MT_READOUT = [1, 2, 3, 5, 8, 10, 12, 15]
POP = list(range(100, 110))
SYN_SEEDS = [200, 300, 400, 500, 600]

def dezfouli_nll():
    """Per-participant held-out NLL per trial of DIVA and CPRNN at every d_z (101 rows)."""
    t = pd.read_csv(RESULTS / "dezfouli" / "heldout_nll" / "per_participant_nll.csv")[["subid", "diag", "nll_rnn", "nll_best_hier"]]
    for k in DZ["dezfouli"]:
        d = diva_columns(read_eval(f"eval/dezfouli/heldout_z{k}/fold*_seed*.csv"))[0].set_index("subid").loc[t.subid]
        t[f"nll_diva_dz{k}"], t[f"nll_cprnn_dz{k}"] = d.nll_diva.values, d.nll_cprnn.values
    return t

def multitask_nll():
    """Per-participant held-out NLL per trial pooled over the three tasks, DIVA and CPRNN at every d_z (238 rows)."""
    t = None
    for k in DZ["multitask"]:
        evs = {task: mt.read_eval(f"{task}/heldout_z{k}") for task in mt.TASKS}
        tau = lofo_tau(pd.concat([ev.assign(task=task) for task, ev in evs.items()]).rename(columns=dict(diva="nll")), ["task"])
        p = mt.pool({task: mt.per_task(task, ev, {f: tau[(task, f)] for f in sorted(ev.fold.unique())}) for task, ev in evs.items()})
        if t is None: t = p[["subid", "nll_rnn", "nll_best_hier"]].copy()
        t[f"nll_diva_dz{k}"], t[f"nll_cprnn_dz{k}"] = p.nll_diva.values, p.nll_cprnn.values
    return t

def synthetic_nll():
    """Per-dataset held-out NLL summed over the 200 trials (mean over seeds and the 200 test agents) at every d_z (10 rows)."""
    cog = pd.concat([pd.read_csv(RUNS / "synthetic" / "cognitive" / f"ds{D}_full.csv") for D in POP]).groupby(["dataset_id", "model"]).nll_summed.mean().unstack()
    t = pd.DataFrame(dict(dataset=POP))
    for k in DZ["synthetic"]:
        ev = pd.concat([read_eval(f"eval/synthetic/dataset{D}/full_z{k}/seed*.csv").assign(dataset=D) for D in POP], ignore_index=True)
        per = ev[["diva", "cprnn", "rnn"]].mul(ev.nvalid, axis=0).assign(dataset=ev.dataset).groupby("dataset").mean()
        if k == DZ["synthetic"][0]:
            t["nll_rnn"], t["nll_best_hier"], t["nll_true_model"] = per.rnn.values, cog.loc[POP, "best hier."].values, cog.loc[POP, "true model"].values
        t[f"nll_diva_dz{k}"], t[f"nll_cprnn_dz{k}"] = per.diva.values, per.cprnn.values
    return t

def synthetic_decoding(k_list=DZ["synthetic"], seeds=SYN_SEEDS):
    """Simulated-data read-outs of the d_z pools.

    Returns:
        tuple: alpha decoding rows (dz, dataset, arch, seed, r2, r_pc1), environment decoding rows (dz, dataset, seed, model, accuracy),
            step-1 alpha R^2 rows (dz, dataset, seed, r2_z).
    """
    A, E, S1 = [], [], []
    r2 = lambda y, yh: float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
    for k in k_list:
        for D in POP:
            d = DATA / "processed" / f"dataset{D}"; X = {s: torch.from_numpy(np.load(d / f"xin_{s}.npy")).float() for s in ("train", "test")}
            a_tr, a_te = (pd.read_csv(d / f).alphaP_list.values for f in ("true_parameter_values.csv", "true_test_parameter_values.csv"))
            rows = {"diva": [], "rnn": []}
            for s in seeds:
                R = {sp: representations(RUNS / "synthetic" / f"dataset{D}" / f"full_z{k}" / "diva" / f"seed_{s}",
                                         RUNS / "synthetic" / f"dataset{D}" / "full" / "rnn" / f"seed_{s}", X[sp]) for sp in X}
                for arch, tr, te in (("diva", R["train"]["DIVA_z"].mean(1), R["test"]["DIVA_z"].mean(1)),       # RNN: torch time-average, as published
                                     ("rnn", torch.from_numpy(R["train"]["RNN_h"]).mean(1).numpy(), torch.from_numpy(R["test"]["RNN_h"]).mean(1).numpy())):
                    sc = StandardScaler().fit(tr); p = PCA(n_components=min(k, tr.shape[1], len(tr) - 1)).fit(sc.transform(tr)); P = p.transform(sc.transform(te))
                    rows[arch].append(dict(dz=k, dataset=D, arch=arch, seed=s, r2=r2(a_te, loo_ridge(P, a_te)), r_pc1=float(pearsonr(P[:, 0], a_te)[0])))
                z = np.load(RUNS / "synthetic" / f"dataset{D}" / f"full_z{k}" / "diva" / f"seed_{s}" / "step1_z_lookup.npy")
                S1.append(dict(dz=k, dataset=D, seed=s, r2_z=r2(a_tr, loo_ridge(z, a_tr))))
            A += rows["diva"] + rows["rnn"]
            sd = pick_seed(RUNS / "synthetic" / f"dataset{D}" / f"full_z{k}" / "diva")[0]
            sr = json.load(open(ROOT / "experiments/synthetic/hyperparameters/canonical" / f"dataset{D}" / "rnn_choice.json"))["selected_seed"]
            R = representations(RUNS / "synthetic" / f"dataset{D}" / f"full_z{k}" / "diva" / f"seed_{sd}",
                                RUNS / "synthetic" / f"dataset{D}" / "full" / "rnn" / f"seed_{sr}", X["train"])
            for name, model in (("DIVA_z", "diva_z"), ("RNN_h", "rnn_h"), ("CPRNN_h", "cprnn_h")):
                acc = cv_accuracy(R[name].mean(1), env_labels(D), None if name == "DIVA_z" else k)
                E.append(dict(dz=k, dataset=D, seed=sd, model=model, accuracy=float(acc.mean())))
    return pd.DataFrame(A), pd.DataFrame(E), pd.DataFrame(S1)

def multitask_stack(k):
    """Step-1 embeddings of the 10 full-cohort 3-task seeds at d_z = k (seed, participant, k); k = 3 is the published pool."""
    pool = RUNS / "multitask" / "t012" / f"full_z{k}" / "diva"
    return np.stack([np.load(pool / f"seed_{s}" / "step1_z_lookup.npy") for s in mtc.SEEDS])

def multitask_readout(k, traits, rep, first=None):
    """LOO R^2 of the working-memory composite from DIVA's embedding and from the RNN's session-1 hidden state (PCA to k inside every fold),
    seed-averaged predictions, B = 500 training-set bootstrap (analysis/multitask/common.py with read-out dimensionality k; generator =
    child 20 / 21 of SeedSequence(0).spawn(28), the WM units of the published 14-trait x 2-architecture panel).

    Returns:
        dict: one row of wm_readout.csv.
    """
    p, y = mtc.participants(), pd.read_csv(traits).WM_composite.values.astype(float)
    sel = (p.has_s1 == 1).values & np.isfinite(y); seeds = np.random.SeedSequence(0).spawn(28)
    row = dict(dz=k, target="WM_composite", n=int(sel.sum()))
    for (arch, R), sq in zip((("diva", multitask_stack(k)), ("rnn", mtc.load_rep("t012", "rnn_h_s1", rep))), seeds[20:22]):
        c = mtc.canonical_unit([Z[sel] for Z in R], y[sel], zd=k); b = mtc.boot_unit([Z[sel] for Z in R], y[sel], sq, first=first, zd=k)
        row.update({f"{arch}_r2": c["r2"], f"{arch}_sd": float(np.nanstd(b)), f"{arch}_bf": c["bf10_greater"], f"{arch}_perm_p": c["perm_p"]})
    return row

def multitask_pc1(traits, rep, data):
    """Correlations of the pooled-PCA axis (analysis/multitask/pc1_axis.py) of DIVA's embedding (all 238 participants) with working memory
    and the overall switch rate per d_z, and the d_z-independent reference of the RNN's session-1 hidden state.

    Returns:
        tuple: pc1_correlations rows (dz, target, n, r, bf10), rnn_pc1_reference row (n, r_wm_composite, bf10_wm_composite, r_switch_rate).
    """
    p, wm = mtc.participants(), pd.read_csv(traits).WM_composite.values.astype(float); sw_all, sw_hor = mtc.switch_rates(data)
    rows, everyone, has_s1 = [], np.ones(len(p), bool), (p.has_s1 == 1).values
    for k in DZ["multitask"]:
        v = pc1(multitask_stack(k), everyone, sw_hor)[0]
        for target, y in (("WM_composite", wm), ("switch_rate", sw_all)):
            r, n = rr(v, y); rows.append(dict(dz=k, target=target, n=n, r=r, bf10=float(bayesfactor_pearson(r, n))))
    v = pc1(mtc.load_rep("t012", "rnn_h_s1", rep), has_s1, sw_hor)[0]; r, n = rr(v, wm[has_s1])
    ref = dict(n=int(has_s1.sum()), r_wm_composite=r, bf10_wm_composite=float(bayesfactor_pearson(r, n)), r_switch_rate=rr(v, sw_all[has_s1])[0])
    return pd.DataFrame(rows), pd.DataFrame([ref])

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("cmd", choices=["nll", "synthetic", "multitask_pc1", "multitask_readout"])
    ap.add_argument("--out", default=str(RESULTS)); ap.add_argument("--dz", type=int, nargs="+", default=DZ_MT_READOUT)
    ap.add_argument("--first", type=int, default=None); ap.add_argument("--rep", default=str(mtc.REP)); ap.add_argument("--data", default=str(mtc.PROC))
    ap.add_argument("--parts", default=str(RUNS / "multitask" / "dz_wm_readout_parts"), help="per-d_z part files of multitask_readout")
    ap.add_argument("--traits", default=str(RESULTS / "multitask" / "traits" / "trait_targets.csv")); a = ap.parse_args(argv); out = Path(a.out)
    if a.cmd == "nll":
        for ds, f in (("dezfouli", dezfouli_nll), ("multitask", multitask_nll), ("synthetic", synthetic_nll)):
            (out / ds / "dz_ablation").mkdir(parents=True, exist_ok=True); f().to_csv(out / ds / "dz_ablation" / "heldout_nll_dz.csv", index=False)
    elif a.cmd == "synthetic":
        torch.set_num_threads(1); A, E, S1 = synthetic_decoding(); o = out / "synthetic" / "dz_ablation"; o.mkdir(parents=True, exist_ok=True)
        A.to_csv(o / "alpha_decoding.csv", index=False); E.to_csv(o / "env_decoding.csv", index=False)
        S1.sort_values(["dataset", "dz", "seed"], kind="stable").to_csv(o / "step1_alpha_r2_training_agents.csv", index=False)   # dataset-major, as published
    elif a.cmd == "multitask_pc1":
        o = out / "multitask" / "dz_ablation"; o.mkdir(parents=True, exist_ok=True); pc, ref = multitask_pc1(a.traits, a.rep, a.data)
        pc.to_csv(o / "pc1_correlations.csv", index=False); ref.to_csv(o / "rnn_pc1_reference.csv", index=False)
    else:   # multitask_readout: one part file per d_z (run the d_z in parallel jobs), merged into wm_readout.csv when all exist
        o, parts = out / "multitask" / "dz_ablation", Path(a.parts); parts.mkdir(parents=True, exist_ok=True); o.mkdir(parents=True, exist_ok=True)
        for k in a.dz: pd.DataFrame([multitask_readout(k, a.traits, a.rep, a.first)]).to_csv(parts / f"wm_readout_dz{k}.csv", index=False)
        if all((parts / f"wm_readout_dz{k}.csv").exists() for k in DZ_MT_READOUT):
            pd.concat([pd.read_csv(parts / f"wm_readout_dz{k}.csv") for k in DZ_MT_READOUT]).to_csv(o / "wm_readout.csv", index=False)

if __name__ == "__main__":
    main()
