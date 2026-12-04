"""Cognitive-model checks of the Methods: the fitted prior of the best simplified-data model, and EM with 20 versus 100 iterations.

prior     -> results/synthetic/cognitive/best_hier_prior.csv: final EM prior (m, v) of the best (forgetful Q-learning) hierarchical model per
             dataset 100-109 and outer fold, from RUNS/synthetic/cognitive/ds{D}_fold{F}_best_em.npz (experiments/synthetic/fit_cognitive.py).
em_fit    -> RUNS/em_iterations/{dataset}_{model}_ds{D}_f{F}.csv: the production EM (initialisation, E-step, M-step of diva.cognitive.em.run_em)
             continued to 100 iterations; held-out 500-sample Monte-Carlo marginal NLL (seeds of the production fits) at iterations
             1, 5, 10, 15, 20, 30, 50, 75, 100 [check_em_iterations.py]. One job per dataset, model and outer fold: synthetic (Q, FQ; datasets
             100-109, -D), Dezfouli (qlp, ql) and multi-task (cog_t0..2, ill_t0..2). CPU: 1-8 h per job (84 jobs).
em_summary -> results/synthetic/em_iterations/summary.csv: per dataset, model and iteration k, the change of the held-out NLL per trial from
             iteration 20 to k (paired over participants: mean, s.d., max |.|, one-sample JZS BF10).

Usage: python analysis/synthetic/cognitive.py prior
       python analysis/synthetic/cognitive.py em_fit --dataset synthetic --model FQ --fold 0 -D 100
       python analysis/synthetic/cognitive.py em_summary
"""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
from pingouin import bayesfactor_ttest
from scipy.stats import ttest_1samp

from diva.cognitive.em import map_laplace, marginal_ll
from diva.data.synthetic import DATASETS_POP
from diva.paths import DATA, RESULTS, RUNS

__all__ = ["CHECKPOINTS", "prior", "em_data", "em_fit", "em_summary"]

CHECKPOINTS, N_MC, SEED = [1, 5, 10, 15, 20, 30, 50, 75, 100], 500, 0


def prior(runs, datasets=DATASETS_POP):
    """Final EM prior of the best hierarchical model per dataset and fold (unconstrained: logit alpha, log beta)."""
    rows = []
    for D in datasets:
        for F in range(3):
            e = np.load(Path(runs) / "synthetic" / "cognitive" / f"ds{D}_fold{F}_best_em.npz")
            rows.append(dict(dataset=D, fold=F, m_logit_alpha=e["m"][0], v_logit_alpha=e["v"][0], m_log_beta=e["m"][1], v_log_beta=e["v"][1]))
    return pd.DataFrame(rows)


def em_data(dataset, model, fold, D=-1):
    """Model, training data, test data, test ids, MC seeds and scored trials of one production fit (as experiments/<dataset>/fit_cognitive.py)."""
    if dataset == "synthetic":
        from diva.cognitive.synthetic import MODELS, sessions
        src = DATA / "processed" / f"dataset{D}" / f"fold{fold}"
        (_, D_tr), (te, D_te) = sessions(pd.read_csv(src / "df_train.csv")), sessions(pd.read_csv(src / "df_test.csv"))
        return MODELS[model], D_tr, D_te, np.array(te), SEED + np.arange(len(te)), np.array([(d[0] >= 0).sum() for d in D_te])
    if dataset == "dezfouli":
        from diva.cognitive.dezfouli import MODELS, participants
        from diva.data.dezfouli import load_raw, outer_folds
        raw = load_raw(); tr, te = outer_folds(np.arange(raw["ID"].nunique()))[fold]; D_te = participants(raw, te)
        return MODELS[model], participants(raw, tr), D_te, te, SEED + te.astype(int), np.array([d[2].sum() for d in D_te]).clip(min=1)
    from diva.cognitive.multitask import MODELS, participants
    from diva.data.multitask import cohort, load_raw, outer_folds
    raw = load_raw(); tr, te = outer_folds(cohort(raw)["subid"].values)[fold]; P_tr, P_te = participants(tr, raw), participants(te, raw); k = int(model[-1])
    pick = lambda P: P[k] if k < 2 else P[2]["cog" if model.startswith("cog") else "ill"]
    return MODELS[model], pick(P_tr), pick(P_te), te, SEED + np.arange(len(te)), P_te["nvalid"][k]


def em_fit(dataset, model, fold, D=-1, n_iter=100):
    """EM continued to n_iter iterations with the held-out marginal NLL at CHECKPOINTS (long table, one row per participant and checkpoint)."""
    mod, D_tr, D_te, te, seeds, nvalid = em_data(dataset, model, fold, D)
    m, v = mod.init_m.copy(), mod.init_v.copy(); h, s2 = np.zeros((len(D_tr), mod.n_params)), np.zeros((len(D_tr), mod.n_params)); rows = []
    for it in range(1, n_iter + 1):
        for i, d in enumerate(D_tr): h[i], s2[i] = map_laplace(lambda th: mod.ll(th, d), m, v)
        m = h.mean(0); v = np.clip((h ** 2 + s2).mean(0) - m ** 2, 1e-4, 10.0)
        if it in CHECKPOINTS:
            nll = -np.array([marginal_ll(mod, m, v, d, N_MC, int(s)) for d, s in zip(D_te, seeds)])
            rows.append(pd.DataFrame(dict(dataset_name=dataset, model=model, dataset=D, fold=fold, iter=it, subid=te, total_nll=nll, nvalid=nvalid)))
    return pd.concat(rows, ignore_index=True)


def em_summary(runs):
    """Change of the held-out NLL per trial from 20 EM iterations to every other checkpoint [check_em_iterations.aggregate]."""
    df = pd.concat([pd.read_csv(p) for p in sorted((Path(runs) / "em_iterations").glob("*_f[0-9].csv"))], ignore_index=True)
    df["nll_t"] = df["total_nll"] / df["nvalid"]
    w = df.pivot_table(index=["dataset_name", "model", "dataset", "fold", "subid"], columns="iter", values="nll_t").reset_index(); rows = []
    for (name, model), g in w.groupby(["dataset_name", "model"]):
        for k in [c for c in CHECKPOINTS if c in g and c != 20]:
            d = (g[k] - g[20]).dropna().values; t = ttest_1samp(d, 0).statistic if d.std() > 0 else 0.0
            rows.append(dict(dataset=name, model=model, iter=k, n=len(d), nll20=g[20].mean(), delta_mean=d.mean(), delta_sd=d.std(ddof=1),
                             max_abs_delta=np.abs(d).max(), BF10=bayesfactor_ttest(t, len(d)) if d.std() > 0 else np.nan))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prior"); p.add_argument("--out", default=str(RESULTS / "synthetic/cognitive/best_hier_prior.csv"))
    f = sp.add_parser("em_fit"); f.add_argument("--dataset", choices=["synthetic", "dezfouli", "multitask"], required=True)
    f.add_argument("--model", required=True); f.add_argument("--fold", type=int, required=True); f.add_argument("-D", type=int, default=-1)
    f.add_argument("--n_iter", type=int, default=100); f.add_argument("--out", default=None, help="default RUNS/em_iterations/<job>.csv")
    s = sp.add_parser("em_summary"); s.add_argument("--out", default=str(RESULTS / "synthetic/em_iterations/summary.csv"))
    for q in (p, f, s): q.add_argument("--runs", default=str(RUNS))
    a = ap.parse_args()
    if a.cmd == "em_fit": a.out = a.out or str(Path(a.runs) / "em_iterations" / f"{a.dataset}_{a.model}_ds{a.D}_f{a.fold}.csv")
    out = prior(a.runs) if a.cmd == "prior" else em_fit(a.dataset, a.model, a.fold, a.D, a.n_iter) if a.cmd == "em_fit" else em_summary(a.runs)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); out.to_csv(a.out, index=False)
