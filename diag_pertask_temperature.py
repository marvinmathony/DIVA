"""Temperature sweep of DIVA's posterior width on the multi-task per-task models (runs_pooled/t{0,1,2}, Fig 4a): causal marginal
estimator (N=200) with z ~ N(mu, (tau*sigma)^2); tau=0 = posterior-mean plug-in. Data prep mirrors run_pertask_eval_fold.sh /
eval_marginal_heldout.py (horizon task: first free choice only). Usage: python diag_pertask_temperature.py --task t2 --fold 0 --seeds 200,300,400 --taus 0,0.1,0.2,0.35,0.5,0.7
Output: final_plots/thalmann_z3_pertask_pooled/temperature/{task}_fold{F}_seed{S}.csv"""
import argparse, os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "."); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
from modelsandtraining import test_latentrnn_secondstep_causal_posterior_weighting as TESTFN, compute_rnn_likelihoods_torch
from eval_marginal_heldout import _load, DEV
from diag_dezfouli_marg_depth import MeanEncoder
from diag_dezfouli_temperature import TempEncoder
OUT = "final_plots/thalmann_z3_pertask_pooled/temperature"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seeds", default="200,300,400"); ap.add_argument("--taus", default="0,0.1,0.2,0.35,0.5,0.7"); ap.add_argument("--N", type=int, default=200); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); data = f"data_sub_{a.task}"
    tid_p = f"{data}/task_ids_per_block.npy" if os.path.exists(f"{data}/task_ids_per_block.npy") else f"{data}/fold{a.fold}/task_ids_per_block.npy"
    tid = torch.from_numpy(np.load(tid_p)).long().to(DEV)
    sub = pd.read_csv(f"{data}/fold{a.fold}/df_test.csv")["subid"].values
    xin = torch.from_numpy(np.load(f"{data}/fold{a.fold}/xin_test.npy")).float().to(DEV); c_t = torch.from_numpy(np.load(f"{data}/fold{a.fold}/c_test.npy")).float().to(DEV)
    if a.task == "t2":                                   # horizon subset: every block is a horizon game → score the first free choice only (tid_min 0)
        hz_idx = torch.arange(c_t.shape[1], device=DEV); c_t[:, hz_idx, :4] = -100.0; c_t[:, hz_idx, 5:] = -100.0
    for s in [int(x) for x in a.seeds.split(",")]:
        rd = f"runs_pooled/{a.task}/idrnn/fold{a.fold}/seed_{s}"; out = f"{OUT}/{a.task}_fold{a.fold}_seed{s}.csv"
        if not os.path.exists(f"{rd}/config.json"): print("missing", rd); continue
        if os.path.exists(out): print("exists", out); continue
        m = _load(rd, "idrnn", tid); enc0 = m.encoder; rows = []
        for tau in [float(t) for t in a.taus.split(",")]:
            m.encoder = MeanEncoder(enc0) if tau == 0 else TempEncoder(enc0, tau); torch.manual_seed(0)
            d, *_ = compute_rnn_likelihoods_torch(TESTFN, m, xin, c_t, xin, latent=True, N=(1 if tau == 0 else a.N), id=True)
            rows += [dict(subid=int(sid), task=a.task, fold=a.fold, seed=s, tau=tau, nll=float(v)) for sid, v in zip(sub, d["normalized_likelihood"].values)]
            print(f"{a.task} fold{a.fold} seed{s} tau={tau}: {d['normalized_likelihood'].mean():.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    print("DONE")
