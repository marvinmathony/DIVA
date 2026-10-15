"""Temperature calibration of DIVA's step-2 posterior width. Re-runs the causal marginal estimator (N=200) on the continuous-encoder
Dezfouli models with the encoder's posterior SD scaled by tau (z ~ N(mu, (tau*sigma)^2)); tau=1 is the paper estimator, tau->0 the
posterior-mean plug-in (both already in marg_depth/). Usage: python diag_dezfouli_temperature.py --fold F --seeds 200,300,400 --taus 0.1,0.2,0.35,0.5,0.7
Output: final_plots/dezfouli_fix_comparison/panel_a/temperature/fold{F}_seed{S}.csv (subid, fold, seed, tau, nll)"""
import argparse, math, os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "."); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
from modelsandtraining import test_latentrnn_secondstep_causal_posterior_weighting as TESTFN, compute_rnn_likelihoods_torch
from diag_dezfouli_marg_depth import load, DEV, ROOT
OUT = "final_plots/dezfouli_fix_comparison/panel_a/temperature"

class TempEncoder(torch.nn.Module):
    """Scales the encoder's posterior SD by tau: log-variance + 2 log tau."""
    def __init__(self, enc, tau): super().__init__(); self.enc = enc; self.mu_head = enc.mu_head; self.shift = 2.0 * math.log(tau)
    def forward(self, x, return_per_timestep=False):
        mu, lv = self.enc(x, return_per_timestep=return_per_timestep); return mu, lv + self.shift

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--seeds", default="200,300,400"); ap.add_argument("--taus", default="0.1,0.2,0.35,0.5,0.7"); ap.add_argument("--N", type=int, default=200); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); fd = f"data_dezfouli/fold{a.fold}"; sub = pd.read_csv(f"{fd}/df_test.csv")["subid"].values
    xin = torch.from_numpy(np.load(f"{fd}/xin_test.npy")).float().to(DEV); c_t = torch.from_numpy(np.load(f"{fd}/c_test.npy")).float().to(DEV)
    for s in [int(x) for x in a.seeds.split(",")]:
        out = f"{OUT}/fold{a.fold}_seed{s}.csv"
        if os.path.exists(out): print("exists", out); continue
        base = load(f"{ROOT}/fold{a.fold}/seed_{s}"); enc0 = base.encoder; rows = []
        for tau in [float(t) for t in a.taus.split(",")]:
            base.encoder = TempEncoder(enc0, tau); torch.manual_seed(0)
            d, *_ = compute_rnn_likelihoods_torch(TESTFN, base, xin, c_t, xin, latent=True, N=a.N, id=True)
            rows += [dict(subid=int(sid), fold=a.fold, seed=s, tau=tau, nll=float(v)) for sid, v in zip(sub, d["normalized_likelihood"].values)]
            print(f"fold{a.fold} seed{s} tau={tau}: {d['normalized_likelihood'].mean():.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    print("DONE")
