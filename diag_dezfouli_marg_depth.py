"""Does the depth of test-time marginalisation move DIVA's held-out NLL? For the continuous-encoder Dezfouli models
(runs_dezfouli_nested_cv_z3_cont) re-run the panel-a causal estimator with N in {10, 50, 200, 1000} posterior draws and with the
posterior MEAN plugged in (no marginalisation; encoder log-variance forced to -40 so every draw equals mu). Also records the
encoder's posterior SD. Usage: python diag_dezfouli_marg_depth.py --fold F --seeds 200,300,400
Output: final_plots/dezfouli_fix_comparison/panel_a/marg_depth/fold{F}_seed{S}.csv (+ _poststd.csv)"""
import argparse, json, os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "."); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
from modelsandtraining import IDRNN, Decoder, LatentRNN_secondstep, test_latentrnn_secondstep_causal_posterior_weighting as TESTFN, compute_rnn_likelihoods_torch
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu"); ROOT = "runs_dezfouli_nested_cv_z3_cont"; OUT = "final_plots/dezfouli_fix_comparison/panel_a/marg_depth"

class MeanEncoder(torch.nn.Module):
    """Wraps the trained encoder; returns mu unchanged and a log-variance of -40 → z_samples == mu (plug-in posterior mean)."""
    def __init__(self, enc): super().__init__(); self.enc = enc; self.mu_head = enc.mu_head
    def forward(self, x, return_per_timestep=False):
        mu, lv = self.enc(x, return_per_timestep=return_per_timestep); return mu, torch.full_like(lv, -40.0)

def load(rd):
    cfg = json.load(open(f"{rd}/config.json")); mc = cfg["model_config"]; ep = cfg["cv_selected_epoch"]
    enc = IDRNN(in_dim=mc["enc_in_dim"], z_dim=mc["z_dim"], hid=mc["enc_hidden"], continuous_encoder=mc.get("continuous_encoder", False))
    dec = Decoder(in_dim=mc["dec_in_dim"], z_dim=mc["z_dim"], hid=mc["hidden"], A=mc["A"])
    m = LatentRNN_secondstep(encoder=enc, hid=mc["hidden"], z_dim=mc["z_dim"], in_dim=mc["dec_in_dim"], A=mc["A"], decoder=dec, reinit_decoder_per_block=mc.get("reinit_decoder_per_block", False)).to(DEV)
    sd = torch.load(f"{rd}/checkpoints/epoch{ep:04d}.pt", map_location=DEV); sd = sd.get("model_state", sd) if isinstance(sd, dict) and "model_state" in sd else sd
    m.load_state_dict(sd, strict=False); m.eval(); return m

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--seeds", default="200,300,400"); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); fd = f"data_dezfouli/fold{a.fold}"
    sub = pd.read_csv(f"{fd}/df_test.csv")["subid"].values
    xin = torch.from_numpy(np.load(f"{fd}/xin_test.npy")).float().to(DEV); c_t = torch.from_numpy(np.load(f"{fd}/c_test.npy")).float().to(DEV)
    for s in [int(x) for x in a.seeds.split(",")]:
        out = f"{OUT}/fold{a.fold}_seed{s}.csv"
        if os.path.exists(out): print("exists", out); continue
        m = load(f"{ROOT}/fold{a.fold}/seed_{s}"); rows = []
        with torch.no_grad():                                                   # posterior SD after the full sequence and after block 1 only
            _, lv_full = m.encoder(xin, return_per_timestep=False); _, lv_b1 = m.encoder(xin[:, :1], return_per_timestep=False)
        pd.DataFrame(dict(fold=a.fold, seed=s, post_sd_full=torch.exp(0.5 * lv_full).mean(1).cpu().numpy(), post_sd_block1=torch.exp(0.5 * lv_b1).mean(1).cpu().numpy(), subid=sub)).to_csv(f"{OUT}/fold{a.fold}_seed{s}_poststd.csv", index=False)
        for N in (10, 50, 200, 1000):
            torch.manual_seed(0); d, *_ = compute_rnn_likelihoods_torch(TESTFN, m, xin, c_t, xin, latent=True, N=N, id=True)
            rows += [dict(subid=int(sid), fold=a.fold, seed=s, variant=f"N{N}", nll=float(v)) for sid, v in zip(sub, d["normalized_likelihood"].values)]
            print(f"fold{a.fold} seed{s} N={N}: {d['normalized_likelihood'].mean():.4f}", flush=True)
        m.encoder = MeanEncoder(m.encoder); torch.manual_seed(0); d, *_ = compute_rnn_likelihoods_torch(TESTFN, m, xin, c_t, xin, latent=True, N=1, id=True)
        rows += [dict(subid=int(sid), fold=a.fold, seed=s, variant="mean_plugin", nll=float(v)) for sid, v in zip(sub, d["normalized_likelihood"].values)]
        print(f"fold{a.fold} seed{s} mean-plugin: {d['normalized_likelihood'].mean():.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    print("DONE")
