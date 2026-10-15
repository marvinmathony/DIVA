"""Temperature sweep of DIVA's posterior width on the synthetic population-cohort models (runs_dataset{D}_nested_cv_z1, Fig 2a):
causal marginal estimator (N=200) with z ~ N(mu, (tau*sigma)^2); tau=0 = posterior-mean plug-in. Single-block data → unsqueezed to
(N, 1, T, d). Usage: python diag_synth_temperature.py --dataset 100 --fold 0 --seeds 200,300,400 --taus 0,0.1,0.2,0.35,0.5,0.7
Output: final_plots/synthetic/temperature/ds{D}_fold{F}_seed{S}.csv"""
import argparse, json, os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "."); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
from modelsandtraining import IDRNN, Decoder, LatentRNN_secondstep, test_latentrnn_secondstep_causal_posterior_weighting as TESTFN, compute_rnn_likelihoods_torch
from diag_dezfouli_marg_depth import MeanEncoder, DEV
from diag_dezfouli_temperature import TempEncoder
OUT = "final_plots/synthetic/temperature"

def load(rd):
    cfg = json.load(open(f"{rd}/config.json")); mc = cfg["model_config"]; ep = cfg["cv_selected_epoch"]
    enc = IDRNN(in_dim=mc["enc_in_dim"], z_dim=mc["z_dim"], hid=mc["enc_hidden"], continuous_encoder=mc.get("continuous_encoder", False))
    dec = Decoder(in_dim=mc["dec_in_dim"], z_dim=mc["z_dim"], hid=mc["hidden"], A=mc["A"])
    m = LatentRNN_secondstep(encoder=enc, hid=mc["hidden"], z_dim=mc["z_dim"], in_dim=mc["dec_in_dim"], A=mc["A"], decoder=dec, reinit_decoder_per_block=mc.get("reinit_decoder_per_block", False)).to(DEV)
    sd = torch.load(f"{rd}/checkpoints/epoch{ep:04d}.pt", map_location=DEV); sd = sd.get("model_state", sd) if isinstance(sd, dict) and "model_state" in sd else sd
    m.load_state_dict(sd, strict=False); m.eval(); return m

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", type=int, required=True); ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seeds", default="200,300,400"); ap.add_argument("--taus", default="0,0.1,0.2,0.35,0.5,0.7"); ap.add_argument("--N", type=int, default=200); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); fd = f"data_dataset{a.dataset}/fold{a.fold}"
    sub = np.arange(np.load(f"{fd}/c_test.npy").shape[0])          # df_test.csv is trial-level; agents are indexed by row
    xin = torch.from_numpy(np.load(f"{fd}/xin_test.npy")).float().to(DEV); c_t = torch.from_numpy(np.load(f"{fd}/c_test.npy")).float().to(DEV)
    if xin.dim() == 3: xin = xin.unsqueeze(1); c_t = c_t.unsqueeze(1)
    for s in [int(x) for x in a.seeds.split(",")]:
        rd = f"runs_dataset{a.dataset}_nested_cv_z1/fold{a.fold}/seed_{s}"; out = f"{OUT}/ds{a.dataset}_fold{a.fold}_seed{s}.csv"
        if not os.path.exists(f"{rd}/config.json"): print("missing", rd); continue
        if os.path.exists(out): print("exists", out); continue
        m = load(rd); enc0 = m.encoder; rows = []
        for tau in [float(t) for t in a.taus.split(",")]:
            m.encoder = MeanEncoder(enc0) if tau == 0 else TempEncoder(enc0, tau); torch.manual_seed(0)
            d, *_ = compute_rnn_likelihoods_torch(TESTFN, m, xin, c_t, xin, latent=True, N=(1 if tau == 0 else a.N), id=True)
            rows += [dict(session=int(x), dataset=a.dataset, fold=a.fold, seed=s, tau=tau, nll=float(v)) for x, v in zip(range(len(sub)), d["normalized_likelihood"].values)]
            print(f"ds{a.dataset} fold{a.fold} seed{s} tau={tau}: {d['normalized_likelihood'].mean():.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    print("DONE")
