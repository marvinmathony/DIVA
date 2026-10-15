"""Held-out NLL on the within-participant splits (data_wps/*) for
  idrnn_step1 : step-1 decoder + the participant's OWN step-1 lookup z (from frozen_decoder/policy_model.pt / step1_z_lookup.npy)
  cp_rnn      : the same decoder with z = 0
  vanilla     : the unconstrained RNN trained on the identical split
scored on c_test (the held-out 20% of every participant's trials; decoder reset per block as in step-1 training).
Writes per-(dataset, seed) CSVs + per-dataset seed-averaged per-participant CSVs (thalmann tasks combined trial-weighted,
synthetic datasets pooled) to <out>/."""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, "."); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
from modelsandtraining import Decoder, AblatedRNN
def nll_per_participant(logits, c):
    valid = c >= 0; lp = F.log_softmax(logits, -1); ch = c.clone(); ch[~valid] = 0
    ll = lp.gather(-1, ch.long().unsqueeze(-1)).squeeze(-1); ll[~valid] = 0; N = c.shape[0]
    n = valid.reshape(N, -1).sum(1).float(); return (-ll.reshape(N, -1).sum(1) / n).numpy(), n.numpy().astype(int)
def last_ckpt(run_dir, cfg):
    ep = cfg.get("cv_selected_epoch"); p = f"{run_dir}/checkpoints/epoch{ep:04d}.pt" if ep else None
    if p and os.path.exists(p): return p
    return sorted(f for f in glob.glob(f"{run_dir}/checkpoints/epoch*.pt") if "pre_step25" not in f)[-1]
@torch.no_grad()
def eval_idrnn(run_dir, xin, c, tid):
    mc = json.load(open(f"{run_dir}/config.json"))["model_config"]; sd = torch.load(f"{run_dir}/frozen_decoder/policy_model.pt", map_location="cpu")
    dec = Decoder(in_dim=mc["dec_in_dim"], z_dim=mc["z_dim"], hid=mc["hidden"], A=mc["A"]); dec.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("decoder.")}); dec.eval()
    z = torch.from_numpy(np.load(f"{run_dir}/step1_z_lookup.npy")).float(); assert torch.allclose(z, sd["encoder.embed.weight"], atol=1e-5)
    temb = sd.get("task_embedding.weight"); out = {}
    for tag, zz in (("idrnn_step1", z), ("cp_rnn", torch.zeros_like(z))):
        logits = []
        for b in range(xin.shape[1]):
            inp = xin[:, b]
            if temb is not None and tid is not None: inp = torch.cat([inp, temb[tid[b]].expand(inp.shape[0], inp.shape[1], -1)], -1)
            logits.append(dec(inp, zz)[0])                       # fresh h0 = z2h0(z) every block (step-1 convention)
        out[tag], n = nll_per_participant(torch.stack(logits, 1), c)
    return out, n
@torch.no_grad()
def eval_vanilla(run_dir, xin, c, tid, block_structure):
    cfg = json.load(open(f"{run_dir}/config.json")); mc = cfg["model_config"]
    m = AblatedRNN(hid=mc["hidden"], in_dim=mc["dec_in_dim"], A=mc["A"], block_structure=block_structure, n_tasks=mc.get("n_tasks"), task_emb_dim=mc.get("task_emb_dim", 0))
    sd = torch.load(last_ckpt(run_dir, cfg), map_location="cpu"); sd = sd.get("model_state", sd) if isinstance(sd, dict) and "model_state" in sd else sd
    m.load_state_dict(sd, strict=False); m.eval()
    if tid is not None and mc.get("task_emb_dim", 0) > 0: m.set_task_ids(tid)
    logits = m(xin if block_structure else xin[:, 0])[0]
    if logits.dim() == 3: logits = logits[:, None]
    return nll_per_participant(logits, c)[0]
DATASETS = {"thalmann_t0": "thalmann", "thalmann_t1": "thalmann", "thalmann_t2": "thalmann", "dezfouli": "dezfouli", "dezfouli_block": "dezfouli_block",
            **{f"synth_d{d}": "synthetic" for d in (0, 2, 5, 10, 17)}}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs_root", default="runs_wps"); ap.add_argument("--data_root", default="data_wps")
    ap.add_argument("--out", default="final_plots/supplementary_plots/wps_nll"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    per_ds = {}
    for name, group in DATASETS.items():
        dd = f"{a.data_root}/{name}"; xin = torch.from_numpy(np.load(f"{dd}/xin_test.npy")).float(); c = torch.from_numpy(np.load(f"{dd}/c_test.npy")).float()
        block_structure = xin.dim() == 4
        if not block_structure: xin = xin[:, None]; c = c[:, None]
        tp = f"{dd}/task_ids_per_block.npy"; tid = torch.from_numpy(np.load(tp)).long() if os.path.exists(tp) else None
        sub = pd.read_csv(f"{dd}/df_train.csv"); col = "subid" if "subid" in sub.columns else "session"; sub = sub[col].unique()
        if len(sub) != xin.shape[0]: sub = np.arange(xin.shape[0])
        frames = []
        for rd in sorted(glob.glob(f"{a.runs_root}/{name}/idrnn/seed_*")):
            s = int(rd.split("seed_")[1]); vd = f"{a.runs_root}/{name}/vanilla/seed_{s}"
            if not (os.path.exists(f"{rd}/frozen_decoder/policy_model.pt") and os.path.exists(f"{vd}/config.json") and glob.glob(f"{vd}/checkpoints/epoch*.pt")): print(f"skip {name} seed {s}: incomplete"); continue
            res, n = eval_idrnn(rd, xin, c, tid); van = eval_vanilla(vd, xin, c, tid, block_structure)
            df = pd.DataFrame({"subid": sub, "seed": s, "idrnn_step1": res["idrnn_step1"], "cp_rnn": res["cp_rnn"], "vanilla": van, "nvalid": n})
            df.to_csv(f"{a.out}/{name}_seed{s}.csv", index=False); frames.append(df)
            print(f"{name} seed {s}: IDRNN(step-1 z) {df.idrnn_step1.mean():.4f}  CP {df.cp_rnn.mean():.4f}  vanilla {df.vanilla.mean():.4f}  (n test trials/participant {n.mean():.0f})")
        if frames:
            mg = pd.concat(frames); ps = mg.groupby("subid")[["idrnn_step1", "cp_rnn", "vanilla", "nvalid"]].mean(); ps["n_seeds"] = mg.groupby("subid").seed.nunique(); per_ds[name] = ps
    # combine: thalmann tasks trial-weighted per participant; synthetic pooled over datasets
    out = {}
    th = [per_ds[k] for k in ("thalmann_t0", "thalmann_t1", "thalmann_t2") if k in per_ds]
    if th:
        common = sorted(set.intersection(*[set(t.index) for t in th])); n = sum(t.loc[common, "nvalid"] for t in th)
        out["thalmann"] = pd.DataFrame({k: sum(t.loc[common, k] * t.loc[common, "nvalid"] for t in th) / n for k in ("idrnn_step1", "cp_rnn", "vanilla")}, index=common); out["thalmann"]["nvalid"] = n
    if "dezfouli" in per_ds: out["dezfouli"] = per_ds["dezfouli"]
    if "dezfouli_block" in per_ds: out["dezfouli_block"] = per_ds["dezfouli_block"]
    syn = [per_ds[k].assign(dataset=k).set_index("dataset", append=True) for k in per_ds if k.startswith("synth_")]
    if syn: out["synthetic"] = pd.concat(syn)
    for k, d in out.items():
        d.to_csv(f"{a.out}/{k}_per_participant.csv"); print(f"== {k}: n={len(d)}  IDRNN(step-1) {d.idrnn_step1.mean():.4f}  CP {d.cp_rnn.mean():.4f}  vanilla {d.vanilla.mean():.4f}  gap vanilla−IDRNN {d.vanilla.mean()-d.idrnn_step1.mean():+.4f}")
