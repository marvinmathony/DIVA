"""In-context check on the within-participant horizon split (data_wps/thalmann_t2): score the held-out games' free choices by
position — first free choice (main-text convention) vs choices 2-6 of horizon-6 games — for IDRNN (own step-1 z), CP RNN (z=0)
and the RNN trained on the same split. If in-context inference is what gives the RNN its edge, RNN-minus-IDRNN should shrink from
the first to the later choices. Also recombines the Thalmann panel of step1_nll_within_participant under the first-free-choice
convention (t0/t1 per-participant CSVs unchanged). Writes <out>/horizon_position_check.{csv,md}; nothing existing is overwritten."""
import glob, json, os
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy import stats
from pingouin import bayesfactor_ttest
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
from modelsandtraining import Decoder, AblatedRNN
from eval_wps_nll import last_ckpt
D, R, OUT = "data_wps/thalmann_t2", "runs_wps/thalmann_t2", "final_plots/supplementary_plots/wps_nll"
xin = torch.from_numpy(np.load(f"{D}/xin_test.npy")).float(); c = torch.from_numpy(np.load(f"{D}/c_test.npy")).long(); tid = torch.from_numpy(np.load(f"{D}/task_ids_per_block.npy")).long()
valid = c >= 0; pos = valid.cumsum(-1) * valid                      # k-th free choice of the game (0 = not scored)
h6 = (valid.sum(-1, keepdim=True) == 6).expand_as(valid)
MASKS = {"first": pos == 1, "first_h6": (pos == 1) & h6, "later": pos >= 2, "all": valid}
def ll_trials(logits): lp = F.log_softmax(logits, -1); return lp.gather(-1, c.clamp(min=0).unsqueeze(-1)).squeeze(-1)
def per_participant(ll, m): return ((-ll * m).flatten(1).sum(1) / m.flatten(1).sum(1)).numpy()
@torch.no_grad()
def logits_idrnn(rd, z):
    mc = json.load(open(f"{rd}/config.json"))["model_config"]; sd = torch.load(f"{rd}/frozen_decoder/policy_model.pt", map_location="cpu")
    dec = Decoder(in_dim=mc["dec_in_dim"], z_dim=mc["z_dim"], hid=mc["hidden"], A=mc["A"]); dec.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("decoder.")}); dec.eval()
    temb = sd["task_embedding.weight"]
    return torch.stack([dec(torch.cat([xin[:, b], temb[tid[b]].expand(xin.shape[0], xin.shape[2], -1)], -1), z)[0] for b in range(xin.shape[1])], 1)
@torch.no_grad()
def logits_vanilla(vd):
    cfg = json.load(open(f"{vd}/config.json")); mc = cfg["model_config"]
    m = AblatedRNN(hid=mc["hidden"], in_dim=mc["dec_in_dim"], A=mc["A"], block_structure=True, n_tasks=mc.get("n_tasks"), task_emb_dim=mc.get("task_emb_dim", 0))
    sd = torch.load(last_ckpt(vd, cfg), map_location="cpu"); m.load_state_dict(sd.get("model_state", sd), strict=False); m.eval(); m.set_task_ids(tid)
    return m(xin)[0]
frames = []
for rd in sorted(glob.glob(f"{R}/idrnn/seed_*")):
    s = int(rd.split("seed_")[1]); z = torch.from_numpy(np.load(f"{rd}/step1_z_lookup.npy")).float()
    ll = {"idrnn_step1": ll_trials(logits_idrnn(rd, z)), "cp_rnn": ll_trials(logits_idrnn(rd, torch.zeros_like(z))), "vanilla": ll_trials(logits_vanilla(f"{R}/vanilla/seed_{s}"))}
    for pk, m in MASKS.items(): frames.append(pd.DataFrame({"seed": s, "position": pk, "subid": np.arange(c.shape[0]), **{k: per_participant(v, m) for k, v in ll.items()}, "nvalid": m.flatten(1).sum(1).numpy()}))
    print(f"seed {s} done")
df = pd.concat(frames); ps = df.groupby(["position", "subid"])[["idrnn_step1", "cp_rnn", "vanilla", "nvalid"]].mean()
def bf(a, b): return float(bayesfactor_ttest(stats.ttest_rel(a, b).statistic, len(a), paired=True))
rows = []
for pk in MASKS:
    d = ps.loc[pk]; rows.append(dict(position=pk, n_trials_pp=d.nvalid.mean(), idrnn=d.idrnn_step1.mean(), cp_rnn=d.cp_rnn.mean(), rnn=d.vanilla.mean(),
        rnn_minus_idrnn=(d.vanilla - d.idrnn_step1).mean(), bf_rnn_vs_idrnn=bf(d.vanilla, d.idrnn_step1), cp_minus_idrnn=(d.cp_rnn - d.idrnn_step1).mean(), bf_cp_vs_idrnn=bf(d.cp_rnn, d.idrnn_step1)))
res = pd.DataFrame(rows)
gf, gl = (ps.loc["first_h6"].vanilla - ps.loc["first_h6"].idrnn_step1), (ps.loc["later"].vanilla - ps.loc["later"].idrnn_step1)
shift = dict(gap_first_h6=gf.mean(), gap_later=gl.mean(), gap_shift=(gl - gf).mean(), bf_shift=bf(gl, gf))
# Thalmann panel of the within-participant figure under the first-free-choice convention (t0/t1 unchanged, t2 = first choice only)
t01 = [pd.concat([pd.read_csv(f) for f in glob.glob(f"{OUT}/thalmann_t{t}_seed*.csv")]).groupby("subid")[["idrnn_step1", "cp_rnn", "vanilla", "nvalid"]].mean() for t in (0, 1)]
sub = pd.read_csv(f"{D}/df_train.csv"); sub = sub["subid" if "subid" in sub.columns else "session"].unique(); t2 = ps.loc["first"].copy(); t2.index = sub
parts = t01 + [t2]; common = sorted(set.intersection(*[set(p.index) for p in parts])); n = sum(p.loc[common, "nvalid"] for p in parts)
comb = pd.DataFrame({k: sum(p.loc[common, k] * p.loc[common, "nvalid"] for p in parts) / n for k in ("idrnn_step1", "cp_rnn", "vanilla")})
combined = dict(n=len(comb), idrnn=comb.idrnn_step1.mean(), cp_rnn=comb.cp_rnn.mean(), rnn=comb.vanilla.mean(), bf_cp_vs_idrnn=bf(comb.cp_rnn, comb.idrnn_step1), bf_rnn_vs_idrnn=bf(comb.vanilla, comb.idrnn_step1),
                sem_idrnn=stats.sem(comb.idrnn_step1), sem_cp=stats.sem(comb.cp_rnn), sem_rnn=stats.sem(comb.vanilla))
res.to_csv(f"{OUT}/horizon_position_check.csv", index=False); comb.to_csv(f"{OUT}/thalmann_firstfree_per_participant.csv")
open(f"{OUT}/horizon_position_check.md", "w").write("# Within-participant horizon split scored by free-choice position (n=238, 3 seeds averaged)\n\n" + res.to_markdown(index=False, floatfmt=".4f")
    + "\n\nGap shift (RNN−IDRNN, later minus first choice of horizon-6 games; paired over participants): " + json.dumps({k: round(float(v), 4) for k, v in shift.items()})
    + "\n\nThalmann panel recombined under the first-free-choice convention (t0, t1 unchanged): " + json.dumps({k: (v if k == "n" else round(float(v), 4)) for k, v in combined.items()}) + "\n")
print(res.to_string(index=False)); print(shift); print(combined)
