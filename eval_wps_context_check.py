"""In-context check on the Dezfouli within-participant splits: does the RNN's standing relative to the IDRNN (own step-1 z) improve
with the amount of the participant's own sequence it has seen? Two views on the same trained models (runs_wps/dezfouli*, 3 seeds):
  temporal split (last 20% of every block held out): RNN−IDRNN gap per (participant, block) vs the block's prefix length
                                                     (5–162 training trials); per-participant OLS slope over their 12 blocks, JZS BF
  block split    (2 of 12 blocks held out entirely): RNN−IDRNN gap by trial position inside the held-out block (1–10, 11–50, >50)
Prediction under the in-context account: gap falls (RNN gains) with prefix length / position. Writes <out>/dezfouli_context_check.md."""
import glob, json, os
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy import stats
from pingouin import bayesfactor_ttest
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
from modelsandtraining import Decoder, AblatedRNN
from eval_wps_nll import last_ckpt
OUT = "final_plots/supplementary_plots/wps_nll"
def bf_paired(a, b): return float(bayesfactor_ttest(stats.ttest_rel(a, b).statistic, len(a), paired=True))
def bf_one(a): return float(bayesfactor_ttest(stats.ttest_1samp(a, 0).statistic, len(a)))
@torch.no_grad()
def nll_trials(name):
    """Seed-averaged per-trial NLL (N, B, T) for idrnn_step1 / cp_rnn / vanilla on the held-out targets of data_wps/<name>."""
    D, R = f"data_wps/{name}", f"runs_wps/{name}"; xin = torch.from_numpy(np.load(f"{D}/xin_test.npy")).float(); c = torch.from_numpy(np.load(f"{D}/c_test.npy")).long()
    acc = {k: 0 for k in ("idrnn_step1", "cp_rnn", "vanilla")}; runs = sorted(glob.glob(f"{R}/idrnn/seed_*"))
    for rd in runs:
        s = int(rd.split("seed_")[1]); mc = json.load(open(f"{rd}/config.json"))["model_config"]; sd = torch.load(f"{rd}/frozen_decoder/policy_model.pt", map_location="cpu")
        dec = Decoder(in_dim=mc["dec_in_dim"], z_dim=mc["z_dim"], hid=mc["hidden"], A=mc["A"]); dec.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("decoder.")}); dec.eval()
        z = torch.from_numpy(np.load(f"{rd}/step1_z_lookup.npy")).float()
        vd = f"{R}/vanilla/seed_{s}"; cfg = json.load(open(f"{vd}/config.json")); vm = cfg["model_config"]
        m = AblatedRNN(hid=vm["hidden"], in_dim=vm["dec_in_dim"], A=vm["A"], block_structure=True, n_tasks=vm.get("n_tasks"), task_emb_dim=vm.get("task_emb_dim", 0))
        vsd = torch.load(last_ckpt(vd, cfg), map_location="cpu"); m.load_state_dict(vsd.get("model_state", vsd), strict=False); m.eval()
        lg = {"idrnn_step1": torch.stack([dec(xin[:, b], z)[0] for b in range(xin.shape[1])], 1), "cp_rnn": torch.stack([dec(xin[:, b], torch.zeros_like(z))[0] for b in range(xin.shape[1])], 1), "vanilla": m(xin)[0]}
        for k, v in lg.items(): acc[k] = acc[k] - F.log_softmax(v, -1).gather(-1, c.clamp(min=0).unsqueeze(-1)).squeeze(-1) / len(runs)
    return {k: v.numpy() for k, v in acc.items()}, (c >= 0).numpy(), (torch.from_numpy(np.load(f"{D}/c_train.npy")) >= 0).numpy()
lines = ["# In-context check on the Dezfouli within-participant splits (n=101, 3 seeds averaged)\n"]
# --- temporal split: gap vs prefix length --------------------------------------------------------------------------------------
nll, te, tr = nll_trials("dezfouli"); N, B, T = te.shape; L = tr.sum(-1); nte = te.sum(-1)                                   # (N, B)
gap_pb = ((nll["vanilla"] - nll["idrnn_step1"]) * te).sum(-1) / np.maximum(nte, 1)                                         # RNN−IDRNN per (participant, block)
idr_pb, rnn_pb = ((nll["idrnn_step1"] * te).sum(-1) / np.maximum(nte, 1)), ((nll["vanilla"] * te).sum(-1) / np.maximum(nte, 1))
edges = np.quantile(L[nte > 0], [0, 1 / 3, 2 / 3, 1]); binid = np.clip(np.searchsorted(edges, L, side="right") - 1, 0, 2)
rows = []
for k in range(3):
    m = (binid == k) & (nte > 0); w = nte * m; per = (gap_pb * w).sum(1) / np.maximum(w.sum(1), 1); has = w.sum(1) > 0
    rows.append(dict(prefix_bin=f"{int(edges[k])}–{int(edges[k+1])} trials", n_participants=int(has.sum()), idrnn=float(((idr_pb * w).sum() / w.sum())), rnn=float(((rnn_pb * w).sum() / w.sum())),
                     rnn_minus_idrnn=float(per[has].mean()), bf_rnn_vs_idrnn=bf_one(per[has])))
tmp = pd.DataFrame(rows)
slopes = np.array([stats.linregress(L[i, nte[i] > 0], gap_pb[i, nte[i] > 0]).slope for i in range(N)]) * 100                    # nats per 100 prefix trials
r_pool = stats.pearsonr(L[nte > 0], gap_pb[nte > 0])[0]
lines += ["## Temporal split: RNN−IDRNN gap on the held-out last 20% vs the block's prefix length\n", tmp.to_markdown(index=False, floatfmt=".4f"),
          f"\nPer-participant OLS slope of the gap on prefix length: mean {slopes.mean():+.4f} nats per 100 trials (SD {slopes.std(ddof=1):.4f}), one-sample JZS BF10 {bf_one(slopes):.3g}; pooled r over participant-blocks {r_pool:+.3f}\n"]
# --- block split: gap vs position inside a held-out block ------------------------------------------------------------------------
nll, te, tr = nll_trials("dezfouli_block"); pos = te.cumsum(-1) * te; POS = [("1–10", (pos >= 1) & (pos <= 10)), ("11–50", (pos >= 11) & (pos <= 50)), (">50", pos > 50)]
per = {}; rows = []
for lbl, m in POS:
    n = m.reshape(N, -1).sum(1); has = n > 0; g = ((nll["vanilla"] - nll["idrnn_step1"]) * m).reshape(N, -1).sum(1) / np.maximum(n, 1); per[lbl] = (g, has)
    rows.append(dict(position=lbl, n_participants=int(has.sum()), trials_pp=float(n[has].mean()), idrnn=float((nll["idrnn_step1"] * m).sum() / m.sum()), rnn=float((nll["vanilla"] * m).sum() / m.sum()),
                     rnn_minus_idrnn=float(g[has].mean()), bf_rnn_vs_idrnn=bf_one(g[has])))
blk = pd.DataFrame(rows); (g1, h1), (g3, h3) = per["1–10"], per[">50"]; both = h1 & h3
lines += ["\n## Block split: RNN−IDRNN gap by trial position inside the held-out blocks\n", blk.to_markdown(index=False, floatfmt=".4f"),
          f"\nPaired shift >50 minus 1–10 (n={int(both.sum())}): {(g3[both] - g1[both]).mean():+.4f} nats, JZS BF10 {bf_paired(g3[both], g1[both]):.3g}\n"]
pd.concat([tmp.assign(view="temporal_prefix"), blk.assign(view="block_position")]).to_csv(f"{OUT}/dezfouli_context_check.csv", index=False)
open(f"{OUT}/dezfouli_context_check.md", "w").write("\n".join(lines)); print("\n".join(lines))
