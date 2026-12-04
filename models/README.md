# Trained models

The canonical full-cohort model of each dataset: the single trained model (one seed of a pool trained on all participants with the selected
hyper-parameters) behind the representation and simulation panels of the paper. Each directory has the layout written by
`experiments/train.py` and loads with `diva.evaluate.load_run` (DIVA after step 2, or the RNN) and `diva.evaluate.load_step1` (DIVA's step-1
model: CPRNN with the participants' embeddings). The many-seed pools and the per-fold models behind the held-out likelihoods are not shipped;
`experiments/` trains them and `results/` holds everything the figures use. Total size about 0.4 MB.

| dataset | directory | models |
|---|---|---|
| simulated | `synthetic/dataset{100..109}/{diva,rnn}` | DIVA (d_z = 1) and RNN per simulated dataset |
| Dezfouli et al. | `dezfouli/{diva,rnn}` | DIVA (d_z = 8, seed 412) and RNN |
| multi-task | `multitask/{diva,rnn,diva_two_task}` | DIVA (d_z = 3) and RNN trained on all three tasks; DIVA trained without the horizon task (Fig. 4f) |


## Simulated data: canonical full-cohort models (`models/synthetic/`)

One DIVA and one unconstrained RNN per simulated dataset 100-109 (the ten datasets of the main text), each trained on all 200 training agents of
its dataset with the modal hyper-parameters of the nested cross-validation (`experiments/synthetic/hyperparameters/canonical/dataset{D}/{diva,rnn}_spec.json`:
DIVA d_z = 1, 10 units, lambda 0.2, 3,000 step-1 and 3,000 step-2 epochs; RNN 10 units, 15 for datasets 105 and 106, 3,000 epochs) under 30
seeds; the seed with the lowest saved training loss was kept (`.../{diva,rnn}_choice.json`). The evaluated checkpoint is the last one
(epoch 3000). These are the models behind the paper's figures; they were trained with an earlier version of the training code that differs
in how epochs and seeds were selected (`experiments/synthetic/README.md`, section 3, which also gives the commands of the current pipeline).

| path | content |
|---|---|
| `dataset{D}/diva/config.json` | training flags and architecture (`model_config`) |
| `dataset{D}/diva/frozen_decoder/policy_model.pt` | step-1 model: lookup embeddings of the 200 agents, CPRNN (`diva.evaluate.load_step1`) |
| `dataset{D}/diva/step1_z_lookup.npy` | step-1 embeddings (200, 1) |
| `dataset{D}/diva/checkpoints/epoch3000.pt` | DIVA after step 2 (IDRNN encoder + frozen CPRNN; `diva.evaluate.load_run(..., "diva")`) |
| `dataset{D}/rnn/{config.json, checkpoints/epoch3000.pt}` | unconstrained RNN (`diva.evaluate.load_run(..., "rnn")`) |

Used by Fig. 2c (posterior means of dataset 100; |r| range of all ten), Fig. 2d (environment decoding), Fig. 2e (simulations of dataset 107),
through `analysis/synthetic/{canonical,environment_decoding,generative}.py` (option `--models` selects another set of models). The training
pools of the same recipe (30 seeds, d_z ablation, N = 100 agents) are not shipped (`experiments/synthetic/README.md`). 20 models, 0.3 MB.

Minimal example (CPU, a few seconds; needs `python experiments/synthetic/prepare_data.py` for `data/processed/`):
```python
import numpy as np, torch, torch.nn.functional as F
from diva.evaluate import load_run, diva_nll, rnn_nll
from diva.paths import DATA, MODELS

D = 100; data = DATA / "processed" / f"dataset{D}"
diva = load_run(MODELS / "synthetic" / f"dataset{D}" / "diva", "diva")     # DIVA: IDRNN encoder + frozen step-1 CPRNN
rnn = load_run(MODELS / "synthetic" / f"dataset{D}" / "rnn", "rnn")        # unconstrained RNN baseline
X = torch.from_numpy(np.load(data / "xin_test.npy")).float()[:5]           # 5 separately simulated test agents (agent, trial, 4)
y = torch.from_numpy(np.load(data / "c_test.npy")).float()[:5]

with torch.no_grad(): mu, logvar = diva.encoder(X[:1].unsqueeze(1), return_per_timestep=False)   # posterior over z after all 200 trials
print("agent 0: z ~ N(%.3f, %.3f^2)" % (mu.item(), (0.5 * logvar).exp().item()))
torch.manual_seed(0)
print("held-out NLL per trial, DIVA:", diva_nll(diva, X, y, N=50)[0].round(3), " RNN:", rnn_nll(rnn, X, y)[0].round(3))

dec, rng = diva.decoder, np.random.default_rng(0)          # simulate 10 choices of agent 0 on a fixed 80/20 schedule
z = mu; h = dec.z2h0(z).unsqueeze(0); x = torch.zeros(1, 1, 4); choices = []
with torch.no_grad():
    for t in range(10):
        logits, h = dec(x, z, hidden=h); a = int(rng.choice(2, p=F.softmax(logits[0, 0], -1).numpy())); r = float(rng.random() < (0.8 if a == 0 else 0.2))
        x = torch.zeros(1, 1, 4); x[0, 0, a] = r; x[0, 0, 2 + a] = 1.0; choices.append(a)
print("simulated choices:", choices)
```
Output: `agent 0: z ~ N(0.334, 0.136^2)`; held-out NLL per trial DIVA `[0.262 0.381 0.444 0.663 0.617]`, RNN `[0.266 0.385 0.447 0.67 0.617]`;
simulated choices `[1, 0, 0, 0, 0, 1, 1, 1, 1, 0]`. The inputs at trial t encode the previous trial: [chose arm 0 and rewarded, chose arm 1 and
rewarded, chose arm 0, chose arm 1].

## Dezfouli et al. bandit data (`models/dezfouli/`, 39 KB)

Full-cohort ("canonical") models trained on all 101 participants (`data/processed/dezfouli_all101_fix`; participant index = subid).

| directory | model | files | used by |
|---|---|---|---|
| `diva/` | DIVA, d_z = 8, seed 412 (lowest inner-validation loss of 30 seeds; `experiments/dezfouli/hyperparameters/canonical/diva_choice.json`), H = 10, λ = 0.2. Step 1 = lookup embeddings + CPRNN; step 2 = continuous IDRNN encoder trained with padding skipped (pack_padding) on the identical step 1, inner-CV-selected epoch 1071 | `config.json`, `frozen_decoder/policy_model.pt` (step-1 CPRNN + the 101 × 8 embeddings), `step1_z_lookup.npy` (the same embeddings), `checkpoints/epoch1071.pt` (encoder + CPRNN) | Fig. 3c (roll-outs from the step-1 embedding and CPRNN), Fig. S4 (step-1 embedding), Fig. S3d (step-2 posterior of this seed) |
| `rnn/` | unconstrained RNN, H = 15, seed 2023 (lowest inner-validation loss of the 30 full-cohort seeds; `canonical/rnn_choice.json`), epoch 2998 | `config.json`, `checkpoints/epoch2998.pt` | one of the 100 RNN seeds of Fig. 3b / S9d |

Training commands: `experiments/dezfouli/README.md` §3 (`runs/dezfouli/full_z8/diva/seed_412`, then the pack_padding step-2 retrain
`runs/dezfouli/full_z8_packed/diva/seed_412`; RNN `runs/dezfouli/full/rnn/seed_2023`). In `diva/config.json` the two path fields
`step1_from` and `data_dir` were rewritten to the repository layout; everything else is as trained. The read-outs of Fig. 3b and S9d use
100 seeds per architecture and the held-out likelihoods of Fig. 3a per-fold models (`analysis/dezfouli/README.md`); these are not shipped.

Usage (CPU, about 2 s; needs `data/processed`, see `data/README.md`). Because these models saw every participant, the NLL below is an
in-sample illustration; the paper's held-out values come from the per-fold models.
```python
import numpy as np, torch
from diva.evaluate import load_run, load_step1, diva_nll, rnn_nll
from diva.paths import DATA, MODELS
from diva.simulate.dezfouli import simulate_dezfouli_bandit

d = DATA / "processed" / "dezfouli_all101_fix"
X = torch.from_numpy(np.load(d / "xin_train.npy")).float()          # (participant, block, trial, 2): previous choice, previous reward
y = torch.from_numpy(np.load(d / "c_train.npy")).float()            # (participant, block, trial): choice, -100 = padding
diva, step1, rnn = load_run(MODELS / "dezfouli/diva", "diva"), load_step1(MODELS / "dezfouli/diva"), load_run(MODELS / "dezfouli/rnn", "rnn")

i = 5                                                                # participant (subid 5)
mu, logvar = diva.encoder(X[i:i + 1], return_per_timestep=False)    # step-2 posterior q(z | all 12 blocks), (1, 8)
print("posterior mean", mu[0].detach().numpy().round(2), "| step-1 embedding", step1.encoder.embed.weight[i].detach().numpy().round(2))

torch.manual_seed(0)                                                 # causal posterior-weighted NLL per trial on the first two blocks
nll_diva = diva_nll(diva, X[i:i + 1, :2], y[i:i + 1, :2], N=50)[0][0]
nll_cprnn = diva_nll(diva, X[i:i + 1, :2], y[i:i + 1, :2], N=50, id_case=False)[0][0]
nll_rnn = rnn_nll(rnn, X[i:i + 1, :2], y[i:i + 1, :2])[0][0]
print(f"NLL per trial, blocks 1-2: DIVA {nll_diva:.3f}, CPRNN {nll_cprnn:.3f}, RNN {nll_rnn:.3f}")

lengths = (y[i] >= 0).sum(1).numpy()                                 # 20 simulated choices in block 1 of a new reward schedule
rewards = simulate_dezfouli_bandit(seed=0, block_lengths=lengths)[0]
z, g = step1.encoder.embed.weight[i:i + 1].detach(), torch.Generator().manual_seed(0)
x, h, choices = torch.zeros(1, 1, 2), None, []
with torch.no_grad():
    for t in range(20):
        logits, h = step1.decoder(x, z, hidden=h)
        a = torch.multinomial(torch.softmax(logits[0, -1], -1), 1, generator=g).item()
        x = torch.tensor([[[a, rewards[0, t, a]]]], dtype=torch.float32); choices.append(a)
print("simulated choices", choices)
```
Expected output: posterior mean `[ 0. 0.04 -0.03 -0.03 0.03 -0.06 -0.05 0.01]` (the step-2 posterior of the Dezfouli model is strongly shrunk
towards 0; Supplementary section "Step-1 embeddings versus step-2 posteriors"), step-1 embedding `[-0.06 0.49 -0.25 -0. 0.67 -0.25 -0.09 1.29]`,
NLL DIVA 0.837, CPRNN 0.919, RNN 0.888, choices `[1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]`.

## Multi-task data (Witte, Thalmann & Schulz; `models/multitask/`, 73 KB)

Full-cohort models trained on all 238 participants (participant index = row of `data/processed/multitask/sub_t012_full/subids_full.npy`).
Seeds chosen by the published canonical rule, the lowest inner-CV validation loss (`cv_val_loss` in `config.json`) among the pool's seeds; the
paper's read-outs use all 10 seeds of the 3-task pool, so the two 3-task models below are representatives of it.

| directory | model | files | used by |
|---|---|---|---|
| `diva/` | DIVA trained on all three tasks, d_z = 3, seed 2024 (lowest `cv_val_loss` of 10), H = 10, λ = 0.2, task embedding 4; step 1 = lookup embeddings + CPRNN (3000 epochs), step 2 = IDRNN encoder, inner-CV-selected epoch 917 | `config.json`, `frozen_decoder/policy_model.pt` (step-1 CPRNN, task embedding and the 238 × 3 embeddings), `step1_z_lookup.npy` (the same embeddings), `checkpoints/epoch0917.pt` (encoder + CPRNN) | one of the 10 seeds of Fig. 4b–e, S6–S8 (step-1 embeddings) |
| `rnn/` | unconstrained RNN on all three tasks, H = 15, seed 200 (lowest `cv_val_loss` of 10), epoch 2999 | `config.json`, `checkpoints/epoch2999.pt` | one of the 10 seeds of Fig. 4b, 4e, S6–S8 (hidden states) |
| `diva_two_task/` | DIVA trained on the two-armed and restless bandits only (horizon task held out), seed 401 (lowest `cv_val_loss` of 15), inner-CV-selected epoch 742 | as `diva/` | Fig. 4f (roll-outs of the step-1 CPRNN conditioned on the step-1 embeddings; `analysis/multitask/generative.py`) |

Training commands: `experiments/multitask/README.md` §4 (`runs/multitask/t012/{full_z3/diva,full/rnn}/seed_S`, `runs/multitask/s2/full_z3/diva/seed_401`).
In `config.json` only `data_dir` was rewritten to the repository layout. The step 2 of both DIVA models was trained before the inner-CV fix
described in `experiments/multitask/README.md` §4 (per-block encoder, CPRNN state carried across blocks, although `config.json` records the
continuous encoder); the paper uses only their step-1 embeddings and CPRNN. `load_run` builds the recorded configuration (used below);
`load_run(..., continuous_encoder=False, reinit_decoder_per_block=False)` gives the training-time one. The held-out likelihoods of Fig. 4a come from per-fold models,
which are not shipped (`analysis/multitask/README.md`).

Usage (CPU, about 3 s; needs `data/processed/multitask/sub_t012_full`, see `data/README.md`). These models saw every participant, so the NLL
below is an in-sample illustration.
```python
import numpy as np, torch
from diva.evaluate import load_run, load_step1, diva_nll, rnn_nll
from diva.paths import DATA, MODELS
from diva.simulate.two_armed import simulate_two_armed_bandit

M, d = MODELS / "multitask", DATA / "processed" / "multitask" / "sub_t012_full"
tid = torch.from_numpy(np.load(d / "task_ids_per_block.npy")).long()                  # (222,): 60 two-armed, 2 restless, 160 horizon blocks
i = 1                                                                                  # participant row (subid 3; row order = subids_full.npy)
X = torch.from_numpy(np.load(d / "xin_train.npy", mmap_mode="r")[i:i + 1].copy()).float()    # (1, block, trial, 5): previous choice (one-hot), reward / 100
y = torch.from_numpy(np.load(d / "c_train.npy", mmap_mode="r")[i:i + 1].copy()).float()      # (1, block, trial): choice, -100 = padding / not scored
diva, step1, rnn = load_run(M / "diva", "diva", task_ids=tid), load_step1(M / "diva", task_ids=tid), load_run(M / "rnn", "rnn", task_ids=tid)

mu, logvar = diva.encoder(X, return_per_timestep=False)                               # step-2 posterior q(z | all 222 blocks), (1, 3)
print("posterior mean", mu[0].detach().numpy().round(2), "| step-1 embedding", step1.encoder.embed.weight[i].detach().numpy().round(2))

torch.manual_seed(0)                                                                   # causal posterior-weighted NLL per trial, first two blocks
nll = [diva_nll(diva, X[:, :2], y[:, :2], N=50)[0][0], diva_nll(diva, X[:, :2], y[:, :2], N=50, id_case=False)[0][0], rnn_nll(rnn, X[:, :2], y[:, :2])[0][0]]
print("NLL per trial, two-armed blocks 1-2: DIVA {:.3f}, CPRNN {:.3f}, RNN {:.3f}".format(*nll))

two = load_step1(M / "diva_two_task")                                                  # Fig. 4f model: 10 choices in block 1 of a new schedule
env, z, g = torch.from_numpy(simulate_two_armed_bandit(0)["rewards"]), two.encoder.embed.weight[i:i + 1].detach(), torch.Generator().manual_seed(0)
temb, x, h, choices = two.task_embedding.weight[:1], torch.zeros(1, 1, 5), None, []
with torch.no_grad():
    for t in range(10):
        logits, h = two.decoder(torch.cat([x, temb[None]], -1), z, hidden=h)
        a = torch.multinomial(torch.softmax(logits[0, -1, :2], -1), 1, generator=g).item(); r = env[0, t, a].item()
        x = torch.tensor([[[float(a == 0), float(a == 1), 0.0, 0.0, r / 100]]]); choices.append(a)
print("simulated choices", choices)
```
Expected output: posterior mean `[ 0.08 0.02 -0.02]`, step-1 embedding `[ 0.2 0.17 -0.01]`, NLL DIVA 0.411, CPRNN 0.393, RNN 0.435,
choices `[1, 0, 1, 1, 1, 0, 1, 0, 1, 1]`.
