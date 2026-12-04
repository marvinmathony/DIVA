# Dezfouli et al. analyses: trained runs -> `results/dezfouli/`

Every script takes `--out` (default: the shipped `results/` location) and reads runs from `runs/` (or `$DIVA_RUNS`) in the layout of
`experiments/dezfouli/README.md`; data from `data/processed` (`experiments/dezfouli/prepare_data.py`).

| results file | script / command | compute | model pools and inputs |
|---|---|---|---|
| `heldout_nll/per_participant_nll.csv`, `heldout_nll/diva_tau_sweep.csv` (Fig. 3a) | `python analysis/dezfouli/heldout_nll.py` | CPU, < 1 min | tau sweeps `runs/eval/dezfouli/heldout/fold{F}_seed{S}.csv` of `runs/dezfouli/heldout_z8_packed/diva` (10 seeds per fold); `runs/dezfouli/heldout/rnn/fold{F}/seed_{S}` (30 seeds); `runs/dezfouli/cognitive/fold{F}/` (`experiments/dezfouli/fit_cognitive.py`) |
| `diagnosis_readout/auc_bootstrap.npz` (Fig. 3b, S9d) | `python analysis/dezfouli/diagnosis_readout.py readout --dz k --n_jobs 32` for k in 1 2 3 5 8 10 12, then `... merge` | CPU, ~8 h on 32 cores per d_z | `runs/dezfouli/full_z{k}/diva/seed_{S}/step1_z_lookup.npy` and `runs/dezfouli/full/rnn/seed_{S}`, S = `FINAL_SEEDS` + 420-489 (100 each) |
| `diagnosis_readout/auc_permutation_null.npz` (Results: chance of the LOO AUC slightly below 0.5) | `python analysis/dezfouli/diagnosis_readout.py null --dz 8 --n_jobs 32` | CPU, ~1.5 h on 32 cores | as above (d_z = 8) |
| `generative/perseveration.csv` (Fig. 3c) | `python analysis/dezfouli/generative.py` | GPU ~1 min (CPU ~3 min, different sampling stream) | `runs/dezfouli/full_z8/diva/seed_412` (step-1 CPRNN + embeddings; seed from `experiments/dezfouli/hyperparameters/canonical/diva_choice.json`) |
| `latents/diva_step1_z_dz8.csv` (Fig. S4) | `python analysis/dezfouli/latents.py` | CPU, seconds | `runs/dezfouli/full_z8/diva/seed_412/step1_z_lookup.npy` |
| `dz_ablation/heldout_nll_dz.csv` (Fig. S10b) | `python analysis/dz_ablation.py nll` (all three datasets) | CPU, < 1 min | tau sweeps `runs/eval/dezfouli/heldout_z{k}/fold{F}_seed{S}.csv` of the padded per-fold pools `runs/dezfouli/heldout_z{k}/diva` (10 seeds per fold), plus `heldout_nll/per_participant_nll.csv` |

Run layout (`experiments/README.md`): S10b uses the padded per-fold pools `runs/dezfouli/heldout_z{k}/diva/fold{F}/seed_{S}` (k in 1, 2, 3,
5, 8, 10, 12; d_z = 8 is the step-1 source of the Fig. 3a models) and their tau sweeps `runs/eval/dezfouli/heldout_z{k}/`, without the
pack_padding retrain (`experiments/dezfouli/README.md` §5); the 100-seed full-cohort pools of every d_z are `runs/dezfouli/full_z{k}/diva/seed_{S}`
(§3 with `--z k`; k = 8 is the canonical pool).

Verification against the published outputs (`runs/` mapped onto the original run directories and evaluations):
`heldout_nll` tau sweep, DIVA, CPRNN and cognitive columns byte-identical, RNN column within 1.2e-7 (float32 on a different CPU);
`latents` byte-identical; `generative` byte-identical on an H100 GPU; `dz_ablation/heldout_nll_dz.csv` byte-identical (all three datasets).
The read-out bootstrap was verified on a prefix: the first 16 resamples (same `default_rng(2026)` stream) of d_z = 1, 8 and 12 reproduce the
shipped per-class AUCs exactly with the stacks rebuilt from the runs; the first 8 label permutations reproduce the shipped null exactly.

## Full pipeline
1. Data: `python data/download.py`, `python experiments/dezfouli/prepare_data.py` (`data/README.md`).
2. Training and held-out evaluation: `experiments/dezfouli/README.md` (cognitive models, per-fold DIVA and RNN pools with their tau sweeps,
   full-cohort pools of every d_z, the padded per-fold d_z pools above).
3. Analyses: the commands in the table above (and `analysis/dz_ablation.py nll|synthetic|multitask` for Figs. S9 and S10).
4. Figures and tables: `python figures/fig3.py`, `figS4.py`, `figS9.py`, `figS10.py`; `python tables/make_tables.py` (or `make`).
