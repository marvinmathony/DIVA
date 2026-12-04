# Multi-task analyses (Witte, Thalmann & Schulz data; Fig. 4, S2, S6-S8)

Scripts that turn the trained multi-task runs (`runs/`, layout of `experiments/multitask/README.md`), the processed arrays
(`data/processed/multitask/`) and the raw data (`data/raw/`) into the shipped files under `results/multitask/`. Every script takes `--out`
(default `results/multitask`) so it can write to a scratch directory; `common.py` holds the shared pieces (cohort, switch rates, representation
stacks, the leave-one-out ridge read-out and its bootstrap).

| results file | script | command | compute | inputs (model pools) |
|---|---|---|---|---|
| `heldout_nll/per_participant_nll_pertask.csv`, `tau_star.csv`, `selected_hyperparameters.csv`; `pertask_vs_joint/per_participant_nll_{pertask_untempered,joint}.csv` | `heldout_nll.py` | `python analysis/multitask/heldout_nll.py` | CPU, seconds | `runs/eval/multitask/t{0,1,2}/heldout/` (tau sweeps of the per-task held-out models, §2), `runs/eval/multitask/t012/heldout/` (joint models, §3), `runs/multitask/cognitive/` (`experiments/multitask/fit_cognitive.py`), `experiments/multitask/hyperparameters/` |
| `traits/trait_targets.csv`, `demographics/participants.csv` | `participants.py` | `python analysis/multitask/participants.py` | CPU, seconds | `data/raw` (+ the CFA factor file provided by the original authors, see `data/README.md`) |
| (`runs/multitask/representations/*.npy`, not shipped) | `representations.py` | `python analysis/multitask/representations.py` | CPU, ~1 min per RNN seed and pool (70 forward passes), 16 GB | full-cohort pools `runs/multitask/t012/{full_z3/diva,full/rnn}` (§4) and `runs/multitask/<sub>/{full_z3/diva,full/rnn}` (§4, data scaling); `data/processed/multitask/sub_<sub>_full` |
| `trait_readout/loo_r2_{session1_extraction,all_available_data,returners_both_sessions}.csv` | `trait_readout.py` | `python analysis/multitask/trait_readout.py --n_jobs 32` | CPU, ~45 core-hours (42 bootstrap units of B = 500); 1.5 h on 32 cores | representations of the 3-task pool |
| `pc1_axis/diva_pc1_switch_rates.csv`, `pc1_axis/pc1_scenarios.csv` | `pc1_axis.py` | `python analysis/multitask/pc1_axis.py` | CPU, seconds | representations of the 3-task pool, `sub_t012_full/c_train.npy` |
| `coverage/pc_has_s2_spectrum.npz`, `coverage/has_s2_decoding.csv` | `coverage.py` | `python analysis/multitask/coverage.py` | CPU, ~15 s | representations of the 3-task pool |
| `datascaling/wm_readout_{session1_extraction,both_sessions}.csv` | `datascaling.py` | `python analysis/multitask/datascaling.py --n_jobs 28` | CPU, ~35 core-hours (28 bootstrap units of B = 500); 1.5 h on 28 cores | representations of the 7 data-scaling pools |
| `generative/regret_per_participant.csv` | `generative.py` | `python analysis/multitask/generative.py --device cuda` | GPU (published: NVIDIA V100) or CPU, ~1 min | 2-task full-cohort pool `runs/multitask/s2/full_z3/diva/seed_*` (§4; seed 401 by the lowest inner-CV validation loss), `data/raw` |

Run layout assumed beyond `experiments/multitask/README.md` (which does not name these directories): evaluation CSVs at
`runs/eval/multitask/t{0,1,2}/heldout/fold{F}_seed{S}.csv` (tau sweeps, `experiments/evaluate.py heldout --taus ...`) and `runs/eval/multitask/t012/heldout/fold{F}_seed{S}.csv`
(joint arm, untempered); data-scaling pools at `runs/multitask/<sub>/{full_z3/diva,full/rnn}/seed_S` for sub in t0, t1, t2, t01, t02, t12 (the t012
constellation is the 3-task pool `runs/multitask/t012`); the 2-task model of Fig. 4f at `runs/multitask/s2/full_z3/diva/seed_S`.

## Full pipeline
1. Data: `python data/download.py`, then `python experiments/multitask/prepare_data.py` (`data/README.md`).
2. Training and held-out evaluation: `experiments/multitask/README.md` §1-4 (per-task, joint and full-cohort pools, tau sweeps);
   cognitive models: `python experiments/multitask/fit_cognitive.py --fold F` for F = 0, 1, 2.
3. Analysis (this directory): `heldout_nll.py`, `participants.py`, `representations.py`, then `trait_readout.py`, `pc1_axis.py`, `coverage.py`,
   `datascaling.py`, `generative.py`.
4. Figures and tables: `python figures/fig4.py`, `figS2.py`, `figS6.py`, `figS7.py`, `figS8.py`; `python tables/make_tables.py`.

## Verification against the published outputs
Each script was run on the published runs and evaluation tables (mapped into the layout above) and compared with the original pipeline's
output files (bit-level, after parsing both with pandas' round-trip parser):
- `heldout_nll.py`: per-task tables (tempered and untempered) exact; joint arm: network columns exact, the four cognitive columns within
  4.4e-16 (pooled here from the per-task fits; the original read a separate combined-fit file; not used by Fig. S2).
- `participants.py`, `pc1_axis.py`, `coverage.py` (including the S6a spectrum whose original writer no longer existed): exact.
- `trait_readout.py`: exact, including all 42 bootstrap SDs (full B = 500 rerun with the original generator streams); in
  `loo_r2_all_available_data.csv` the DIVA columns differ by <= 1e-16 because the original copied them through a CSV file.
- `representations.py`: DIVA embeddings and all-data RNN averages exact for all 7 pools; the session-1 RNN averages exact for the 3-task
  pool cache of Fig. 4b / S6 / S7; the published session-1 caches of the data-scaling pools (used for Fig. 4e, including its t012 point) came
  from an earlier version of the extraction and differ by <= 4.6e-7 (float32).
- `datascaling.py`: with the published representation caches, bootstrap SDs exact and point estimates within 1e-16 (the original passed
  them through a CSV); with freshly extracted representations, Fig. S8 values exact and Fig. 4e values within 2.2e-6.
- `generative.py`: observed regrets exact; DIVA roll-outs exact on an NVIDIA V100, the GPU type of the original run. torch's multinomial
  sampling is device dependent: on an H100 the values differ by up to 0.0066 (0.3 %), on a CPU the draw differs (r = 0.99 with the published values).
The shipped CSVs are copies of the original outputs as parsed by pandas' default parser (the values the published figures consumed); they
differ from a fresh analysis run by at most a few units in the last place in some entries.
