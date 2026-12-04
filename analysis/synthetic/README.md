# Simulated data: from trained models to `results/synthetic/`

`R=runs` (or `$DIVA_RUNS`), run layout as in `experiments/synthetic/README.md`. Every script writes to its default location under `results/`
and takes `--out` (and `--runs`, `--data`, `--models` where relevant) to write elsewhere. CPU times are for one core unless stated.

| results file | script / command | compute | model pools and inputs |
|---|---|---|---|
| `heldout_nll/per_agent_nll.csv` | `python analysis/synthetic/heldout_nll.py` | CPU, 3 min | per-fold DIVA runs `R/synthetic/dataset{D}/heldout_z1/diva` (CPRNN scored here), `R/eval/synthetic/dataset{D}/heldout/fold{F}/{diva,rnn}` (`experiments/evaluate.py synthetic_fold`), `R/synthetic/cognitive/ds{D}_fold{F}.csv` (`experiments/synthetic/fit_cognitive.py`) |
| `alpha_decoding/{per_seed_r2,seed_averaged_predictions_r2}.csv` | `python analysis/synthetic/alpha_decoding.py` | CPU, 6 min | `R/eval/synthetic/dataset{D}/heldout/fold{F}/{diva,rnn}/seed_*/latents_tensor*.pt` |
| `canonical/canonical_mu_train.csv` | `python analysis/synthetic/canonical.py [--models DIR]` | CPU, seconds | canonical full-cohort DIVA, `models/synthetic/dataset{D}/diva` |
| `environment_decoding/env_decoding_canonical.csv` | `python analysis/synthetic/environment_decoding.py [--models DIR]` | CPU, seconds | canonical DIVA and RNN, `models/synthetic/dataset{D}/{diva,rnn}` |
| `generative/regret_dataset107.csv` | `python analysis/synthetic/generative.py [--models DIR]` | CPU, 2 min | canonical DIVA of dataset 107 |
| `cognitive/best_hier_prior.csv` | `python analysis/synthetic/cognitive.py prior` | seconds | `R/synthetic/cognitive/ds{D}_fold{F}_best_em.npz` |
| `em_iterations/summary.csv` | `python analysis/synthetic/cognitive.py em_fit --dataset {synthetic,dezfouli,multitask} --model M --fold F [-D D]` (84 jobs: synthetic Q/FQ x 10 datasets x 3 folds, Dezfouli qlp/ql x 3, multi-task cog_t0-2/ill_t0-2 x 3), then `python analysis/synthetic/cognitive.py em_summary` | CPU, 1-8 h per job | raw / processed data of all three datasets (no model) |
| `tempering/tau_sweep_nll.csv` | `python analysis/synthetic/tempering.py` | seconds | `R/eval/synthetic/dataset{D}/heldout_tau/fold{F}_seed{S}.csv` = `experiments/evaluate.py heldout --diva_run R/synthetic/dataset{D}/heldout_z1/diva/fold{F}/seed_{S} --data_dir data/processed/dataset{D}/fold{F} --fold F --seed S --taus 0,0.1,0.2,0.35,0.5,0.7,1 --out ...` for S in 200, 300, 400 (GPU, about 10 min each) |
| `within_participant/per_participant_nll.csv` | `python analysis/within_participant.py` (all three datasets) | CPU, 3 min | `R/wps/synth_d{0,2,5,10,17}/{diva,rnn}` |
| `amortisation/training_agents_alpha_r2.csv` | `python analysis/amortisation.py synthetic_training --n_jobs 8` | CPU, 5 min on 8 cores | per-fold runs and evaluations of datasets 100-109 and 0-17 |
| `amortisation/{dz,n100,curve}.csv` | `python analysis/amortisation.py synthetic_pools --n_jobs 8` | CPU, 4 min on 8 cores | d_z pools `R/synthetic/dataset{D}/full_z{1,2,3,5,8}/diva`, N = 100 pools `R/synthetic/dataset{D}/n100_z{1,3}/diva` (seeds 200-600) |

The canonical models are read from `models/synthetic/` (the published ones, see `models/README_synthetic.md`). To use retrained models, copy the
picked run of each dataset (`experiments/select_hp.py pick`) to `<dir>/dataset{D}/{diva,rnn}` and pass `--models <dir>`; the d_z = 1 pool of
`synthetic_pools` is the canonical training pool itself (`R/synthetic/dataset{D}/full_z1/diva`).

The N = 100 pools (`experiments/synthetic/README.md` §5) are the canonical DIVA command (`--z 1` or `--z 3`, seeds 200-600) on
`data/processed/dataset{D}_n100` (`experiments/synthetic/make_n100_data.py`: the 100 agents `np.sort(np.random.default_rng(2026 + D).choice(200, 100,
replace=False))`, training and test arrays, sessions renumbered 0-99), `--run_dir R/synthetic/dataset{D}/n100_z{k}/diva/seed_S`.

## Cross-dataset scripts (also write the Dezfouli and multi-task results)
| results file | script / command | compute | model pools and inputs |
|---|---|---|---|
| `results/{synthetic,dezfouli,multitask}/within_participant/*.csv` | `python analysis/within_participant.py [--data_multitask DIR]` | CPU, 3 min | `R/wps/{synth_d0,2,5,10,17, dezfouli, dezfouli_block, t0, t1, t2}/{diva,rnn}/seed_*`, data `data/processed/wps/*`, `data/processed/multitask/wps/t{k}` |
| `results/synthetic/amortisation/*.csv` | `python analysis/amortisation.py synthetic_training` / `synthetic_pools` | CPU, 5 + 4 min on 8 cores | see the table above |
| `results/{dezfouli,multitask}/amortisation/{readout_summary,fidelity}.csv` | `python analysis/amortisation.py human --dataset dezfouli` / `--dataset multitask` (`--n_jobs`, `--B`) | CPU, 11 h / 3 h on one core (bootstraps) | Dezfouli `R/dezfouli/full_z8/diva`, `R/dezfouli/full_z8_packed/diva`, `R/dezfouli/full/rnn` (30 seeds); multi-task `R/multitask/t012/full_z3_fix/diva`, `R/multitask/t012/full_z3_packed/diva`, `R/multitask/t012/full/rnn` (10 seeds) |

## Full pipeline
1. Data: `python experiments/synthetic/prepare_data.py` (data/processed/).
2. Models and evaluations: `experiments/synthetic/README.md` (per-fold models + `evaluate.py synthetic_fold` + tau sweep; canonical models and
   picks; d_z, N = 100 and within-participant pools); cognitive models: `experiments/synthetic/fit_cognitive.py --dataset D --fold F`.
3. Analysis: the commands above (and `analysis/within_participant.py`, `analysis/amortisation.py`, which also cover the human datasets).
4. Figures and tables: `python figures/fig2.py`, `figures/figS1.py`, `figures/figS3.py`; `python tables/make_tables.py`.

## Verification against the published outputs
Every script was run on the published runs and evaluation outputs (mapped into this layout) and compared with the shipped files:

| results file | result |
|---|---|
| `canonical/canonical_mu_train.csv`, `environment_decoding/env_decoding_canonical.csv`, `generative/regret_dataset107.csv`, `tempering/tau_sweep_nll.csv`, `cognitive/best_hier_prior.csv`, `alpha_decoding/*.csv`, `amortisation/{dz,n100}.csv` | byte-identical |
| `heldout_nll/per_agent_nll.csv` | identical except CPRNN (up to 7.5e-6 of a summed NLL: the published CPRNN pass ran in float32 on a GPU) |
| `em_iterations/summary.csv` | value-identical from the published per-fold tables (rows here sorted by dataset name); `em_fit` reproduces the published per-fold tables exactly (checked: multi-task ill_t0 fold 0, synthetic Q dataset 100 fold 0) |
| `within_participant/per_participant_nll.csv` | byte-identical |
| `amortisation/{training_agents_alpha_r2,curve}.csv` | byte-identical |
