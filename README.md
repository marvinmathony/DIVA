# DIVA: Disentangled Individual Variation Architecture

Code for the paper's three result sections (simulated bandit data, the Dezfouli et al. 2019 clinical
dataset, and the three-task dataset of Witte et al.). This branch contains **only the scripts and
notebooks behind the figures and numbers reported in the paper**. No data, checkpoints, latents or
rendered figures are tracked; the `.gitignore` blocks them.

Code names predate the paper's terminology: `idrnn` = DIVA, `vanilla` = unconstrained RNN,
`cp_rnn` = DIVA with its latent zeroed (CPRNN). Display labels are mapped at plot time in
`nature_plot_style.py`.

## Layout

| Purpose | Files |
|---|---|
| Models, training, held-out evaluation | `modelsandtraining.py`, `run_Q_model.py`, `testing_script.py`, `eval_marginal_heldout.py`, `eval_matched_pair_heldout.py` |
| Cognitive-model fits (EM hierarchical + common-process) | `RL_fittingfunctions2.py`, `dezfouli_cog_model.py`, `thalmann_cog_model*.py`, `compute_synthetic_cog_nll_*.py` |
| Nested cross-validation (Optuna HP search, per-fold winners, canonical retrain) | `nested_cv/`, `submit_nested_cv.sh`, `apply_per_key_mode.py`, `pooled_nested_nll.py` |
| Posterior tempering (cold posterior, one τ per outer fold) | `diag_*_temperature.py`, `diag_dezfouli_marg_depth.py`, `build_pertask_tau_tree.py` |
| Data preparation | `data_generation.py`, `sim_Q_data.py`, `make_synthetic_folds.py`, `load_dezfouli.py`, `load_thalmann*.py`, `build_thalmann_full_data.py`, `build_pooled_subsets*.py`, `build_wps_*.py` |
| Environment simulators for the generative analyses | `simulate_dezfouli_bandit.py`, `simulate_two_armed_bandit.py`, `simulate_restless_bandit.py` |
| Figure notebooks | `synthetic_publication_panels.ipynb`, `dezfouli_publication_panels.ipynb`, `thalmann_results.ipynb` |
| Headless figure runners (execute the notebook cells listed below) | `run_synthetic_fig_panelc.py`, `run_dezfouli_fig_cont30_tau.py`, `run_thalmann_fig_tau.py` |

Cell numbers below are 0-based indices over the notebook's **code cells**.

## Figure provenance

### Fig. 2, simulated data (`synthetic_publication_panels.ipynb` cell 12)

Population cohort = datasets 100–109. Pipeline driver: `run_population_replication.sh`
(nested CV via `nested_cv/`), then `run_pop_finish.sh`, `run_pop_ce.sh`, `run_pop_envdecode.sh`.

| Panel | Input | Producer |
|---|---|---|
| a | `final_plots/synthetic/nested_cv_z1_pop/dataset*/nested_cv_summary.json`, `cp_rnn_nll_nestedcv_pop.csv`, `cog_nll_perfold_synthetic_marginal_pop.csv` | `analyze_synthetic_nested_cv.py`, `compute_cp_rnn_nll_nestedcv.py`, `compute_synthetic_cog_nll_perfold.py` + `compute_synthetic_cog_nll_marginal.py` |
| b | same summary JSONs (dimension-matched LOO ridge R²) | `analyze_synthetic_nested_cv.py` |
| c | canonical latents of the median-|r| dataset | `extract_canonical_latents.py` |
| d | `env_decoding_canonical_pop.csv` | `decode_environment_canonical.py` |
| e | `plots_dataset107/step1_three_regressions.npz` | `analyze_synthetic_three_regressions.py` (via `run_pop_ce.sh`, `collect_pop_ce.py`) |

### Fig. 3, Dezfouli et al. data (`dezfouli_publication_panels.ipynb` cell 17, `Z_DIM = 3`)

| Panel | Input | Producer |
|---|---|---|
| a | `final_plots/dezfouli_z3_full_cont30_tau/per_participant_nll.csv` | continuous-encoder retrains and causal marginal evaluation: `submit_dezfouli_cont30.py` → `run_dezfouli_eval_fold.sh` → `eval_matched_pair_heldout.py` → `aggregate_dezfouli_marginal.py`; τ fitted leave-one-fold-out with `diag_dezfouli_temperature.py`; cognitive-model and RNN columns carried from `analyze_dezfouli_nested_cv.py` (cog fits: `dezfouli_cog_model.py`) |
| b, c | `canonical/idrnn/all_30_step1_z.npy`, `latents_train_step1.npy` | `extract_canonical_latents_dezfouli.py`; SVM/McNemar variants in `panelb_svm_decoding.py` |
| e | `three_regressions_dezfouli_fix419.npz` (cached as `panel_e_omnibus_bootstrap.npz` by cell 15) | `analyze_dezfouli_three_regressions.py --idrnn_seed_override 419 --out_suffix _fix419` |

Supplementary latent-dimension figure: cell 18 of the same notebook.

### Fig. 4, three-task data (`thalmann_results.ipynb` cell 44, `PANEL_A_SOURCE = "pertask"`)

| Panel | Input | Producer |
|---|---|---|
| a | `final_plots/thalmann_z3_pertask_pooled_tau/{per_participant_nll_marginal.csv, nll_means.json}` | per-task models: `submit_pertask_retrain.py` (HP winners from `pooled_nested_nll.py`) → `submit_pertask_chain.py` → `run_pertask_eval_fold.sh` → `eval_marginal_heldout.py`; τ from `diag_pertask_temperature.py` applied by `build_pertask_tau_tree.py`; `aggregate_marginal_nll_pertask.py`; cognitive models `thalmann_cog_model_3task.py`, `thalmann_cog_model_3task_pertask.py` |
| b | `final_plots/thalmann_z3_s2_full/regret/step1_cross_task_regret_ffc.npz` | `analyze_cross_task_regret_canonical.py` (`REGRET_SUFFIX=_ffc N_RNG_SEEDS=100`) on the pooled two-task canonical model (`run_thalmann_canonical_full.py`, `extract_canonical_latents_thalmann.py`) |
| c–g | `final_plots/thalmann_z3_s2_3task_full/decoding/*`, `final_plots/thalmann_z3_ds_*/decoding/seed_averaged_decoding.csv`, `final_plots/thalmann_z3_datascaling_s1x/datascaling_panel.csv` | `seed_averaged_representation.py`, `compute_loo_r2_traintest_bootstrap_perfold.py`, `compute_loo_r2_canonical_bf.py`, `analyze_z2_seed_matched.py`, `compute_s1extract_panel.py`, `compute_datascaling_traintest_bootstrap_perfold.py`, `compute_datascaling_canonical_bf.py` (batch wrappers: `compute_loo_r2_perfold.sbatch`, `compute_datascaling_perfold.sbatch`, `run_pooled_3task_consistency.sbatch`) |

### Supplementary figures

| Figure | Scripts |
|---|---|
| `step1_nll_within_participant` | `build_wps_splits.py`, `build_wps_dezfouli_block.py`, `submit_wps_arm.py`, `eval_wps_nll.py`, `plot_wps_step1_nll.py`; in-context checks `eval_wps_horizon_position.py`, `eval_wps_context_check.py` |
| `thalmann_nll_pertask_vs_joint` | joint arm `submit_joint_fix_arm.py` → `run_t012uw_eval_fold.sh` → `aggregate_marginal_nll_t012.py`; `plot_thalmann_pertask_vs_joint.py` |
| `supp_synthetic_latent_grid` | `compute_synthetic_latent_grid.py`, `analyze_synthetic_canonical_step1_decoding.py`; rendered by `synthetic_publication_panels.ipynb` cell 16 |
| `supp_loo_r2_extraction`, `supp_coverage_confound`, `supp_pc1_axis_scenarios`, `supp_axis_returners175`, `supp_axis_alldata236`, `supp_datascaling_regimes` | `thalmann_results.ipynb` cells 48–54 on `analyze_s1extract_decoding.py`, `compute_s1extract_panel.py`, `compute_mixedcorr_panel.py`, `compute_confound_units.py`, `analyze_vanilla_axis.py`, `analyze_confound_causal.py` |

Fig. 1 and the supplementary architecture overview are assembled by hand and are not generated here.

## Running

Nested cross-validation for any dataset goes through one driver (stages a–g, see
`REPLICATION_DEZFOULI_THALMANN.md` §2):

```bash
bash submit_nested_cv.sh <synthetic|dezfouli|thalmann> stage_a_optuna --hypothesis_z 3 --run_suffix _z3
```

The launcher scripts target a SLURM cluster and hard-code the conda environment path; adjust
`submit_nested_cv.sh`, `nested_cv/launch.py` and the `*.sbatch` headers for another system.

Environment: Python 3.9, numpy 1.26, pandas 2.3, scipy 1.13, scikit-learn 1.6, torch 2.6,
matplotlib 3.9, pingouin 0.5.5 (Bayes factors), optuna, joblib. Figure cells need no GPU.

Raw data are not included. Dezfouli et al. 2019 and Witte et al. provide their datasets; synthetic
data are generated by `data_generation.py` through the `prep_synth` stage.
