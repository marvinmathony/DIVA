# Multi-task held-out likelihoods (Fig. 4a, Table S3 4a, Methods τ statement, SI search budget)

Producer: `analysis/multitask/heldout_nll.py` from the tau-sweep evaluations of the per-task held-out models (`runs/eval/multitask/t{0,1,2}/heldout/`,
`experiments/multitask/README.md` §2: 15 seeds × 3 outer folds × 3 tasks), the per-task cognitive fits (`runs/multitask/cognitive/`,
`experiments/multitask/fit_cognitive.py`) and the frozen search results in `experiments/multitask/hyperparameters/`.
Models are fitted separately per task and evaluated on the held-out participants of the 3-fold outer cross-validation
(`diva.data.multitask.outer_folds`); every participant contributes the fold in which it was held out.

## `per_participant_nll_pertask.csv` (238 rows)
| column | content |
|---|---|
| `subid` | participant ID of the public data set (row order of all multi-task files) |
| `nll_<model>` | mean held-out negative log-likelihood per trial over the three tasks, trial-weighted: Σ_task NLL_task · n_task / Σ_task n_task |
| `nll_<model>_t0`, `_t1`, `_t2` | per-task mean NLL per trial: t0 = two-armed bandit, t1 = restless bandit, t2 = horizon task (first free choice of each game only) |
| `nvalid_t0`, `nvalid_t1`, `nvalid_t2`, `nvalid_all` | number of evaluated held-out trials |

`<model>`: `diva` (DIVA step 2, causal posterior-weighted marginal likelihood with N = 200 posterior samples, posterior tempered at τ* of
`tau_star.csv`), `cprnn` (same decoder with z = 0), `rnn` (unconstrained RNN), `best_hier` / `best_cp` (best cognitive model of each task,
hierarchical EM fit / common-process fit), `simplified_hier` / `simplified_cp` (simplified cognitive models). Network NLLs are averages over the
15 seeds of the participant's fold. Chance level of the figure = Σ_t log(#actions_t) · Σ nvalid_t / Σ nvalid_all (2, 4, 2 actions).

## `tau_star.csv` (9 rows)
`task, fold, tau, n_seeds`: posterior temperature used for DIVA in each (task, outer fold) and the number of evaluated seeds. t0/t2: the τ of
the grid {0, .1, .2, .35, .5, .7, 1} minimising the seed-averaged held-out NLL of the other two folds (`diva.evaluate.lofo_tau`). t1: the frozen
values of `experiments/multitask/hyperparameters/tau_star.csv` (historical: the published restless τ* came from a 3-seed temperature sweep;
the same rule over all available temperature evaluations gives 0.5 in every fold). Used for "τ = 0.5–1, changing the likelihoods by less than 0.01 nats per trial"
together with `../pertask_vs_joint/per_participant_nll_pertask_untempered.csv` (τ = 1).

## `selected_hyperparameters.csv` (9 rows)
`task, fold, lmbd, hidden, step1_epochs, step2_epochs, d_z, n_candidates`: per-fold DIVA winners of the per-task inner cross-validation
(`experiments/select_hp.py pooled`; 16 random configurations of the 72-point grid per fold, minimum `cv_val_loss`), from
`experiments/multitask/hyperparameters/per_task/t{k}/diva/fold{F}.json`. Used for the SI search-budget sentence (λ = 0.2 in 6 of the 9 folds;
the text says seven).

Note: the shipped values are the original outputs as parsed by pandas' default CSV parser (what the published figures consumed); a fresh run of
the analysis differs from them by at most two units in the last place in some entries.
