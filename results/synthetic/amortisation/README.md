# Step-1 embeddings versus step-2 posteriors, simulated data (Fig. S3a–c)

Notation: `r2_z` = leave-one-out ridge R² of the true α from the step-1 embedding ẑ; `r2_mu` = the same from the step-2 posterior mean μ
(time-averaged); `fid` = fidelity, LOO ridge R² of the standardised ẑ predicted from μ (mean over embedding dimensions). All read-outs are on
the agents the model was trained on (RidgeCV penalty in {0.1, 1, 10, 100, 1000}).

| file | rows | content | paper |
|---|---|---|---|
| `training_agents_alpha_r2.csv` | 60 | `cohort` (`main`: datasets 100–109; `further`: 0–17), `dataset`, `variant` (`RNN_h_1PC`, `step1_z`, `step2_mu`), `r2`: mean over 30 seeds × 3 folds of the per-fold models, read out on each fold's training agents | Fig. S3a, S4-022..024 |
| `dz.csv` | 250 | `pool` (`dz`), `d_z` ∈ {1, 2, 3, 5, 8}, `dataset` (100–109), `seed` (200–600), `n` (200 agents), `r2_z`, `r2_mu`, `fid` | Fig. S3b circles, S4-025..034 |
| `n100.csv` | 200 | `pool` (`n100`: models trained on a random half of the agents; `n200_same`: the N = 200 models scored on the same 100 agents), `d_z` ∈ {1, 3}, `dataset`, `seed`, `n`, `r2_z`, `r2_mu`, `fid` | Fig. S3b squares, S4-035..038 |
| `curve.csv` | 500 | `pool` (`t200_on{N}`), `n_trials` N ∈ {10, 20, 50, 100, 200} (μ computed from the first N trials; ẑ always from all 200), `d_z` ∈ {1, 3}, `dataset`, `seed`, `n`, `r2_z`, `r2_mu`, `fid` | Fig. S3c, S4-039..046 |

The figure and tests average the five seeds per dataset first. `dz.csv`, `n100.csv` and `curve.csv` come from full-cohort models trained
with the canonical recipe (the d_z = 1 pool is the canonical pool of `../canonical/`); they depend on the pending canonical-model decision.

Produced by `analysis/amortisation.py synthetic_training` (per-fold runs and `runs/eval/...` latents) and
`analysis/amortisation.py synthetic_pools` (pools `runs/synthetic/dataset{D}/full_z{k}/diva` and `runs/synthetic/dataset{D}/n100_z{k}/diva`; see analysis/synthetic/README.md).