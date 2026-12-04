# Decoding the learning rate from held-out agents (Fig. 2b)

`per_seed_r2.csv` — 1,800 rows (10 datasets × 3 folds × 2 models × 30 seeds): `dataset`, `fold`, `model` (`DIVA`: step-2 posterior mean μ,
d_z = 1; `RNN`: time-averaged hidden state projected to 1 PC), `seed`, `r2` = leave-one-out ridge R² of the true α over the fold's 66–67
held-out agents (standardisation and PCA fitted on the fold's training agents; RidgeCV penalty in {0.1, 1, 10, 100, 1000}).

`seed_averaged_predictions_r2.csv` — 60 rows: the same read-out scored once on the LOO predictions averaged over the 30 seeds
(`r2_seed_averaged_predictions`), per dataset, fold and model.

Fig. 2b, the Results numbers (0.49 ± 0.01 vs 0.31 ± 0.03) and Table S3 row 2b use the **mean of the per-seed R²** (`per_seed_r2.csv`, averaged
over seeds, then folds). The Methods describe the seed-averaged-prediction variant, which gives 0.600 vs 0.441 (second file).

Produced by `analysis/synthetic/alpha_decoding.py` from the per-seed latents of `experiments/evaluate.py synthetic_fold` (per-fold models);
seeds in the order of their run-directory names.