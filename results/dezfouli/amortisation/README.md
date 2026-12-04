# Step-1 embedding versus step-2 posterior, Dezfouli et al. data (Fig. S3d, left axis)

Full-cohort DIVA, d_z = 8, 30 seeds; step 2 retrained with padding-skipping (`pack_padding`) from the published step 1. Read-out = the Fig. 3b
procedure (multinomial logistic regression, one-vs-rest macro-AUC of the diagnosis, 101 participants), training-set bootstrap B = 1,000.

`readout_summary.csv` — 6 rows: `target` (`diagnosis_macroAUC`), `kind` (`rep`: one representation; `pair`: paired difference), `name`
(`z_step1` = ẑ, `mu_step2` = μ, `h_rnn` = RNN hidden state; pairs `a - b`), `point` (estimate on the full training set), `mean`, `sd`, `lo`, `hi`
(bootstrap mean, s.d. and 95 % percentile interval), `p_gt` (fraction of paired resamples with Δ > 0).

`fidelity.csv` — 30 rows: `seed` (index), `fid` (LOO ridge R² of ẑ predicted from μ), `sd_ratio` (total s.d. of μ / total s.d. of ẑ).
S4-047 and SI Section 3 report mean ± s.d. of `fid` over seeds.

Produced by `analysis/amortisation.py human --dataset dezfouli` (z: `runs/dezfouli/full_z8/diva/seed_S`; mu: `runs/dezfouli/full_z8_packed/diva/seed_S`;
h: `runs/dezfouli/full/rnn/seed_S`; S = the 30 FINAL_SEEDS in the string order of their directory names). The published mu were extracted on a
GPU; on a CPU they differ by up to 0.006, so a rerun reproduces the read-out procedure exactly but not every digit of the published values.