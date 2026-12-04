# Dezfouli et al.: diagnosis read-out (Fig. 3b, Fig. S9d)

## `auc_bootstrap.npz`

Leave-one-out decoding of the diagnosis (Healthy / Depression / Bipolar, n = 101) from DIVA's step-1 embedding z (full-cohort models)
and from the unconstrained RNN's trial-averaged hidden state h (PCA-projected to d_z components inside every LOO fold); balanced
multinomial logistic regression, class probabilities averaged over 100 seeds per architecture, one-vs-rest AUC per class.
Uncertainty: 1,000 bootstrap resamples of the regression's training set (`numpy.random.default_rng(2026).integers(0, 101, (1000, 101))`),
shared by both architectures (paired).

| key | shape | content |
|---|---|---|
| `dz` | (7,) | latent dimensionality d_z = 1, 2, 3, 5, 8, 10, 12 (RNN: number of principal components) |
| `diag_order` | (3,) | class order of the last axis: Healthy, Depression, Bipolar |
| `auc_diva` | (7, 1000, 3) | one-vs-rest AUC of DIVA z per d_z, resample and class |
| `auc_rnn` | (7, 1000, 3) | same for RNN h |
| `n_seeds` | () | 100 |

The macro-AUC of a resample is the mean over the class axis and ΔAUC = macro DIVA − macro RNN (both bit-identical to the arrays of the
original analysis); the resampling indices are regenerated from the seed above.
Used by: Fig. 3b (d_z = 8), Table S3 rows 3b, Results/caption AUC numbers; Fig. S9d, Table S4 rows S9d and the SI d_z section.
Producer: `python analysis/dezfouli/diagnosis_readout.py readout --dz k` (k = 1, 2, 3, 5, 8, 10, 12) and `... merge`, from the full-cohort
pools `runs/dezfouli/full_z{k}/diva` and `runs/dezfouli/full/rnn` (100 seeds each; about 8 h on 32 cores per d_z). Verified on the first
16 resamples (d_z 1, 8, 12; exact).

## `auc_permutation_null.npz`

Chance level of the Fig. 3b read-out (Results: "chance is slightly below 0.5 due to the leave-one-out fitting procedure"): the plain LOO
read-out (no resampling) with the diagnosis labels permuted 200 times (`numpy.random.default_rng(7)`), d_z = 8, 100 seeds per architecture.
Keys: `z`, `h` (200, 3) per-class AUC of DIVA z and RNN h per permutation; `obs_z`, `obs_h` (3,) the unpermuted read-out; `class_counts` (3,).
Null macro-AUC (mean over classes and permutations): DIVA 0.484, RNN 0.464. Producer: `python analysis/dezfouli/diagnosis_readout.py null --dz 8`
(about 1.5 h on 32 cores; verified on the first 8 permutations). Historical note: in the original repository this was an untracked helper
script outside the repository.
