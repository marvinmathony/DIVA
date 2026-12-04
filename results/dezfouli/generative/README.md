# Dezfouli et al.: perseveration in observed and simulated behaviour (Fig. 3c)

## `perseveration.csv` (101 rows)

| column | content |
|---|---|
| `subid`, `diag` | participant (0..100) and diagnosis |
| `perseveration_observed` | within-block probability of repeating the previous choice in the participant's own choices (Methods Eq. perseverance) |
| `perseveration_env_noise_marg` | same statistic of the canonical DIVA model (d_z = 8, seed 412) conditioned on the participant's step-1 embedding, averaged over 100 environments drawn from the task's generative schedule (12 blocks, good-arm reward probability 0.25/0.125/0.08, other arm 0.05, the participant's own block lengths) with independent decision noise |

Values are float32 (as computed); read them with `.astype(numpy.float32)` to recover the exact numbers.
Used by: Fig. 3c (omnibus BF10, BIC approximation), Table S3 rows 3c (η², F, p, BF), Results η² ± s.d. (stratified bootstrap,
B = 2,000, computed in `tables/stats/fig3.py`).
Producer: `python analysis/dezfouli/generative.py` from the canonical full-cohort run `runs/dezfouli/full_z8/diva/seed_412` (step-1 CPRNN and
embeddings) and `data/processed/dezfouli_all101_fix`; byte-identical on an H100 GPU (the choice sampling stream of torch differs on CPU).
