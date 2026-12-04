# Dezfouli et al.: canonical DIVA embedding (Fig. S4)

## `diva_step1_z_dz8.csv` (101 rows)

Step-1 embedding ẑ of the canonical full-cohort DIVA model (d_z = 8; seed 412 = minimum inner-validation loss over 30 seeds;
H = 10, λ = 0.2, 3000 step-1 epochs). Columns: `subid` (0..100), `diag`, `z1`..`z8` (float32 as stored by the model; read with
`.astype(numpy.float32)`). Used by: Fig. S4 (z-scored per dimension) and Table S4 rows S4 (one-way ANOVA per dimension).
Producer: `python analysis/dezfouli/latents.py` from `runs/dezfouli/full_z8/diva/seed_412/step1_z_lookup.npy` (seed from
`experiments/dezfouli/hyperparameters/canonical/diva_choice.json`); the same embeddings ship with the model in `models/dezfouli/diva`.
