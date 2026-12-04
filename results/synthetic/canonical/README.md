# Canonical full-cohort model: μ versus α (Fig. 2c)

`canonical_mu_train.csv` — 2,000 rows: `dataset` (100–109), `seed` (the dataset's canonical DIVA seed), `agent` (0–199), `alpha` (true
learning rate), `mu` (step-2 posterior mean, d_z = 1, of the canonical model on its 200 training agents).

Fig. 2c plots dataset 100 (|r| closest to the median of the ten; 100 and 105 tie, the lower id is used); the Results |r| = 0.84 ± 0.01
(range 0.77–0.87) and Table S3 row 2c use all ten datasets.

The canonical model of a dataset is DIVA retrained on all 200 agents with the modal nested-CV hyper-parameters (λ 0.2, d_z 1, 10 units, 3,000 +
3,000 epochs; 30 seeds, last checkpoint), one seed picked by the minimum composite training loss (`nested_cv.select_canonical --mode pick`).
These models are pending a methodological decision and may be replaced; only this directory, `environment_decoding/`, `generative/` and
`amortisation/{dz,n100,curve}.csv` depend on them.

Produced by `analysis/synthetic/canonical.py` from the canonical models in `models/synthetic/dataset{D}/diva` (`--models` for another set).