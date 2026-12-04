# Decoding the environment condition (Fig. 2d)

`env_decoding_canonical.csv` — 30 rows (10 datasets × 3 representations): `dataset`, `model` (`DIVA_z`: canonical DIVA's μ; `CPRNN_h`: hidden
state of DIVA's CPRNN; `RNN_h`: hidden state of the canonical unconstrained RNN), `n_features` (= 1, dimension after PCA to d_z),
`latent_dim` (raw dimension), `accuracy` (mean 5-fold stratified cross-validated accuracy of a logistic regression on the 200 training agents'
time-averaged representations; three conditions, chance 1/3), `accuracy_sd_over_cv_folds`.

Uses the canonical full-cohort models (`models/synthetic/dataset{D}/{diva,rnn}`, see `../canonical/README.md`). Produced by
`analysis/synthetic/environment_decoding.py`; the condition labels are replayed from the simulation's seeded numpy stream
(`diva.simulate.synthetic.reward_schedule(1 + 1000 D)`).