# Regret versus learning rate (Fig. 2e)

`regret_dataset107.csv` — 200 rows (the training agents of dataset 107): `agent`, `alpha` (true learning rate), `regret_observed` (mean regret
per trial of the agent's own choices in its own environment: best arm's reward minus the obtained reward), `regret_env_noise_marg` (mean regret
of DIVA's CPRNN conditioned on the agent's μ, averaged over 100 environments drawn from the task's generator with independent policy noise).

Fig. 2e, Table S3 rows 2e and the Results r = −0.04 ± 0.07 / −0.43 ± 0.05 correlate both columns with `alpha` (bootstrap s.d.: B = 2,000,
`numpy.random.default_rng(1)` shared by the two bars in this order). Uses the canonical full-cohort model of dataset 107 (seed 408).

Produced by `analysis/synthetic/generative.py --datasets 107` (canonical model `models/synthetic/dataset107/diva`; environments drawn with
seed 99 + 107 by the generator variant whose Python `random` draws are seeded too, so they are reproducible).