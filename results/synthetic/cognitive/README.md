# Fitted population prior of the best (forgetful Q-learning) hierarchical model

`best_hier_prior.csv` — 30 rows (10 datasets × 3 outer folds): `dataset`, `fold`, and the final EM prior N(m, v) (20 iterations, fitted on the
fold's 133 training agents) in the unconstrained parameterisation: `m_logit_alpha`, `v_logit_alpha`, `m_log_beta`, `v_log_beta`.

Methods ("the prior recovers β ≈ 3.0 ± 0.2"): mean over folds of exp(m_log_beta) ± mean over folds of exp(m_log_beta)·sqrt(v_log_beta), i.e. the
fitted prior's s.d. in β units (the generative β is 3 for every agent).

Produced by `analysis/synthetic/cognitive.py prior` from `runs/synthetic/cognitive/ds{D}_fold{F}_best_em.npz`
(`experiments/synthetic/fit_cognitive.py --dataset D --fold F`).