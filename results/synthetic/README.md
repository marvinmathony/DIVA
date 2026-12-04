# results/synthetic

Derived data of the simulated (synthetic) datasets. The main-text cohort is datasets 100–109 (ten independent draws of 200 learning rates
α ~ U(0.1, 0.9), 200 trials each; nested 3-fold CV, 133/67 agents per fold). Datasets 0, 1, 2, 3, 5, 7, 10, 12, 15, 17 are an earlier cohort
that shares one α vector across datasets; it enters only Fig. S1 (datasets 0, 2, 5, 10, 17) and Fig. S3a.

| directory | paper items | model pool |
|---|---|---|
| `heldout_nll/` | Fig. 2a, Table S3 rows 2a, Results NLL numbers | per-fold nested-CV models |
| `alpha_decoding/` | Fig. 2b, Table S3 row 2b | per-fold nested-CV models |
| `canonical/` | Fig. 2c, Table S3 row 2c, |r| range | **canonical full-cohort models** |
| `environment_decoding/` | Fig. 2d, Table S3 rows 2d | **canonical full-cohort models** |
| `generative/` | Fig. 2e, Table S3 rows 2e | **canonical full-cohort models** |
| `cognitive/` | Methods: fitted prior β ≈ 3.0 ± 0.2 | hierarchical cognitive fits |
| `tempering/` | Methods: τ = 1 in 23/30 folds | per-fold nested-CV models |
| `em_iterations/` | Methods: EM 20 vs 100 iterations (all datasets) | hierarchical cognitive fits |
| `within_participant/` | Fig. S1 (synthetic panel), Table S4 S1 rows | within-participant split models |
| `amortisation/` | Fig. S3a–c, Table S4 S3a–S3c rows, SI Section 3 | a: per-fold models; **b, c: canonical-recipe full-cohort models** |
| `dz_ablation/` | Figs. S9, S10 (owned by the d_z-ablation figures) | |

The canonical full-cohort models (all 200 agents, modal hyper-parameters of the nested CV, one seed per dataset picked by the minimum composite
training loss; `models/synthetic/`) feed `canonical/`, `environment_decoding/`, `generative/` and `amortisation/{dz,n100,curve}.csv`. They were
trained with an earlier version of the training code; see `experiments/synthetic/README.md`, section 3.
