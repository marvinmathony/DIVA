# Leave-one-out read-out of traits from the representations (Fig. 4b, S6d, Tables S3 4b / S4 S6d, SI coverage section)

Producer: `analysis/multitask/trait_readout.py` (read-out in `analysis/multitask/common.py`) on the representations of the full-cohort
3-task pool (`runs/multitask/t012`, 10 DIVA and 10 RNN seeds; `analysis/multitask/representations.py`).
Representations: DIVA's step-1 embeddings ẑ (d_z = 3) and the RNN's trial-averaged hidden state h̄, projected per fold onto its first 3 principal
components. LOO ridge regression (penalty from {1e-3, …, 1e3} by inner LOO), predictions averaged over seeds and scored once. Cohort per target:
session-1 participants with a finite target (n = 236; working memory n = 175).

## `loo_r2_session1_extraction.csv`, `loo_r2_all_available_data.csv` (14 rows each)
`target, n, diva_r2, rnn_r2, diva_sd, rnn_sd, diva_bf10, rnn_bf10, diva_perm_p, rnn_perm_p`:
canonical LOO R², SD over B = 500 training-set bootstrap resamples, one-sided JZS BF10 of r(ŷ, y) > 0, permutation p (10,000 permutations;
smallest attainable value 1/10,001). The two files differ only in the RNN columns: h̄ averaged over session-1 blocks only (main-text
convention, Fig. 4b) or over all available data of each participant (Fig. S6d). The DIVA columns are identical (z does not depend on extraction).

## `loo_r2_returners_both_sessions.csv` (8 rows)
`arch, trait, n, r2, pearson_r, bf10_greater, perm_p` for the returners (n = 175) with h̄ averaged over both sessions, for PANAS+,
PANAS−, curiosity and openness. Used only for the SI statement that no questionnaire measure is decodable under any regime (R² ≤ 0.002).

Note: shipped values = original outputs as parsed by pandas' default CSV parser; a fresh analysis run differs by at most a few units in the
last place in some entries.
