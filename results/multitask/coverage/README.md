# Session coverage confound (Fig. S6a, b; Table S4 S6a/S6b)

Producer: `analysis/multitask/coverage.py` on the representations of the full-cohort 3-task pool (`runs/multitask/t012`;
`analysis/multitask/representations.py`).

## `pc_has_s2_spectrum.npz`
| key | shape | content |
|---|---|---|
| `abs_r_rnn`, `var_ratio_rnn` | (10, 5) float64 / float32 | per seed: \|r(PC score, has-S2)\| and variance ratio of the first 5 PCs of the RNN h̄ averaged over all available data, session-1 participants (n = 236) |
| `abs_r_diva`, `var_ratio_diva` | (10, 3) float64 / float32 | same for DIVA ẑ (all 238 participants) |
Historical note: the step that originally wrote the RNN keys no longer existed; the analysis script reproduces them bit-exactly.

## `has_s2_decoding.csv` (3 rows)
`representation` (`rnn_all_available_data`, `diva_z`, `rnn_session1_only`), `n` (236), `pearson_r` (r between the LOO ridge prediction of has-S2
and has-S2), `r2`, `bf10_greater` (one-sided JZS BF10), `bf10_twosided`. Shipped values = original outputs as parsed by pandas' default CSV
parser (a fresh run differs by at most one unit in the last place in a few entries).

Panel c (r(trait, has-S2), Welch tests) is computed by the figure script from `../traits/trait_targets.csv` and `../demographics/participants.csv`;
panel d reads `../trait_readout/`.
