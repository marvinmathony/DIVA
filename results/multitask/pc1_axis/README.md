# Exploration / working-memory axis (Fig. 4c, 4d, S7, Tables S3 4c/4d, S4 S7)

Producer: `analysis/multitask/pc1_axis.py` on the representations of the full-cohort 3-task pool (`runs/multitask/t012`, 10 seeds per
architecture; `analysis/multitask/representations.py`), the choices in `data/processed/multitask/sub_t012_full/c_train.npy` and
`../traits/trait_targets.csv`.

## `diva_pc1_switch_rates.csv` (238 rows)
| column | content |
|---|---|
| `subid` | participant ID |
| `diva_pc1` | PC1 score of the pooled DIVA representations: per-seed ẑ (10 seeds, d_z = 3) standardised per dimension, concatenated to 238 × 30, PCA; sign anchored to r ≥ 0 with the horizon switch rate. Computed in float32; the stored decimal is the exact float32 value (figures cast back to float32) |
| `switch_rate_all` | fraction of consecutive scored choices within a block that differ, pooled over all blocks of all three tasks |
| `switch_rate_horizon` | same, horizon blocks only (sign anchor) |
The switch rates replace the 42 MB choice array the figure code would otherwise need (`analysis.multitask.common.switch_rate`).

## `pc1_scenarios.csv` (5 rows)
PC1 defined identically for both architectures in five cohort × extraction scenarios: `arch` (diva / rnn), `regime` (`has_s1_236`: session-1
participants; `both_175`: returners; RNN `mixed_corr_236`: h̄ over all available data, `s1_extract_236`: session-1 blocks only,
`both_full_175`: returners, both sessions), `n`, `var_ratio` (variance explained by PC1), `r_sw_hor`, `r_sw_all` (r with the horizon / overall switch
rate), `r_WM_composite`, `bf_WM_composite` (r and two-sided JZS BF10 with the WM composite, n = 175 in every scenario).

Note: `pc1_scenarios.csv` holds the original values as parsed by pandas' default CSV parser; a fresh analysis run differs by at most one unit
in the last place in a few entries. `diva_pc1_switch_rates.csv` is reproduced exactly.
