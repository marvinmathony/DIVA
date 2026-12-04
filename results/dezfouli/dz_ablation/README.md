# Dezfouli et al.: held-out likelihood as a function of d_z (Fig. S10b)

## `heldout_nll_dz.csv` (101 rows)

Per-trial held-out NLL per participant (3-fold outer CV). Columns: `subid`, `diag`, `nll_rnn` (unconstrained RNN), `nll_best_hier`
(best hierarchical cognitive model) — both identical to `../heldout_nll/per_participant_nll.csv` — and, for d_z ∈ {1, 2, 3, 5, 8, 10, 12},
`nll_diva_dz{k}` (DIVA at the leave-one-fold-out τ*, mean over 10 seeds per fold) and `nll_cprnn_dz{k}` (z = 0 read-out).

Note: these per-fold DIVA models were trained with padded step-2 batches, not with the padding-skipping step 2 of Fig. 3a. At d_z = 8
they give 0.3385 (BF10 vs. best hier. 9.97, τ* 0.1/0.2/0.2) where Fig. 3a gives 0.335 (BF10 29.0, τ* 0.2/0.2/0.2).
Used by: Fig. S10b, Table S4 rows S10b, SI section "Choice of the latent dimensionality" (predictive performance).
Producer: `python analysis/dz_ablation.py nll` from the padded per-fold pools `runs/dezfouli/heldout_z{k}/diva` and their tau sweeps
`runs/eval/dezfouli/heldout_z{k}/` (`analysis/dezfouli/README.md`), and `../heldout_nll/per_participant_nll.csv`.
