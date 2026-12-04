# Dezfouli et al.: held-out likelihoods (Fig. 3a)

Per-trial negative log-likelihood (NLL) of the choices of held-out participants in the 3-fold outer cross-validation
(34/34/33 test participants per fold; every participant is held out exactly once). One row per participant, `subid` = 0..100
(ascending participant code of the public release), `diag` = Healthy / Depression / Bipolar.

## `per_participant_nll.csv` (101 rows) — Fig. 3a, Table S3 rows 3a, Results numbers (RNN 0.295 ± 0.016, simplified hier. 0.691 ± 0.001)

| column | model |
|---|---|
| `nll_diva` | DIVA, d_z = 8, step 2 trained with padding skipped (pack_padding), causal posterior-weighted marginal (N = 200 samples) at the leave-one-fold-out temperature τ* (0.2 in every fold); mean over 10 seeds per fold |
| `nll_cprnn` | CPRNN = the same models' decoder read out with z = 0 (seed mean) |
| `nll_rnn` | unconstrained RNN (H = 15), 30 seeds per fold, seed mean |
| `nll_best_hier`, `nll_best_cp` | best available cognitive model (Q-learning with perseveration), hierarchical (EM) and common-process fit |
| `nll_simplified_hier`, `nll_simplified_cp` | simplified cognitive model (no perseveration), hierarchical and common-process fit |

Producer: `python analysis/dezfouli/heldout_nll.py` from the per-fold pools `runs/dezfouli/heldout_z8_packed/diva` (DIVA, tau sweeps
`runs/eval/dezfouli/heldout/`) and `runs/dezfouli/heldout/rnn` (RNN), and `runs/dezfouli/cognitive` (`experiments/dezfouli/fit_cognitive.py`);
see `analysis/dezfouli/README.md`.

## `diva_tau_sweep.csv` (101 × 7 rows) — Methods "τ = 0.2 in all three folds"

Seed-averaged held-out NLL of the same DIVA models for every posterior temperature τ ∈ {0, 0.1, 0.2, 0.35, 0.5, 0.7, 1}.
Columns: `subid`, `fold` (outer fold in which the participant is held out), `tau`, `nll_diva` (mean over `n_seeds` = 10 seeds),
`nll_cprnn` (z = 0 read-out; independent of τ), `n_seeds`. τ* of fold f is the τ minimising the mean NLL of the other two folds
(`tables/stats/fig3.py: lofo_tau`); `nll_diva` of `per_participant_nll.csv` equals this table at τ*.
Producer: the same script, from the evaluations `runs/eval/dezfouli/heldout/fold{F}_seed{S}.csv` (`experiments/evaluate.py heldout --taus ...`,
3 folds × 10 seeds), averaged over seeds per (participant, fold, τ).
