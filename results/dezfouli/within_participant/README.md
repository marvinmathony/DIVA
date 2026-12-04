# Within-participant splits, Dezfouli et al. data (Fig. S1, panels 2–3; SI Section 1 in-context checks)

Models: step 1 of DIVA (d_z = 3, 10 units, λ 0.2, 3,000 epochs; the second step is not run) and the unconstrained RNN (15 units, 3,000 epochs),
three seeds (200, 300, 400), fitted to the training part of every participant's trials. Values are NLL per held-out trial, averaged over seeds.
Columns: `subid` (participant 0–100), `step1_model` (CPRNN conditioned on the participant's own step-1 embedding), `CPRNN` (z = 0), `RNN`.

| file | rows | split | paper |
|---|---|---|---|
| `last20_per_participant_nll.csv` | 101 | last 20 % of each of the 12 blocks held out (+ `n_trials`, `n_seeds`) | Fig. S1 panel 2, S4-002, S4-007 |
| `heldout_blocks_per_participant_nll.csv` | 101 | 2 of 12 blocks held out (+ `n_trials`, `n_seeds`) | Fig. S1 panel 3, S4-003, S4-006 |
| `heldout_blocks_by_position.csv` | 303 | same split, trials grouped by position inside the held-out block (`position` ∈ {1–10, 11–50, >50}); `n_trials` = trials of the participant at that position (0: participant has none), `gap_rnn_minus_step1` = RNN − step1_model | SI in-context check, S4-012..015 |

The SI means for the in-context check ("0.424 vs 0.381", "0.306 vs 0.306", "0.274 vs 0.278") are per-participant means over participants with
trials at that position; the original summary (`dezfouli_context_check.md`) reported trial-pooled means instead (0.4232/0.3810, …).

Produced by `analysis/within_participant.py` (runs `runs/wps/{dezfouli,dezfouli_block}/{diva,rnn}/seed_{200,300,400}`, data
`data/processed/wps/{dezfouli,dezfouli_block}`). `heldout_blocks_by_position.csv` was written on the login-node CPU type; on other CPUs the
float32 forward passes differ by up to 1e-7.