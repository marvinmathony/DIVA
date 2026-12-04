# Within-participant splits, multi-task data (Fig. S1, panel 4; SI Section 1)

Models: step 1 of DIVA (d_z = 3) and the unconstrained RNN (15 units), one fit per task, three seeds (200, 300, 400). Held out: the last 40
trials of each restless-bandit session, 6 of 30 two-armed blocks and 16 of 80 horizon games (doubled for participants with two sessions).
Values are NLL per held-out trial averaged over seeds; columns `step1_model`, `CPRNN` (z = 0), `RNN`; `subid` = participant id.

| file | rows | content | paper |
|---|---|---|---|
| `per_participant_nll.csv` | 238 | three tasks combined per participant, weighted by held-out trials (`n_trials`) | Fig. S1 panel 4, S4-004, S4-008 |
| `per_task_per_participant_nll.csv` | 714 | `task` ∈ {two_armed, restless, horizon} (horizon: all free choices), + `n_trials`, `n_seeds` | S4-009..011 |
| `horizon_by_position.csv` | 952 | horizon split by free-choice `position`: `first`, `first_h6` (first free choice of six-choice games), `later` (free choices 2–6), `all`; `n_trials` per participant | S4-016, S4-017 |
| `horizon_first_free_choice_per_participant_nll.csv` | 238 | combined panel with the horizon task scored on the first free choice only (main-text convention) | S4-018 |

Produced by `analysis/within_participant.py` (runs `runs/wps/t{0,1,2}/{diva,rnn}/seed_{200,300,400}`, data `data/processed/multitask/wps/t{k}`;
per-seed tables `runs/within_participant/t{k}_seed{S}.csv`, from which the per-task table is aggregated). Task codes: t0 two-armed, t1
restless, t2 horizon. `horizon_by_position.csv` and the first-free-choice table were written on the login-node CPU type; on other CPUs the
float32 forward passes differ by up to 3e-7.