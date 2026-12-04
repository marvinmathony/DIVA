# Generative cross-task transfer (Fig. 4f, Table S3 4f)

Producer: `analysis/multitask/generative.py` with the two-task full-cohort DIVA (`runs/multitask/s2/full_z3/diva`, seed 401 = lowest inner-CV
validation loss of 15 seeds; shipped as `models/multitask/diva_two_task`) and the raw task files.

## `regret_per_participant.csv` (238 rows)
| column | content |
|---|---|
| `subid` | participant ID |
| `regret_2armed_observed` | participant's mean regret in the session-1 two-armed bandit, mean over trials of max(reward1, reward2) − reward (NaN for the 2 participants without session 1) |
| `regret_2armed_diva` | DIVA's expected two-armed-bandit regret conditioned on the participant's step-1 embedding ẑ, averaged over 100 roll-outs with schedules drawn from the task's design distribution (`diva.simulate.two_armed`) and choice noise re-drawn |
| `regret_horizon` | participant's mean regret on the first free choice of horizon games, sessions 1 and 2, both horizon conditions (target) |
| `regret_horizon_short`, `regret_horizon_long` | same, short (1 free choice) and long (6 free choices) games only |
The horizon regrets are float32 (stored as their exact decimal). The published roll-outs ran on an NVIDIA V100 and are reproduced exactly
there; torch's multinomial sampling depends on the device (H100: differences up to 0.007; CPU: a different Monte-Carlo draw of
`regret_2armed_diva`, r = 0.99 with the published values). The bootstraps
(B = 2,000) are recomputed by `figures/fig4.py` and `tables/stats/fig4.py`.
