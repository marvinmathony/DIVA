# Within-participant split, simulated data (Fig. S1, first panel)

`per_participant_nll.csv` — 1,000 rows (datasets 0, 2, 5, 10, 17 of the earlier cohort × 200 agents): `dataset`, `agent`, `step1_model`
(CPRNN conditioned on the agent's own step-1 embedding), `CPRNN` (same network, z = 0), `RNN` (unconstrained RNN trained on the same split),
`n_trials` (40 held-out trials), `n_seeds` (2). Values are NLL per held-out trial, averaged over seeds; the models were fitted to the first 160
trials of every agent (step 1 only; DIVA λ 0.2, d_z 1, 10 units, 3,000 epochs; RNN 15 units, 3,000 epochs).

Produced by `analysis/within_participant.py` (runs `runs/wps/synth_d{D}/{diva,rnn}/seed_{200,300}`, data `data/processed/wps/synth_d{D}`).