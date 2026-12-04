# Working-memory read-out by number of training tasks (Fig. 4e, S8, SI task-scaling paragraph)

Producer: `analysis/multitask/datascaling.py` (read-out and bootstrap in `analysis/multitask/common.py`) on the representations of the seven
data-scaling pools (`runs/multitask/<sub>/{full_z3/diva,full/rnn}` for t0, t1, t2, t01, t02, t12 and the 3-task pool `runs/multitask/t012` for t012;
10 seeds each; `analysis/multitask/representations.py`).

`wm_readout_session1_extraction.csv` (Fig. 4e) and `wm_readout_both_sessions.csv` (Fig. S8), 14 rows each:
`arch` (diva / rnn), `subset` (training-task constellation: t0 two-armed, t1 restless, t2 horizon, t01, t02, t12, t012), `ntasks`, `n` (175),
`canonical_r2` (seed-averaged LOO R² of the WM composite), `boot_sd` (SD of its B = 500 training-set bootstrap). The RNN hidden state is averaged
over session-1 blocks (Fig. 4e) or over all available data, i.e. both sessions for these returners (Fig. S8); the DIVA rows are identical. The
t012 row of Fig. 4e differs from Fig. 4b in the 6th decimal because the published session-1 caches of the data-scaling pools were computed by an
earlier version of the extraction (float32 differences ≤ 5e-7; historical note).

Note: shipped values = original outputs as parsed by pandas' default CSV parser.
