# EM iterations check (Methods: 20 vs 100 iterations change held-out NLL by < 1e-4 nats per trial)

`summary.csv` — 80 rows, all three datasets: `dataset` (`synthetic`, `dezfouli`, `multitask`), `model` (synthetic: `FQ` best, `Q` simplified;
Dezfouli: `qlp` best, `ql` simplified; multi-task: `cog_t{0,1,2}` best and `ill_t{0,1,2}` simplified models of the two-armed (t0), restless (t1)
and horizon (t2) tasks), `iter` (number of EM iterations compared with 20), `n` (held-out participants), `nll20` (mean held-out marginal NLL per
trial after 20 iterations), `delta_mean` / `delta_sd` / `max_abs_delta` (per-participant change of that NLL, iter minus 20), `BF10` (paired JZS
Bayes factor of the change). The Methods claim uses `|delta_mean|` at `iter == 100` (largest 8.2e-5, multi-task horizon task).

Produced by `analysis/synthetic/cognitive.py em_fit` (one job per dataset, model and outer fold; per-fold tables in `runs/em_iterations/`)
and `analysis/synthetic/cognitive.py em_summary`.