# Posterior tempering sweep (Methods: τ = 1 in 23 of 30 folds)

`tau_sweep_nll.csv` — 630 rows: `dataset`, `fold`, `seed` (200, 300, 400), `tau` ∈ {0, 0.1, 0.2, 0.35, 0.5, 0.7, 1}, `n_agents` (held-out agents
of the fold), `nll` (mean held-out NLL per trial of DIVA with the posterior s.d. scaled by τ; τ = 0 is the posterior-mean plug-in, causal
marginal estimator with 200 samples otherwise).

τ is chosen per outer fold as the value minimising the agent-weighted held-out NLL of the other two folds (three seeds); `tables/stats/fig2.py`
reproduces `lofo_tau_star.csv` of the original analysis exactly (τ = 1 in 23 folds, 0.7 in 7; largest change 0.00066 nats per trial).

Produced by `analysis/synthetic/tempering.py` from `runs/eval/synthetic/dataset{D}/heldout_tau/fold{F}_seed{S}.csv`
(`experiments/evaluate.py heldout --taus 0,0.1,0.2,0.35,0.5,0.7,1`, per-fold DIVA runs, seeds 200, 300, 400). Quirk of the published sweep:
for datasets 100 and 106 it ran without tau = 1, and those rows are the published untempered evaluation of the same seeds; a rerun of
the command above evaluates tau = 1 itself (Monte-Carlo noise of the 200 posterior draws).