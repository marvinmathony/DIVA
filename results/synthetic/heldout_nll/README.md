# Held-out negative log-likelihood (Fig. 2a)

`per_agent_nll.csv` — 2,000 rows, one per held-out agent (10 datasets × 200 agents; every agent is tested once, in its outer fold).

| column | content |
|---|---|
| `dataset`, `fold` | simulated dataset (100–109) and outer fold (0–2) in which the agent is held out |
| `agent` | agent index 0–199 (row of the dataset's `true_parameter_values.csv`) |
| `alpha` | true learning rate |
| `simplified_CP`, `simplified_hier` | Q-learning (no forgetting), common-process fit / hierarchical fit (EM, 20 iterations, α and β per agent), held-out marginal likelihood with 500 prior samples |
| `best_CP`, `best_hier` | forgetful Q-learning (the generative model), same two fits |
| `true_model` | forgetful Q-learning under the agent's true parameters (lower bound) |
| `CPRNN` | DIVA's CPRNN with z = 0, mean over the 30 seeds of the fold |
| `DIVA` | DIVA (causal posterior sampling, S = 200, untempered), mean over the 30 seeds |
| `RNN` | unconstrained RNN, mean over the 30 seeds |

All values are NLL summed over the 200 trials (DIVA and RNN: per-trial NLL × 200). Fig. 2a and the Table S3 rows 2a average agents within a
dataset and test across the ten datasets.

Produced by `analysis/synthetic/heldout_nll.py` from the per-fold evaluations (`runs/eval/synthetic/dataset{D}/heldout/fold{F}/{diva,rnn}`, written by
`experiments/evaluate.py synthetic_fold`), the per-fold DIVA runs (their CPRNN is scored there with z = 0 in one pass over the sequence, seeds
averaged in order of decreasing step-1 specificity, as the original) and the cognitive fits (`experiments/synthetic/fit_cognitive.py`).
The published CPRNN column was computed in float32 on a GPU; a CPU run reproduces it to 7.5e-6 (summed NLL).