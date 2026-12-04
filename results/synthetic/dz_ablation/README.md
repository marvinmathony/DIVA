# Simulated data: d_z ablation (Fig. S9a–c, Fig. S10a)

Full-cohort DIVA models of datasets 100–109 retrained with d_z ∈ {1, 2, 3, 5, 8} (other hyper-parameters as published, seeds
200, 300, 400, 500, 600); the RNN is the published canonical pool (not retrained).

| file | rows | columns | used by |
|---|---|---|---|
| `alpha_decoding.csv` | 500 | `dz`, `dataset`, `arch` (diva / rnn), `seed`, `r2` (LOO ridge R² of the learning rate α on the 200 held-out agents; z for DIVA, time-mean hidden state projected to d_z PCs for the RNN), `r_pc1` (Pearson r of α with PC1 of DIVA's latent) | Fig. S9a/b, Table S4 S9a/S9b, SI text |
| `env_decoding.csv` | 150 | `dz`, `dataset`, `seed` (canonical seed of that dataset and d_z), `model` (diva_z / cprnn_h / rnn_h; hidden states PCA-projected to d_z), `accuracy` (5-fold CV accuracy of the environment type on the training agents; chance 1/3) | Fig. S9c, Table S4 S9c, SI text |
| `step1_alpha_r2_training_agents.csv` | 250 | `dz`, `dataset`, `seed`, `r2_z` (LOO R² of α from the step-1 embedding of the 200 training agents) | Table S4 row S9 "not shown", SI text (0.47 vs 0.48) |
| `heldout_nll_dz.csv` | 10 | `dataset`, `nll_rnn`, `nll_best_hier` (best hierarchical cognitive model, full-cohort refit), `nll_true_model` (generative model at the true parameters), `nll_diva_dz{k}`, `nll_cprnn_dz{k}`: NLL summed over 200 trials, mean over the 200 held-out agents (and 5 seeds) | Fig. S10a, Table S4 S10a, SI text |

Per-dataset values in the figure and tables are means over seeds; error bars are s.e.m. over datasets.
Producers: `python analysis/dz_ablation.py synthetic` (alpha_decoding, env_decoding, step1_alpha_r2_training_agents) and
`python analysis/dz_ablation.py nll` (heldout_nll_dz), from the d_z pools `runs/synthetic/dataset{D}/full_z{k}/diva` (seeds 200-600;
the environment read-out uses the pool's lowest-training-loss seed), the canonical RNN pool `runs/synthetic/dataset{D}/full/rnn`, the
untempered evaluations `runs/eval/synthetic/dataset{D}/full_z{k}/seed{S}.csv` (`experiments/evaluate.py heldout` on the 200 test agents, with
`--rnn_run` of the same seed) and the full-cohort cognitive fits `runs/synthetic/cognitive/ds{D}_full.csv`
(`experiments/synthetic/fit_cognitive.py --full`).
