# Multi-task data: d_z ablation (Fig. S9e/f, Fig. S10c)

| file | rows | columns | used by |
|---|---|---|---|
| `wm_readout.csv` | 8 | `dz` (1, 2, 3, 5, 8, 10, 12, 15), `target` (WM_composite), `n` (175), `diva_r2`, `diva_sd`, `diva_bf`, `diva_perm_p`, `rnn_r2`, `rnn_sd`, `rnn_bf`, `rnn_perm_p`: LOO ridge R² of the working-memory composite from DIVA's step-1 embedding (10 seeds' predictions averaged) and from the RNN's session-1 hidden state projected to d_z PCs (15 = all units); s.d. of a training-set bootstrap (B = 500); one-sided Pearson BF10 of predicted vs. observed; permutation p (10,000 permutations) | Fig. S9e, Table S4 S9e, SI text |
| `pc1_correlations.csv` | 10 | `dz` (1, 2, 3, 5, 8), `target` (WM_composite, n = 177; switch_rate, n = 238), `n`, `r` (Pearson r with the cross-seed consensus PC1 of DIVA's embedding), `bf10` (two-sided JZS) | Fig. S9f, Table S4 S9f, SI text |
| `rnn_pc1_reference.csv` | 1 | `n` (236), `r_wm_composite`, `bf10_wm_composite`, `r_switch_rate`: PC1 of the (not retrained) RNN's session-1 hidden state | Fig. S9f horizontal lines, SI text (r = −0.15, BF 0.60) |
| `heldout_nll_dz.csv` | 238 | `subid`, `nll_rnn`, `nll_best_hier`, `nll_diva_dz{k}`, `nll_cprnn_dz{k}` (k = 1, 2, 3, 5, 8): held-out NLL per trial pooled over the three tasks (per-task models, 3 outer folds, 5 seeds per fold, leave-one-fold-out τ* per task and fold) | Fig. S10c, Table S4 S10c, SI text |

Producers: `python analysis/dz_ablation.py multitask_readout --dz k` (k = 1, 2, 3, 5, 8, 10, 12, 15; wm_readout),
`python analysis/dz_ablation.py multitask_pc1` (pc1_correlations, rnn_pc1_reference) and `python analysis/dz_ablation.py nll` (heldout_nll_dz),
from the full-cohort 3-task pools `runs/multitask/t012/full_z{k}/diva` (d_z = 3: `runs/multitask/t012/full_z3/diva`), the RNN session-1
representation of `analysis/multitask/representations.py`, `results/multitask/traits/trait_targets.csv`, and for the likelihoods the padded
per-task d_z pools `runs/multitask/t{t}/heldout_z{k}/diva` (d_z = 3: `runs/multitask/t{t}/heldout_z3/diva`, first 5 seeds) with their tau sweeps
`runs/eval/multitask/t{t}/heldout_z{k}/fold{F}_seed{S}.csv` (`experiments/evaluate.py heldout --taus ... --rnn_run runs/multitask/t{t}/heldout/rnn/...`; horizon
task `--horizon_first_free --horizon_tid_min 0`) and the cognitive fits `runs/multitask/cognitive`. Trait targets use the corrected
questionnaire scoring.
