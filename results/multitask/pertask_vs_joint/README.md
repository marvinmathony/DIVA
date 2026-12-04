# Per-task versus joint training (Fig. S2, Table S4 S2, Methods τ statement)

Producer: `analysis/multitask/heldout_nll.py` (see `../heldout_nll/README.md`).

## `per_participant_nll_pertask_untempered.csv` (238 rows)
Same layout and model names as `../heldout_nll/per_participant_nll_pertask.csv`, with DIVA evaluated untempered (τ = 1). This is the per-task
arm of Fig. S2 (the caption says "evaluation as in the main text"; the main text uses the tempered table — both give DIVA 0.548).

## `per_participant_nll_joint.csv` (238 rows)
`subid, nll_diva, nll_cprnn, nll_rnn, nll_best_hier, nll_best_cp, nll_simplified_hier, nll_simplified_cp`: one model trained jointly on all three
tasks (uniform block weighting; `experiments/multitask/README.md` §3, 15 seeds × 3 folds; evaluation `runs/eval/multitask/t012/heldout/`, untempered), on the same
held-out trials (all two-armed and restless trials, horizon first free choice), mean NLL per trial over seeds. The cognitive columns are the
per-task fits pooled over tasks (Σ total NLL / Σ scored trials); only the three network columns enter Fig. S2.

Note: shipped values = original outputs as parsed by pandas' default CSV parser; a fresh analysis run differs by at most a few units in the
last place in some entries.
