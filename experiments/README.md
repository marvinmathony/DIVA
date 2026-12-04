# Model training and evaluation: run layout

`experiments/train.py` trains one model (one seed) into `--run_dir`; `experiments/evaluate.py` writes held-out evaluations; `experiments/select_hp.py`
reproduces the hyper-parameter selection (published results frozen in `experiments/<dataset>/hyperparameters/`). The exact command sequence of
every pool is in `experiments/{synthetic,dezfouli,multitask}/README.md` (section numbers below). Data: `experiments/<dataset>/prepare_data.py`.

All outputs live under `runs/` (`diva.paths.RUNS`, override with `$DIVA_RUNS`; not shipped), with one naming scheme:

    runs/<dataset>[/<subset>]/<pool>/<arch>/[fold{F}/]seed_{S}          <arch> = diva | rnn
    runs/eval/<dataset>[/<subset>]/<name>/...

- `<subset>`: synthetic `dataset{ID}`; multi-task data subset `t0` (2-armed), `t1` (restless), `t2` (horizon), unions `t01 t02 t12 t012`, and `s2`
  (2-armed + restless, both sessions); Dezfouli has none.
- `<pool>`: `heldout` (one model per outer fold, trained on its training participants) or `full` (full cohort); DIVA pools add `_z{d_z}`, and
  `_packed` when step 2 was retrained with `--pack_padding True` on the identical step 1 (`--step1_from`); `n100` = 100-agent subsample;
  `_fix` = post-fix step-1 retrain (multi-task S3d).
- `runs/eval/.../heldout` = the published held-out evaluation of a subset, `heldout_z{k}` = its d_z ablation, `heldout_tau` = temperature sweep.

## Model pools
| run dir (`runs/...`) | what | commands | paper | read by |
|---|---|---|---|---|
| `synthetic/dataset{ID}/heldout_z1/diva/fold{F}/seed_S` | per-fold DIVA, 30 seeds, ID 100-109 and the original cohort 0-17 | synthetic §2 | Fig. 2a/b, S3a | `evaluate.py synthetic_fold`; `analysis/synthetic/heldout_nll.py` (CPRNN), `analysis/amortisation.py synthetic_training` |
| `synthetic/dataset{ID}/heldout/rnn/fold{F}/seed_S` | per-fold RNN, 30 seeds | synthetic §2 | Fig. 2a/b, S3a | `evaluate.py synthetic_fold` |
| `synthetic/dataset{ID}/full_z1/diva/seed_S` | canonical full-cohort DIVA (legacy trainers), 30 seeds | synthetic §3 | Fig. 2c-e, S3b, S9a-c, S10a | `models/synthetic` (picked seed) -> `analysis/synthetic/{canonical,environment_decoding,generative}.py`; `analysis/dz_ablation.py`, `analysis/amortisation.py synthetic_pools` |
| `synthetic/dataset{ID}/full/rnn/seed_S` | canonical full-cohort RNN, 30 seeds | synthetic §3 | Fig. 2d, S9, S10a | `models/synthetic`; `analysis/dz_ablation.py` |
| `synthetic/dataset{ID}/full_z{k}/diva/seed_S` | d_z ablation, k = 2, 3, 5, 8, 10 seeds | synthetic §4 | S3b, S9a-c, S10a | `analysis/dz_ablation.py`, `analysis/amortisation.py synthetic_pools` |
| `synthetic/dataset{ID}/n100_z{k}/diva/seed_S` | 100-agent subsample, k = 1, 3, seeds 200-600 | synthetic §5 | S3c | `analysis/amortisation.py synthetic_pools` |
| `wps/synth_d{ID}/{diva,rnn}/seed_S` | within-participant split, ID 0, 2, 5, 10, 17 | synthetic §6 | S1 | `analysis/within_participant.py` |
| `dezfouli/heldout_z8/diva/fold{F}/seed_S` | per-fold DIVA, padded step 2 (step-1 source of the packed pool), 10 seeds | dezfouli §2 | S10b | via `eval/dezfouli/heldout_z8` |
| `dezfouli/heldout_z8_packed/diva/fold{F}/seed_S` | per-fold DIVA, pack_padding step 2 (fold 2 + step 2.5), 10 seeds | dezfouli §2 | Fig. 3a | via `eval/dezfouli/heldout` |
| `dezfouli/heldout/rnn/fold{F}/seed_S` | per-fold RNN, 30 seeds | dezfouli §2 | Fig. 3a | `analysis/dezfouli/heldout_nll.py` |
| `dezfouli/heldout_z{k}/diva/fold{F}/seed_S` | d_z ablation, padded step 2, k = 1, 2, 3, 5, 10, 12, 10 seeds | dezfouli §5 | S10b | via `eval/dezfouli/heldout_z{k}` |
| `dezfouli/full_z8/diva/seed_S` | canonical full-cohort DIVA (per-block encoder), 100 seeds (seed 412 canonical) | dezfouli §3 | Fig. 3b/c, S3d, S4 | `analysis/dezfouli/{diagnosis_readout,generative,latents}.py`, `analysis/amortisation.py human`; `models/dezfouli` |
| `dezfouli/full_z{k}/diva/seed_S` | d_z ablation, k = 1, 2, 3, 5, 10, 12, 100 seeds | dezfouli §3 | S9d | `analysis/dezfouli/diagnosis_readout.py` |
| `dezfouli/full_z8_packed/diva/seed_S` | pack_padding step 2 on the canonical step 1, 30 seeds | dezfouli §4 | S3d | `analysis/amortisation.py human` |
| `dezfouli/full/rnn/seed_S` | full-cohort RNN, 100 seeds | dezfouli §3 | Fig. 3b, S3d, S9d | `analysis/dezfouli/diagnosis_readout.py`, `analysis/amortisation.py human` |
| `wps/dezfouli{,_block}/{diva,rnn}/seed_S` | within-participant splits (trials / blocks) | dezfouli §6 | S1 | `analysis/within_participant.py` |
| `multitask/t{k}/heldout_z3/diva/fold{F}/seed_S` | per-task DIVA, padded data, 15 seeds (t1: published; t0, t2: step-1 source) | multitask §2 | Fig. 4a (t1), S2, S10c | via `eval/multitask/t{k}/heldout`, `.../heldout_z3` |
| `multitask/t{k}/heldout_z3_packed/diva/fold{F}/seed_S` | per-task DIVA, pack_padding step 2, k = 0, 2 | multitask §2 | Fig. 4a, S2 | via `eval/multitask/t{k}/heldout` |
| `multitask/t{k}/heldout/rnn/fold{F}/seed_S` | per-task RNN, 15 seeds | multitask §2 | Fig. 4a, S2, S10c | via the evaluations |
| `multitask/t{k}/heldout_z{d}/diva/fold{F}/seed_S` | d_z ablation, d = 1, 2, 5, 8, 5 seeds | multitask §3 | S10c | via `eval/multitask/t{k}/heldout_z{d}` |
| `multitask/t012/heldout_z3{,_packed}/diva`, `multitask/t012/heldout/rnn` | joint 3-task held-out models, 15 seeds | multitask §4 | S2 | via `eval/multitask/t012/heldout` |
| `multitask/t012/full_z3/diva/seed_S`, `multitask/t012/full/rnn/seed_S` | full-cohort 3-task models, 10 seeds | multitask §5 | Fig. 4b-e, S6-S9 | `analysis/multitask/representations.py` (-> trait_readout, pc1_axis, coverage, datascaling), `analysis/dz_ablation.py`, `analysis/amortisation.py human` (RNN); `models/multitask` |
| `multitask/{t0,t1,t2,t01,t02,t12}/{full_z3/diva,full/rnn}/seed_S` | data-scaling constellations, 10 seeds | multitask §5 | Fig. 4e, S8 | `analysis/multitask/representations.py` -> `datascaling.py` |
| `multitask/s2/full_z3/diva/seed_S` | 2-task (2-armed + restless) full-cohort DIVA, 15 seeds (seed 401) | multitask §5 | Fig. 4f | `analysis/multitask/generative.py`; `models/multitask` |
| `multitask/t012/full_z{d}/diva/seed_S` | d_z ablation, d = 1, 2, 5, 8, 10, 12, 15 | multitask §5 | S9e/f | `analysis/dz_ablation.py` |
| `multitask/t012/full_z3_fix/diva`, `multitask/t012/full_z3_packed/diva` | post-fix step-1 retrain and its pack_padding step 2 | multitask §5 | S3d | `analysis/amortisation.py human` |
| `wps/t{k}/{diva,rnn}/seed_S` | within-participant splits | multitask §6 | S1 | `analysis/within_participant.py` |

## Evaluation outputs
| dir (`runs/eval/...`) | written by | read by |
|---|---|---|
| `synthetic/dataset{ID}/heldout/fold{F}/{diva,rnn}/seed_S/` (NLL CSVs, latent tensors) | `evaluate.py synthetic_fold` (synthetic §2) | `analysis/synthetic/{heldout_nll,alpha_decoding}.py`, `analysis/amortisation.py synthetic_training` |
| `synthetic/dataset{ID}/heldout_tau/fold{F}_seed{S}.csv` | `evaluate.py heldout --taus` (synthetic §2) | `analysis/synthetic/tempering.py` |
| `synthetic/dataset{ID}/full_z{k}/seed{S}.csv` | `evaluate.py heldout` (synthetic §4) | `analysis/dz_ablation.py nll` |
| `dezfouli/heldout/fold{F}_seed{S}.csv` | `evaluate.py heldout --taus` (dezfouli §2) | `analysis/dezfouli/heldout_nll.py` |
| `dezfouli/heldout_z{k}/fold{F}_seed{S}.csv` (k = 1, 2, 3, 5, 8, 10, 12) | `evaluate.py heldout --taus` (dezfouli §5) | `analysis/dz_ablation.py nll` |
| `multitask/t{k}/heldout/fold{F}_seed{S}.csv` | `evaluate.py heldout --taus` (multitask §2) | `analysis/multitask/heldout_nll.py` |
| `multitask/t{k}/heldout_z{d}/fold{F}_seed{S}.csv` (d = 1, 2, 3, 5, 8) | `evaluate.py heldout --taus` (multitask §3) | `analysis/dz_ablation.py nll` |
| `multitask/t012/heldout/fold{F}_seed{S}.csv` | `evaluate.py heldout` (multitask §4) | `analysis/multitask/heldout_nll.py` |

## Other contents of `runs/`
`{synthetic,dezfouli,multitask}/cognitive/` (cognitive-model fits, `experiments/<dataset>/fit_cognitive.py`); `search/` (hyper-parameter searches,
`select_hp.py`); intermediate files of the analysis scripts: `multitask/representations/`, `multitask/dz_wm_readout_parts/`,
`dezfouli/diagnosis_readout_parts/`, `within_participant/`, `em_iterations/`.
