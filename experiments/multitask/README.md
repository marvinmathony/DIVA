# Multi-task data (Witte, Thalmann & Schulz): model training and held-out evaluation (Fig. 4, S1-S3, S6-S10)

`D=data/processed/multitask` (arrays from `experiments/multitask/prepare_data.py`: `sub_<sub>/fold{F}` with zero-row block padding,
`sub_{t0,t2,t012}_fixpad/fold{F}` with -100 padding, `sub_<sub>_full` = all 238 participants as training and test set (`sub_t012_full_fixpad`
with -100 padding), `s2_full` = 2-armed + restless blocks of both sessions, `wps/t{k}` = within-participant splits), `R=runs` (pool layout:
`experiments/README.md`), `H=experiments/multitask/hyperparameters`. Data subsets (`<sub>`): t0 = 2-armed bandit, t1 = restless bandit,
t2 = horizon task, and their unions t01, t02, t12, t012. Every run uses `--dgp multitask` (task ids from `task_ids_per_block.npy`, a learned task
embedding of size 4 appended to the CPRNN / RNN input; `thalmann` is accepted as the original code name). Seeds: `FINAL_SEEDS[:15]` (per-task
and joint held-out models), `FINAL_SEEDS[:10]` (full-cohort models), `FINAL_SEEDS[:5]` (d_z ablation of the held-out models).
DIVA flags shared by every multi-task run, abbreviated `$MT`: `--dgp multitask --latent True --task_emb_dim 4 --same_enc_dec False --continuous_encoder True`;
RNN: `$MTR` = `--dgp multitask --latent False --epochs 3000 --task_emb_dim 4`.

## Frozen artifacts (`hyperparameters/`)
| file | content |
|---|---|
| `per_task/t{k}/{diva,rnn}/fold{F}.json` | per-fold winners of the pooled random search on `sub_t{k}` (16 of 72 d_z = 3 grid points, cv_val_loss) |
| `joint/diva/fold{F}.json`, `joint/rnn/fold{F}.json` | joint 3-task arm (Fig. S2): cv_val_loss pick over the `sub_t012` search; RNN H 15 |
| `canonical/per_fold_s1_two_task/{diva,rnn}/fold{F}.json` | per-fold winners of the session-1, 2-task Optuna search (16 trials, d_z 3, task0_zero weighting) |
| `canonical/{diva,rnn}_spec.json` | full-cohort HPs = per-key mode of those winners (lmbd 0.2, H 10, 3000/1000 epochs, d_z 3; RNN H 15) |
| `tau_star.csv` | per-task leave-one-fold-out tau* of the Fig. 4a DIVA (t0, t2 recomputed from the pack_padding tau sweep; t1 hard-coded in the original builder) |

Note: the full-cohort models use HPs selected by the 2-task, session-1 search (different data configuration and block weighting).

## 1. Pooled hyper-parameter search per task (frozen)
```
python experiments/select_hp.py pooled --arch diva --data_root $D/sub_t$k --runs_root $R/search/multitask/t$k/diva --out_dir $H/per_task/t$k/diva --block_weight_mode uniform --z 3
python experiments/select_hp.py pooled --arch rnn  --data_root $D/sub_t$k --runs_root $R/search/multitask/t$k/rnn  --out_dir $H/per_task/t$k/rnn  --block_weight_mode uniform --z 3
```
(16 HP sets per fold drawn with `random.Random(1000 + fold)`, deterministic; the published runs predate the 2026-09-05 inner-CV factory fix, so
retraining them gives different scores. The joint arm: the same on `$D/sub_t012`.)

## 2. Per-task held-out models (Fig. 4a, S2 per-task arm): 15 seeds x 3 folds x tasks k = 0, 1, 2
DIVA on the zero-row-padded data (`$R/multitask/t$k/heldout_z3/diva`; published for t1, step-1 source for t0 / t2) and the RNN (`$R/multitask/t$k/heldout/rnn`):
```
python experiments/train.py --seed S --data_dir $D/sub_t$k/fold$F --run_dir $R/multitask/t$k/heldout_z3/diva/fold$F/seed_$S $MT --block_weight_mode uniform \
    --hp_json $H/per_task/t$k/diva/fold$F.json
python experiments/train.py --seed S --data_dir $D/sub_t$k/fold$F --run_dir $R/multitask/t$k/heldout/rnn/fold$F/seed_$S $MTR --block_weight_mode uniform \
    --hp_json $H/per_task/t$k/rnn/fold$F.json
```
Published DIVA for t0 and t2 = pack_padding step 2 on the identical step 1 (`$R/multitask/t$k/heldout_z3_packed/diva`):
```
python experiments/train.py --seed S --data_dir $D/sub_t${k}_fixpad/fold$F --run_dir $R/multitask/t$k/heldout_z3_packed/diva/fold$F/seed_$S $MT \
    --block_weight_mode uniform --hp_json $H/per_task/t$k/diva/fold$F.json --pack_padding True --step1_from $R/multitask/t$k/heldout_z3/diva/fold$F/seed_$S
```
Evaluation (tau sweep, N = 200, every pass seeded 0; horizon task: first free choice of every game only) -> `$R/eval/multitask/t$k/heldout/`:
```
python experiments/evaluate.py heldout --diva_run $R/multitask/t0/heldout_z3_packed/diva/fold$F/seed_$S --rnn_run $R/multitask/t0/heldout/rnn/fold$F/seed_$S \
    --data_dir $D/sub_t0_fixpad/fold$F --fold F --seed S --taus 0,0.1,0.2,0.35,0.5,0.7,1 --out $R/eval/multitask/t0/heldout/fold${F}_seed$S.csv
python experiments/evaluate.py heldout --diva_run $R/multitask/t1/heldout_z3/diva/fold$F/seed_$S --rnn_run $R/multitask/t1/heldout/rnn/fold$F/seed_$S \
    --data_dir $D/sub_t1/fold$F --fold F --seed S --taus 0,0.1,0.2,0.35,0.5,0.7,1 --out $R/eval/multitask/t1/heldout/fold${F}_seed$S.csv
python experiments/evaluate.py heldout --diva_run $R/multitask/t2/heldout_z3_packed/diva/fold$F/seed_$S --rnn_run $R/multitask/t2/heldout/rnn/fold$F/seed_$S \
    --data_dir $D/sub_t2_fixpad/fold$F --fold F --seed S --taus 0,0.1,0.2,0.35,0.5,0.7,1 --horizon_first_free --horizon_tid_min 0 \
    --out $R/eval/multitask/t2/heldout/fold${F}_seed$S.csv
```
tau* per (task, fold) = `diva.evaluate.lofo_tau(rows, ["task"])` (frozen: `tau_star.csv`; the published t1 values came from seeds 200/300/400 only).
Cognitive models: `python experiments/multitask/fit_cognitive.py --fold F` -> `$R/multitask/cognitive/fold{F}/`.

## 3. d_z ablation of the held-out comparison (Fig. S10c): `$R/multitask/t$k/heldout_z$d/diva`, d in {1, 2, 5, 8}, `FINAL_SEEDS[:5]`
The padded DIVA command of §2 with `--z d` (d = 3: the first 5 seeds of `heldout_z3`), evaluated on the padded data (d in {1, 2, 3, 5, 8}; t2 with
`--horizon_first_free --horizon_tid_min 0`):
```
python experiments/train.py --seed S --data_dir $D/sub_t$k/fold$F --run_dir $R/multitask/t$k/heldout_z$d/diva/fold$F/seed_$S $MT --block_weight_mode uniform \
    --hp_json $H/per_task/t$k/diva/fold$F.json --z d
python experiments/evaluate.py heldout --diva_run $R/multitask/t$k/heldout_z$d/diva/fold$F/seed_$S --rnn_run $R/multitask/t$k/heldout/rnn/fold$F/seed_$S \
    --data_dir $D/sub_t$k/fold$F --fold F --seed S --taus 0,0.1,0.2,0.35,0.5,0.7,1 --out $R/eval/multitask/t$k/heldout_z$d/fold${F}_seed$S.csv
```

## 4. Joint 3-task held-out models (Fig. S2): 15 seeds x 3 folds
```
python experiments/train.py --seed S --data_dir $D/sub_t012/fold$F --run_dir $R/multitask/t012/heldout_z3/diva/fold$F/seed_$S $MT --block_weight_mode uniform \
    --hp_json $H/joint/diva/fold$F.json
python experiments/train.py --seed S --data_dir $D/sub_t012_fixpad/fold$F --run_dir $R/multitask/t012/heldout_z3_packed/diva/fold$F/seed_$S $MT \
    --block_weight_mode uniform --hp_json $H/joint/diva/fold$F.json --pack_padding True --step1_from $R/multitask/t012/heldout_z3/diva/fold$F/seed_$S
python experiments/train.py --seed S --data_dir $D/sub_t012/fold$F --run_dir $R/multitask/t012/heldout/rnn/fold$F/seed_$S $MTR --block_weight_mode uniform \
    --hp_json $H/joint/rnn/fold$F.json
python experiments/evaluate.py heldout --diva_run $R/multitask/t012/heldout_z3_packed/diva/fold$F/seed_$S --rnn_run $R/multitask/t012/heldout/rnn/fold$F/seed_$S \
    --data_dir $D/sub_t012_fixpad/fold$F --fold F --seed S --horizon_first_free --horizon_tid_min 2 --out $R/eval/multitask/t012/heldout/fold${F}_seed$S.csv
```
(untempered).

## 5. Full-cohort models (Fig. 4b-f, S3d, S6-S9): 238 participants, `FINAL_SEEDS[:10]`
3-task models (`$R/multitask/t012/full_z3/diva`, `$R/multitask/t012/full/rnn`):
```
python experiments/train.py --seed S --data_dir $D/sub_t012_full --run_dir $R/multitask/t012/full_z3/diva/seed_$S $MT --block_weight_mode uniform \
    --hp_json $H/canonical/diva_spec.json
python experiments/train.py --seed S --data_dir $D/sub_t012_full --run_dir $R/multitask/t012/full/rnn/seed_$S $MTR --block_weight_mode uniform \
    --hp_json $H/canonical/rnn_spec.json
```
Downstream analyses use the step-1 embeddings (`step1_z_lookup.npy`) and RNN hidden states only. The published step 2 of these runs was trained
before the 2026-09-05 inner-CV factory fix (per-block encoder, non-resetting CPRNN, although config.json records the continuous encoder); this code
trains the continuous encoder.
- **Data scaling (Fig. 4e, S8)**: the same two commands with `--data_dir $D/sub_${SUB}_full` and `--run_dir $R/multitask/$SUB/{full_z3/diva,full/rnn}/seed_$S`,
  SUB in t0, t1, t2, t01, t02, t12 (t012 = the 3-task pool above).
- **2-task model (Fig. 4f; seed 401 = lowest cv_val_loss)**, 15 seeds, default block weighting (the 2-armed task weighted 0, as published):
  `python experiments/train.py --seed S --data_dir $D/s2_full --run_dir $R/multitask/s2/full_z3/diva/seed_$S $MT --hp_json $H/canonical/diva_spec.json`
  (the original also trained an RNN pool here, `$MTR --hidden 15 --z 3`, which no figure uses).
- **d_z pools (S9e/f)**: the 3-task DIVA command with `--z d` and `--run_dir $R/multitask/t012/full_z$d/diva/seed_$S`, d in {1, 2, 5, 8, 10, 12, 15}.
- **Step-2 posteriors (S3d)**: a post-fix retrain of the 3-task DIVA (`--run_dir $R/multitask/t012/full_z3_fix/diva/seed_$S`, same command), then its
  pack_padding step 2: `... --data_dir $D/sub_t012_full_fixpad --run_dir $R/multitask/t012/full_z3_packed/diva/seed_$S --pack_padding True
  --step1_from $R/multitask/t012/full_z3_fix/diva/seed_$S`.

## 6. Within-participant-split step-1 arm (Fig. S1): `$R/wps/t$k/{diva,rnn}/seed_$S`, t0, t1, t2, seeds 200, 300, 400, no inner CV
```
python experiments/train.py --seed S --data_dir $D/wps/t$k --run_dir $R/wps/t$k/diva/seed_$S --no_inner_cv True $MT --block_weight_mode uniform \
    --lmbd 0.2 --z 3 --epochs 100 --step1_epochs 3000 --hidden 10
python experiments/train.py --seed S --data_dir $D/wps/t$k --run_dir $R/wps/t$k/rnn/seed_$S --no_inner_cv True $MTR --block_weight_mode uniform --hidden 15 --z 1
```
