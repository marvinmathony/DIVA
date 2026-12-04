# Dezfouli et al. bandit data: model training and held-out evaluation (Fig. 3, S1, S3, S4, S9, S10)

`D=data/processed` (arrays from `experiments/dezfouli/prepare_data.py`: `dezfouli/fold{F}` = outer folds, `dezfouli_all101_fix` = all 101
participants as training and test set, `wps/dezfouli{,_block}` = within-participant splits), `R=runs` (pool layout: `experiments/README.md`),
`H=experiments/dezfouli/hyperparameters`, seeds `FINAL_SEEDS` (`diva/selection/config.py`).

## Frozen artifacts (`hyperparameters/`)
| file | content |
|---|---|
| `per_fold/diva/fold{F}.json` | per-fold DIVA winner, Optuna with d_z anchored at **3** (80 trials per fold; the d_z = 8 models of the paper reuse these with d_z replaced) |
| `per_fold/rnn/fold{F}.json` | per-fold RNN winner (H = 15 in all folds; from the d_z = 2 campaign, the RNN has no d_z) |
| `canonical/diva_spec.json` | full-cohort recipe (lmbd 0.2, H 10, 3000/3000 epochs, no step 2.5, d_z 8) = per-key mode of the per-fold winners; written for the release, the original launcher passed these values directly |
| `canonical/diva_choice.json` | canonical seed 412 (lowest cv_val_loss among the 30 seeds; criterion not recorded in the file) |
| `canonical/rnn_choice.json` | canonical RNN seed |
| `tau_star.csv` | leave-one-fold-out tau* of the Fig. 3a DIVA (0.2 / 0.2 / 0.2), recomputed with `diva.evaluate.lofo_tau` from the published tau sweep |

## 1. Hyper-parameter search (frozen)
```
python experiments/select_hp.py optuna --dataset dezfouli --arch diva --fold F --z 3 --data_dir $D/dezfouli/fold$F \
    --study_dir $R/search/dezfouli_z3 --runs_root $R/search/dezfouli_z3/diva/fold$F --n_trials 80
python experiments/select_hp.py optuna --dataset dezfouli --arch rnn --fold F --z 2 --data_dir $D/dezfouli/fold$F \
    --study_dir $R/search/dezfouli_z2 --runs_root $R/search/dezfouli_z2/rnn/fold$F --n_trials 80
```
The published searches (2026-05-29) ran before the 2026-09-05 fix of the inner-CV model factory (their inner-CV step-2 models used a per-block
encoder and a non-resetting CPRNN), so rerunning them gives different scores; the winners are frozen above.

## 2. Per-fold models of Fig. 3a: DIVA 10 seeds (`FINAL_SEEDS[:10]`), RNN 30 seeds, per outer fold F
Step 1 with a padded step 2 (`$R/dezfouli/heldout_z8/diva`, also the d_z = 8 pool of §5), then the published pack_padding step 2 on the identical
step 1 (`$R/dezfouli/heldout_z8_packed/diva`; fold 2 also runs step 2.5, 400 epochs), and the RNN (`$R/dezfouli/heldout/rnn`):
```
python experiments/train.py --seed S --fold F --dgp dezfouli --data_dir $D/dezfouli/fold$F --run_dir $R/dezfouli/heldout_z8/diva/fold$F/seed_$S \
    --latent True --same_enc_dec True --step2_5_lr 0.0005 --continuous_encoder True --hp_json $H/per_fold/diva/fold$F.json --z 8
python experiments/train.py --seed S --fold F --dgp dezfouli --data_dir $D/dezfouli/fold$F --run_dir $R/dezfouli/heldout_z8_packed/diva/fold$F/seed_$S \
    --latent True --same_enc_dec True --step2_5_lr 0.0005 --continuous_encoder True --hp_json $H/per_fold/diva/fold$F.json --z 8 \
    --pack_padding True --step1_from $R/dezfouli/heldout_z8/diva/fold$F/seed_$S
python experiments/train.py --seed S --fold F --dgp dezfouli --data_dir $D/dezfouli/fold$F --run_dir $R/dezfouli/heldout/rnn/fold$F/seed_$S \
    --latent False --epochs 3000 --hp_json $H/per_fold/rnn/fold$F.json
```
Evaluation: tau sweep (N = 200, every pass seeded 0), CPRNN = z = 0 of the same (fold 2: step-2.5 fine-tuned) decoder:
```
python experiments/evaluate.py heldout --diva_run $R/dezfouli/heldout_z8_packed/diva/fold$F/seed_$S --data_dir $D/dezfouli/fold$F --fold F --seed S \
    --taus 0,0.1,0.2,0.35,0.5,0.7,1 --out $R/eval/dezfouli/heldout/fold${F}_seed$S.csv
```
tau* per fold = `diva.evaluate.lofo_tau(all rows, [])` (frozen: `tau_star.csv`); DIVA = mean over seeds at tau*. The RNN column is the
per-participant mean over the 30 RNN seeds of `rnn_nll` (computed by `analysis/dezfouli/heldout_nll.py` from `$R/dezfouli/heldout/rnn`).
Cognitive models: `python experiments/dezfouli/fit_cognitive.py --fold F` -> `$R/dezfouli/cognitive/fold{F}/`.

## 3. Full-cohort ("canonical") models (Fig. 3b/c, S3d, S4, S9d): 101 participants
```
python experiments/train.py --seed S --dgp dezfouli --data_dir $D/dezfouli_all101_fix --run_dir $R/dezfouli/full_z8/diva/seed_$S \
    --latent True --same_enc_dec True --step2_5_lr 0.0005 --hp_json $H/canonical/diva_spec.json
python experiments/train.py --seed S --dgp dezfouli --data_dir $D/dezfouli_all101_fix --run_dir $R/dezfouli/full/rnn/seed_$S \
    --latent False --epochs 3000 --hidden 15
```
Seeds: `FINAL_SEEDS` (30; Fig. 3c uses seed 412, `canonical/diva_choice.json`) plus 420-489 for the 100-seed read-out of Fig. 3b (DIVA and RNN).
Downstream analyses use the step-1 embeddings (`step1_z_lookup.npy`) and the step-1 CPRNN (`frozen_decoder/policy_model.pt`, `diva.evaluate.load_step1`),
and the RNN hidden states (`diva.evaluate.rnn_nll` returns them). These runs use the per-block encoder (no `--continuous_encoder`), as published.
The published 30-seed RNN pool was trained when the default data directory held all 101 participants (its config records no data directory).
d_z ablation pools (S9d): the DIVA command with `--z k` and `--run_dir $R/dezfouli/full_z$k/diva/seed_$S`, k in {1, 2, 3, 5, 10, 12}, the same 100 seeds.
(The published 30-seed pools for k = 1, 2, 3 predate this launcher: no recorded data directory, step 2.5 = 400 epochs for k = 1, 2; only their
step-1 embeddings are used.)

## 4. Step-2 posteriors of the full-cohort models (Fig. S3d): `$R/dezfouli/full_z8_packed/diva/seed_$S`, `FINAL_SEEDS`
pack_padding step-2 retrain on the identical step 1:
```
python experiments/train.py --seed S --dgp dezfouli --data_dir $D/dezfouli_all101_fix --run_dir $R/dezfouli/full_z8_packed/diva/seed_$S \
    --latent True --same_enc_dec True --step2_5_lr 0.0005 --hp_json $H/canonical/diva_spec.json --continuous_encoder True --pack_padding True \
    --step1_from $R/dezfouli/full_z8/diva/seed_$S
```

## 5. d_z ablation of the held-out comparison (Fig. S10b): `$R/dezfouli/heldout_z$k/diva/fold$F/seed_$S`, k in {1, 2, 3, 5, 8, 10, 12}
The step-1 command of §2 with `--z k` (padded step 2, **no** pack_padding retrain; k = 8 is the §2 pool), `FINAL_SEEDS[:10]`, and its tau sweep:
```
python experiments/train.py --seed S --fold F --dgp dezfouli --data_dir $D/dezfouli/fold$F --run_dir $R/dezfouli/heldout_z$k/diva/fold$F/seed_$S \
    --latent True --same_enc_dec True --step2_5_lr 0.0005 --continuous_encoder True --hp_json $H/per_fold/diva/fold$F.json --z k
python experiments/evaluate.py heldout --diva_run $R/dezfouli/heldout_z$k/diva/fold$F/seed_$S --data_dir $D/dezfouli/fold$F --fold F --seed S \
    --taus 0,0.1,0.2,0.35,0.5,0.7,1 --out $R/eval/dezfouli/heldout_z$k/fold${F}_seed$S.csv
```

## 6. Within-participant-split step-1 arms (Fig. S1): `$R/wps/{dezfouli,dezfouli_block}/{diva,rnn}/seed_$S`, seeds 200, 300, 400, no inner CV
`W=dezfouli` (last 20 % of every block held out) and `W=dezfouli_block` (2 of 12 blocks held out):
```
python experiments/train.py --seed S --dgp dezfouli --data_dir $D/wps/$W --run_dir $R/wps/$W/diva/seed_$S --no_inner_cv True --latent True \
    --same_enc_dec True --step2_5_lr 0.0005 --lmbd 0.2 --z 3 --hidden 10 --epochs 100 --step1_epochs 3000 --step2_5_epochs 0
python experiments/train.py --seed S --dgp dezfouli --data_dir $D/wps/$W --run_dir $R/wps/$W/rnn/seed_$S --no_inner_cv True --latent False \
    --epochs 3000 --hidden 15 --z 1
```
