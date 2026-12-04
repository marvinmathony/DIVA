# Simulated data: model training and held-out evaluation (Fig. 2, S1, S3, S9, S10)

`D=data/processed` (arrays written by `experiments/synthetic/prepare_data.py`; layout in `experiments/train.py`), `R=runs` (or `$DIVA_RUNS`; the
run layout of every pool is listed in `experiments/README.md`), `H=experiments/synthetic/hyperparameters`. Seeds: `FINAL_SEEDS` in
`diva/selection/config.py` (30). The paper's ten datasets are `ID = 100 ... 109`; the original cohort `ID = 0, 1, 2, 3, 5, 7, 10, 12, 15, 17`
enters Fig. S3a and S1. Every training command trains one seed; loop over seeds / folds / datasets, locally or with
`experiments/slurm_example.sh` (one GPU job per seed was used for the paper; the code runs on CPU, slowly).

## Frozen artifacts (`hyperparameters/`)
| file | content |
|---|---|
| `per_fold/dataset{ID}/diva/fold{F}.json` | per-fold DIVA winner (Optuna, d_z anchored at 1, 16 trials), both cohorts |
| `per_fold/dataset{ID}/rnn/fold{F}.json` | per-fold RNN winner (6 trials), both cohorts |
| `canonical/dataset{ID}/{diva,rnn}_spec.json` | full-cohort HPs (modal winner, >= 2/3 folds), ID 100-109 |
| `canonical/dataset{ID}/{diva,rnn}_choice.json` | canonical seed (lowest saved training loss: no inner CV) |
| `tau_star.csv` | leave-one-fold-out posterior temperature (tau* = 1 in 23/30 folds; Fig. 2a is untempered); column `n_sessions` was mislabelled `n_seeds`, only seeds 200/300/400 entered |

## 1. Hyper-parameter search (per dataset ID and outer fold F; frozen, not bit-reproducible)
```
python experiments/select_hp.py optuna --dataset synthetic --arch diva --fold F --z 1 --data_dir $D/dataset$ID/fold$F \
    --study_dir $R/search/synthetic/dataset$ID --runs_root $R/search/synthetic/dataset$ID/diva/fold$F --n_trials 16
python experiments/select_hp.py optuna --dataset synthetic --arch rnn --fold F --data_dir $D/dataset$ID/fold$F \
    --study_dir $R/search/synthetic/dataset$ID --runs_root $R/search/synthetic/dataset$ID/rnn/fold$F --n_trials 6
python experiments/select_hp.py optuna_winner --dataset synthetic --arch diva --fold F --z 1 --study_dir $R/search/synthetic/dataset$ID --out $H/per_fold/dataset$ID/diva/fold$F.json
```
(The paper's searches ran 16 parallel workers with `--worker 0..15 --n_trials 1`, and predate a fix of the inner-CV model factory that does not
affect single-block synthetic data.)

## 2. Per-fold models (Fig. 2a/b, S3a): 30 seeds x 3 folds; ID 100-109 and the original cohort
Pools `$R/synthetic/dataset$ID/heldout_z1/diva/fold$F/seed_$S` and `$R/synthetic/dataset$ID/heldout/rnn/fold$F/seed_$S`:
```
python experiments/train.py --seed S --fold F --dataset_id ID --data_dir $D/dataset$ID/fold$F --run_dir $R/synthetic/dataset$ID/heldout_z1/diva/fold$F/seed_$S \
    --latent True --same_enc_dec True --hp_json $H/per_fold/dataset$ID/diva/fold$F.json
python experiments/train.py --seed S --fold F --dataset_id ID --data_dir $D/dataset$ID/fold$F --run_dir $R/synthetic/dataset$ID/heldout/rnn/fold$F/seed_$S \
    --latent False --epochs 3000 --hp_json $H/per_fold/dataset$ID/rnn/fold$F.json
```
Evaluation (causal posterior-weighted marginal likelihood, N = 200; CPRNN = z = 0; training-participant latents first):
```
python experiments/evaluate.py synthetic_fold --kind diva --runs_root $R/synthetic/dataset$ID/heldout_z1/diva/fold$F --data_dir $D/dataset$ID/fold$F \
    --out $R/eval/synthetic/dataset$ID/heldout/fold$F/diva
python experiments/evaluate.py synthetic_fold --kind rnn  --runs_root $R/synthetic/dataset$ID/heldout/rnn/fold$F --data_dir $D/dataset$ID/fold$F \
    --out $R/eval/synthetic/dataset$ID/heldout/fold$F/rnn
```
Posterior-temperature sweep (tau*; ID 100-109, seeds 200, 300, 400):
```
python experiments/evaluate.py heldout --diva_run $R/synthetic/dataset$ID/heldout_z1/diva/fold$F/seed_$S --data_dir $D/dataset$ID/fold$F --fold F --seed S \
    --taus 0,0.1,0.2,0.35,0.5,0.7,1 --out $R/eval/synthetic/dataset$ID/heldout_tau/fold${F}_seed$S.csv
```
then `diva.evaluate.lofo_tau` (frozen: `tau_star.csv`).

## 3. Full-cohort ("canonical") models (Fig. 2c-e, S3b/c, S9, S10a): 30 seeds x 10 datasets, all 200 training agents
Pools `$R/synthetic/dataset$ID/full_z1/diva/seed_$S` and `$R/synthetic/dataset$ID/full/rnn/seed_$S`:
```
python experiments/select_hp.py canonical --rule modal --winners $H/per_fold/dataset$ID/diva/fold{0,1,2}.json --out $H/canonical/dataset$ID/diva_spec.json
python experiments/train.py --seed S --dataset_id ID --data_dir $D/dataset$ID --run_dir $R/synthetic/dataset$ID/full_z1/diva/seed_$S \
    --latent True --same_enc_dec True --hp_json $H/canonical/dataset$ID/diva_spec.json
python experiments/train.py --seed S --dataset_id ID --data_dir $D/dataset$ID --run_dir $R/synthetic/dataset$ID/full/rnn/seed_$S \
    --latent False --epochs 3000 --hp_json $H/canonical/dataset$ID/rnn_spec.json
python experiments/select_hp.py pick --runs_dir $R/synthetic/dataset$ID/full_z1/diva --out $H/canonical/dataset$ID/diva_choice.json
```
These runs train exactly like every other model (Methods): step 1 keeps the epoch with the lowest training loss, the number of step-2 (and RNN)
epochs is chosen by an inner 3-fold CV over the 200 agents, and `select_hp.py pick` keeps the seed with the lowest inner-validation loss.

The models shipped in `models/synthetic/` (and the results computed from them: Figs. 2c-e, S3b/c, S9a-c, S10a) were trained with an earlier
version of this code, in which step 1 kept the epoch whose choice probabilities were closest to those of the generating Q-learner, step 2 and the
RNN trained for a fixed 3,000 epochs, and the seed was picked by training loss. Retraining with the code here gives slightly different values
(e.g. |r| between the latent and the learning rate in Fig. 2c of 0.81 instead of 0.84 across the ten datasets) and the same conclusions.

## 4. d_z ablation (S3b, S9a-c, S10a): `$R/synthetic/dataset$ID/full_z$k/diva/seed_$S`, k in {2, 3, 5, 8}, seeds `FINAL_SEEDS[:10]`
The canonical DIVA command of §3 with `--z k` and `--run_dir $R/synthetic/dataset$ID/full_z$k/diva/seed_$S` (k = 1 is the canonical pool).
Held-out evaluation for S10a (seeds 200-600; untempered, the 200 separately simulated test agents, every pass seeded 0), k in {1, 2, 3, 5, 8}:
```
python experiments/evaluate.py heldout --diva_run $R/synthetic/dataset$ID/full_z$k/diva/seed_$S --rnn_run $R/synthetic/dataset$ID/full/rnn/seed_$S \
    --data_dir $D/dataset$ID --seed S --out $R/eval/synthetic/dataset$ID/full_z$k/seed$S.csv
```
Cognitive models on the same split: `python experiments/synthetic/fit_cognitive.py --dataset ID --full` (all 200 training agents, `$R/synthetic/cognitive/ds{ID}_full.csv`).

## 5. Sample size N = 100 (S3c): `$R/synthetic/dataset$ID/n100_z$k/diva/seed_$S`, k in {1, 3}, seeds 200-600
```
python experiments/synthetic/make_n100_data.py --datasets 100 101 102 103 104 105 106 107 108 109     # -> $D/dataset{ID}_n100
python experiments/train.py --seed S --dataset_id ID --data_dir $D/dataset${ID}_n100 --run_dir $R/synthetic/dataset$ID/n100_z$k/diva/seed_$S \
    --latent True --same_enc_dec True --hp_json $H/canonical/dataset$ID/diva_spec.json --z k
```

## 6. Within-participant-split step-1 arm (Fig. S1): `$R/wps/synth_d$ID/{diva,rnn}/seed_$S`
On the original-cohort datasets 0, 2, 5, 10, 17 split in time (`$D/wps/synth_d$ID`), seeds 200 and 300, no inner CV:
```
python experiments/train.py --seed S --fold 0 --dataset_id ID --data_dir $D/wps/synth_d$ID --run_dir $R/wps/synth_d$ID/diva/seed_$S --no_inner_cv True \
    --latent True --same_enc_dec True --lmbd 0.2 --z 1 --hidden 10 --step1_epochs 3000 --epochs 100
python experiments/train.py --seed S --fold 0 --dataset_id ID --data_dir $D/wps/synth_d$ID --run_dir $R/wps/synth_d$ID/rnn/seed_$S --no_inner_cv True \
    --latent False --epochs 3000 --hidden 15 --z 1
```

## 7. Cognitive models (Fig. 2a)
`python experiments/synthetic/fit_cognitive.py --dataset ID --fold F` -> `$R/synthetic/cognitive/ds{ID}_fold{F}.csv` (+ `_best_em.npz`).
