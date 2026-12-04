# Data

## Raw data (`data/raw/`, not in the repository)

`python data/download.py` downloads the public behavioural data and checks every file against the md5 checksum of the copy the paper
was computed from.

| file | source | licence |
|---|---|---|
| `for_plos.csv` | Dezfouli, Griffiths, Ramos, Dayan & Balleine (2019), *PLoS Comput Biol* 15:e1006903, S1 Data (zip) | CC BY 4.0 |
| `final2armedBanditSession{1,2}.csv`, `finalRestlessSession{1,2}.csv`, `finalHorizonSession{1,2}.csv`, `finalQuestionnaireDataSession{1,2}.csv`, `wm-performance.csv` | Witte, Thalmann & Schulz, OSF project [ra7su](https://osf.io/ra7su) ("Measuring Exploration Strategies"), folder `data/` | none stated on OSF (files are downloaded, not redistributed) |

`CFA_compound_questionnaire_factors_s1.csv` (confirmatory-factor-analysis scores AxDep, posMood, negMood, Exp of 175 participants) was
**provided by the authors of the original study**; it is not part of their OSF data release, so `download.py` cannot fetch it. Everything
needed to compute it is public on OSF: the questionnaire data above and the authors' scripts `analysis/prep_questionnaire_data.R`
(attention checks, reverse coding, questionnaire scores) and `analysis/questionnairesCFA.R` (lavaan model
`AxDep =~ STICSAcog + STICSAsoma + PHQ_9; posMood =~ PANASpos; negMood =~ PANASneg; Exp =~ BIG_5 + CEI`). Put the file into `data/raw/` to use it.
The four factor scores are 4 of the 14 trait targets of Fig. 4b and 4c (the bars "Anx/Dep", "pos mood", "neg mood", "Exploration"); no
Table S3/S4 row or number in the text depends on them, and their values are shipped in `results/multitask/traits/trait_targets.csv`.
`diva.data.multitask.load_traits` reads the file from `data/raw/` if it is there and otherwise returns the other 10 targets.

## Simulated data (`data/synthetic/`, shipped)

`dataset{D}.npz` for the main-text datasets 100-109 and the original cohort 0, 1, 2, 3, 5, 7, 10, 12, 15, 17 (1.8 MB in total):
`c_train`, `c_test` (200 agents x 200 trials, uint8), `r_test` (200, 200), `rewards_train` (200 agents, 2 arms, 200 trials).
The simulator (`diva.simulate.synthetic`) drew the reward probabilities of the lean and rich environments with Python's unseeded `random`
module, so about two thirds of the reward schedules cannot be regenerated. Everything else (true parameters, choice probabilities, inputs,
trial tables) is rebuilt from these arrays by `diva.data.synthetic.load`. Datasets 0 and 2 also store `p_train`, `p_test` and `nll_test`
(float64), whose original values differ from a replay by at most 1 ulp (computed on hardware with different exp/log implementations).

## Processed data (`data/processed/`, not in the repository)

`python experiments/<dataset>/prepare_data.py` builds the arrays the models are trained on. Every file is byte-identical to the
corresponding file of the original pipeline (tests/test_cogdata_data.py; original directory names in the last column).

| directory | content | original directory |
|---|---|---|
| `dataset{D}/` | simulated training and test agents, true parameters, reward schedules | `data_dataset{D}/` |
| `dataset{D}/fold{F}/` | outer 3-fold split of the 200 training agents | `data_dataset{D}/fold{F}/` |
| `wps/synth_d{D}/` | within-participant split, D in 0, 2, 5, 10, 17 | `data_wps/synth_d{D}/` |
| `dezfouli/fold{F}/` | outer 3-fold split of the 101 participants | `data_dezfouli/fold{F}/` |
| `dezfouli_all101_fix/` | full cohort in subid order, train = test | `data_dezfouli_all101_fix/` |
| `wps/dezfouli/`, `wps/dezfouli_block/` | within-participant splits | `data_wps/dezfouli/`, `data_wps/dezfouli_block/` |
| `multitask/s2/` (+ `fold{F}/`) | two-armed + restless blocks, sessions pooled (238 participants) | `data_thalmann_s2/` (fold directories had no writer) |
| `multitask/s2_full/` | the same, train = test (two-task model of Fig. 4f) | `data_thalmann_s2_full/` (no writer) |
| `multitask/sub_{t0,...,t012}/fold{F}/` | task subsets incl. the horizon task, per outer fold | `data_sub_{...}/fold{F}/` |
| `multitask/sub_{t0,...,t012}_full/` | task subsets, train = test | `data_sub_{...}_full/` |
| `multitask/wps/t{0,1,2}/` | within-participant splits | `data_wps/thalmann_t{0,1,2}/` |
| `multitask/sub_{t0,t1,t2,t012}_fixpad/fold{F}/`, `multitask/sub_t012_full_fixpad/` | -100 padding (below) | `data_sub_*_fixpad/` (`data_sub_t012_fixpad` had no writer) |

Arrays: `xin_{train,test,val}.npy` (participants, blocks, trials, features), `c_*.npy` (choices; -100 = not scored),
`choice_one_hot_*.npy`, `df_{train,test}.csv` (participant ids), plus dataset-specific files described in `diva/data/<dataset>.py`.
Sizes: simulated 0.27 GB, Dezfouli 0.04 GB, multi-task about 12 GB (`--only` writes a subset).

### Padding of the multi-task inputs

The original multi-task loaders wrote all-zero input rows, instead of the padding value -100, for trials whose previous trial is missing
(blocks of a session a participant did not do; rows after the end of a horizon-5 game), so models that do not pack sequences saw these
rows as trials. `diva.data.multitask` writes -100 by default (`zero_rows=False`); `prepare_data.py` writes the zero-row arrays under the
original names, because most published model pools were trained on them: per-task step 1, CPRNN and RNN, the restless-task DIVA and the
d_z NLL pools (`sub_t{k}/fold{F}`), the joint three-task RNN (`sub_t012/fold{F}`), the canonical full-cohort, data-scaling and d_z decoding
pools (`sub_*_full`), the two-task model of Fig. 4f (`s2_full`) and the within-participant models (`wps/t{k}`). The `*_fixpad` directories
(-100) are the inputs of the pack_padding step-2 retrains of DIVA for the two-armed and horizon tasks (`sub_t0_fixpad`, `sub_t2_fixpad`),
the joint three-task DIVA (`sub_t012_fixpad`) and the full-cohort step-2 posteriors of Fig. S3d (`sub_t012_full_fixpad`). Targets and
one-hot choices are identical in both variants, so likelihoods are unaffected.
