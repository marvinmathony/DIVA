# Questionnaire and working-memory targets (Fig. 4b, 4c, S6c, S7, Tables S3/S4)

Producer: `analysis/multitask/participants.py` (`diva.data.multitask.load_traits` on the public files in `data/raw/`).

## `trait_targets.csv` (238 rows, participant order of all multi-task files)
`subid` and 14 measures, with the **corrected questionnaire scoring** used throughout the paper:
| column | measure |
|---|---|
| `PANAS_PA`, `PANAS_NA` | PANAS positive / negative affect (standard item split: PA = items 1,3,5,9,10,12,14,16,17,19) |
| `STICSA` | STICSA anxiety (attention-check item STICSA_9 dropped) |
| `PHQ` | PHQ-9 depression (attention-check item PHQ_9_6 dropped) |
| `CEI` | curiosity and exploration inventory (CEI_2 reverse-keyed) |
| `BIG5_open` | Big-Five openness (BIG_5_1/3/5 reverse-keyed) |
| `AxDep`, `posMood`, `negMood`, `Exp` | CFA factor scores of the source study (session 1 only; NaN for 63 participants) |
| `WM_OS`, `WM_SS`, `WM_WMU` | operation span, symmetry span, updating: recall accuracy, mean of the two repetitions (session 2 only; NaN for 61) |
| `WM_composite` | mean of the three spans |
Questionnaire scores are item means, averaged over sessions 1 and 2 where both exist.

The four CFA factor scores come from `CFA_compound_questionnaire_factors_s1.csv`, provided by the authors of the original study (it can be
recomputed from their public OSF data and scripts; see `data/README.md`); without that file in `data/raw/` the analysis script keeps these
four columns from the existing `trait_targets.csv`. They enter only the
"Anx/Dep, pos mood, neg mood, Exploration" bars of Fig. 4b/c, none of which carries a reported effect.

Note: shipped values = original output as parsed by pandas' default CSV parser; a fresh analysis run differs by at most a few units in the last
place in some entries.
