# Participants (Methods "Multi-task dataset"; cohort masks of Figs. S6, S7)

Producer: `analysis/multitask/participants.py` (`diva.data.multitask.cohort` and the public questionnaire files in `data/raw/`).

## `participants.csv` (238 rows, participant order of all multi-task files)
| column | content |
|---|---|
| `subid` | participant ID |
| `has_s1`, `has_s2` | completed session 1 / session 2 (236 / 177; 175 both, 2 session 2 only) |
| `age` | age in years: session-1 questionnaire value, else session-2 value |
| `age_source` | `session1`, `session2`, or `session2 (session-1 entry 339)` |
| `sex_code` | `Sex_0` of the questionnaire files (session 1, else session 2; identical in both sessions for all 175 returners) |

Rule that reproduces the Methods values (no script for them existed in the source analysis):
- Participant 60 has session-1 age 339 (impossible) and session-2 age 39; we use 39. The session-2 age column contains further invalid entries
  (participants 262 and 309: 43121212 and 3318), which are never used because those participants have valid session-1 ages.
- Sex codes: 1 = 120, 0 = 116, 2 = 2. The paper reports 120 female, 116 male, 2 other / not disclosed, i.e. 1 = female, 0 = male,
  2 = other; the public files ship no codebook, so this mapping is inferred from the counts.
Result: N = 238, age 18–50, M = 34.0, SD = 7.9 (with participant 60 dropped instead: n = 237, SD 7.95).
