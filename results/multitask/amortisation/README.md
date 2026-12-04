# Step-1 embedding versus step-2 posterior, multi-task data (Fig. S3d, right axis)

Full-cohort DIVA (three tasks, d_z = 3), 10 seeds; step 2 retrained with padding-skipping. Read-out = the Fig. 4b procedure (LOO ridge R² of
a trait), training-set bootstrap B = 500.

`readout_summary.csv` — 12 rows, columns as in `results/dezfouli/amortisation/README.md`; `target` ∈ {`WM_composite_R2` (working-memory
composite, n = 175; Fig. S3d, S4-050, S4-052), `BIG5_open_R2` (openness, n = 236; quoted in SI Section 3 only)}. The openness target here uses
the questionnaire scoring *before* the correction applied in the main text (reverse-keyed items not reversed); the working-memory composite
is unaffected.

`fidelity.csv` — 10 rows: `seed`, `fid` (LOO ridge R² of ẑ predicted from μ), `sd_ratio`. S4-048: mean ± s.d. over seeds.

Produced by `analysis/amortisation.py human --dataset multitask` (z: `runs/multitask/t012/full_z3_fix/diva/seed_S`; mu:
`runs/multitask/t012/full_z3_packed/diva/seed_S`; h: `runs/multitask/t012/full/rnn/seed_S`, session-1 blocks; S = FINAL_SEEDS[:10]). The
published mu were extracted on a GPU; on a CPU they differ by up to 6e-4, which moves the working-memory R^2 of mu from 0.0550 to 0.0541
(the read-out itself reproduces every published value exactly on the published mu).