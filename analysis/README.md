# Analyses: from trained models to `results/`

These scripts compute every file in `results/` from the trained runs in `runs/` (layout: [`experiments/README.md`](../experiments/README.md)),
the evaluation outputs written by `experiments/evaluate.py`, the cognitive-model fits and the processed data. Every script writes to the shipped
`results/` location by default and takes `--out` to write elsewhere, so a rerun can be compared with the shipped files.

| scope | scripts | documentation |
|---|---|---|
| simulated data (Fig. 2) | `analysis/synthetic/*.py` | [`synthetic/README.md`](synthetic/README.md) |
| Dezfouli et al. data (Fig. 3, S4) | `analysis/dezfouli/*.py` | [`dezfouli/README.md`](dezfouli/README.md) |
| multi-task data (Fig. 4, S2, S6–S8) | `analysis/multitask/*.py` | [`multitask/README.md`](multitask/README.md) |
| within-participant predictions (Fig. S1), all datasets | `analysis/within_participant.py` | below |
| step-1 embeddings vs step-2 posteriors (Fig. S3), all datasets | `analysis/amortisation.py` | below |
| latent dimensionality (Figs. S9, S10), all datasets | `analysis/dz_ablation.py` | below |

## Cross-dataset scripts

| results | command | compute | model pools |
|---|---|---|---|
| `results/*/within_participant/*.csv` | `python analysis/within_participant.py` | CPU, 3 min | `runs/wps/*/{diva,rnn}` (within-participant split models) |
| `results/synthetic/amortisation/*.csv` | `python analysis/amortisation.py synthetic_training` and `... synthetic_pools` | CPU, 5 + 4 min on 8 cores | per-fold models; full-cohort pools of every d_z and the 100-agent pools |
| `results/{dezfouli,multitask}/amortisation/*.csv` | `python analysis/amortisation.py human --dataset dezfouli` (or `multitask`) | CPU, 11 h / 3 h on one core (bootstraps) | full-cohort pools: step-1 embeddings, step-2 posteriors (pack_padding retrain), RNN hidden states |
| `results/*/dz_ablation/heldout_nll_dz.csv` | `python analysis/dz_ablation.py nll` | CPU, < 1 min | evaluations of the per-fold pools of every d_z |
| `results/synthetic/dz_ablation/*` (α and environment decoding) | `python analysis/dz_ablation.py synthetic` | CPU, ~10 min | full-cohort pools of every d_z |
| `results/multitask/dz_ablation/wm_readout.csv` | `python analysis/dz_ablation.py multitask_readout --dz k` | CPU, ~1 h per d_z | full-cohort 3-task pools of every d_z |
| `results/multitask/dz_ablation/{pc1_correlations,rnn_pc1_reference}.csv` | `python analysis/dz_ablation.py multitask_pc1` | CPU, seconds | as above |

The exact pool paths are in the dataset READMEs and in `experiments/README.md`.

## Reproducibility notes

Run on the published models and evaluation outputs, every script reproduces its shipped file byte- or value-identically, with these exceptions:
- **Float32 recurrences on a different processor** shift a few quantities by at most 3e-7 (RNN hidden states, per-position tables); the GPU
  evaluation of the synthetic CPRNN column differs from a CPU rerun by at most 7.5e-6.
- **Simulations** (Figs. 2e, 3c, 4f) sample choices with the GPU's or the CPU's random-number stream; they are exact on the GPU type used for the
  paper (H100 for Fig. 3c; V100 for Fig. 4f) and differ in the sampled trajectories elsewhere (e.g. r = 0.986 between CPU and GPU for Fig. 4f).
- **Long bootstraps** (Fig. 3b / S9d diagnosis read-out, ~8 h on 32 cores per d_z) were verified on their first resamples, which reproduce the
  shipped values exactly; the Fig. 4b trait read-out was rerun in full and is exact.

Each dataset README lists the verification of every file.
