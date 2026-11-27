# ROGII 2 — Wellbore Curve Tracing (Kaggle)

Competition: https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing
Deadline: **2026-12-20 23:00 UTC** · Prize $10,001 · 5 submissions/day · Kaggle creds: `../.kaggle_home_foysal/.kaggle/kaggle.json`

## Data in Kaggle notebooks (host instruction)
Competition data cannot be attached to notebooks. Add the datasets `asimandia/rogii-wellbore-train` and `asimandia/rogii-wellbore-test` instead (in kernel-metadata, `dataset_sources`). Submit by uploading a file on the Submit page or via the API.

## Folders
| Folder | Purpose |
|---|---|
| `Advanced EDA/` | EDA notebooks and figures |
| `Resources/` | Papers, external resources; `competition_files/` = AGENTS.md, metric.py, metric_native.rs, sample_submission.csv |
| `Write-up/` | `FINDINGS.md` — findings for the final write-up |
| `Experiments/` | One folder per experiment (copy `_TEMPLATE ...`) |

## Status
- [x] Project structure created (2026-11-21)
- [x] Research 0: ROGII-1 vs ROGII-2 comparison → `Resources/ROGII1_vs_ROGII2_comparison.md`
- [x] ROGII-2 Rules and pages, official baseline, and ROGII-1 top writeups fetched via kagglesdk (`Resources/`)
- [x] Advanced EDA (Kaggle `foysalemonshanto/rogii2-advanced-eda` v3) → `Advanced EDA/`. Key point: fragmentation inside windows is far costlier than merging.
- [ ] Experiment 1: host baseline plus minimal ROGII-1 adaptations (v1 all batches; v2 fresh wells every epoch)
- [ ] Research (papers: curve/line tracing, digitising well logs, skeleton linking)
- [ ] Experiment 1 — baseline U-Net (all batches except b12, validate on b12)

## Best scores
Public LB on 2026-11-21: #1 0.8942, #10 0.762

| Experiment | CV (b12) | Public LB |
|---|---|---|
| Host baseline (asimandia/rogii-baseline-unet-2gpu-local, unchanged output) | 0.4323 | **0.4161** |

## Experiment log
| # | Name | Date | Status | CV | LB | Key takeaway |
|---|---|---|---|---|---|---|
| 1 | Host baseline + ROGII-1 minimal adaptations | 2026-11-26 | v1 cancelled by user; profile done (bf16 on T4 → fp16 fix, ~1.6×); v2 smoke OK; v2 full run 1 died in epoch 11 (out of RAM) → memmap fix `[E1v2-mem]`, not re-run yet | — | — | Crops of two epochs in RAM (16.8 GB) is too much on Kaggle |

## Known baselines (from AGENTS.md)
- Official U-Net + skeleton linking baseline ≈ 0.42 public (one training batch). More batches help.
- Most loss = fragmentation and merging of curves, not pixel accuracy → focus on pixel-map → curve instances.
