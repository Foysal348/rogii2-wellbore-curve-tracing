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
- [x] Experiment 1: host baseline plus minimal ROGII-1 adaptations. full_11h50 died of OOM at epoch 44/47; ep43 checkpoint b12 0.4838
- [x] Experiment 2: linking sweep on ep43 maps (0.4953 → 0.5106)
- [x] Experiment 3: Viterbi/Hungarian decoder (0.5597 → 0.5945 on 50 wells)
- [x] Experiment 4: pretrained EfficientNetV2-S U-Net (smoke OK; became the E6/E7 base, "E4b")
- [x] Experiment 5: decoder/TTA tuning. Final decoder = E3 + MIN_TRACK 1200, ACCEPT 12, DX_BASE 90 (+0.08–0.09)
- [x] Experiment 6: 11 GPU training screens. All within seed noise (DEV ~0.016); S1/S5/S7 kept for the full run
- [x] Experiment 7: full run S1+S5+S7 with the RAM leak fixed. Local 0.646, **LB 0.6463**, 7.55 h, RAM flat
- [x] Experiment 8: representation ceilings on GT input (mask 0.811, thin GT 0.851; C2 rejected, C1 undecided)
- [x] Experiment 9: teammate colour_rows + LightGBM filter on E7 maps. A1 LB 0.6830; **B (filter retrained on our wells) LB 0.6942 = best**
- [x] Experiment 10: per-window selector FIN vs CR+B on E9-B (sel_win m0.05): **LB 0.7221 = best**. fit2/adapt hung (Pool deadlock), miss died
- [x] Experiment 11/12: ConvNeXtV2 / HRNet-W48 Coord-U-Net (ECG 3rd/14th donor code) trained (E11 98 ep, val loss 0.0892; E12 34 ep); inference running
- [ ] Research (papers: curve/line tracing, digitising well logs, skeleton linking)

## Best scores
Public LB on 2026-11-21: #1 0.8942, #10 0.762

| Experiment | CV (b12) | Public LB |
|---|---|---|
| Host baseline (asimandia/rogii-baseline-unet-2gpu-local, unchanged output) | 0.4323 | **0.4161** |
| E1 full_11h50 ep43 + host linking | 0.4838 | — |
| E1 ep43 + E2-tuned linking (60 b12 + 30 b11) | b12 0.4958 (all 0.5106) | — |
| E1 ep43 + E3 decoder (30 b12 + 20 b11; host E2-tuned 0.5597 on same wells) | b12 0.6273 (all 0.5945) | — |
| E7 full run (S1+S5+S7) + E5 final decoder (90 wells) | 0.646 | 0.6463 |
| E9 A1: colour_rows + teammate c5 filter, keep 0.15, E7 maps | 0.741 | 0.6830 |
| E9 B: colour_rows + filter retrained on our 90 wells, keep 0.15, E7 maps | 0.732 | 0.6942 |
| **E10 sel: E9-B + per-window selector (FIN where pred > 0.05)** | 0.746 | **0.7221** |

Local CV from E7 on = 90 E5 val wells (60 b12 + 30 b11), well mean.

## Leaderboard history
| Date | Submission | Local | Public LB |
|---|---|---|---|
| 2026-11-21 | Host baseline (unchanged output) | 0.4323 (b12) | 0.4161 |
| 2026-12-03 | E7 full run + final decoder | 0.646 | 0.6463 |
| 2026-12-03 | E9 A1 (teammate c5 filter) | 0.741 | 0.6830 |
| 2026-12-03 | E9 B (filter retrained on our wells) | 0.732 | 0.6942 |
| 2026-12-05 | E10 sel_win m0.05 on E9-B | 0.746 | 0.7221 |
| 2026-12-06 | E14 mix: E7-CRB + E11-FIN selector (Foysal) | 0.7555 | **0.7355** |
| 2026-12-13 | E22 K3E (best of 5 E22 policies) | 0.7552 | 0.7348 |
| 2026-12-16 | E23: public baseline by MatveyVarfolomeev, unchanged | 0.8663 on 32 b12 wells (not the 90-well val) | **0.8545** |
| 2026-12-19 | E23 probe p1: baseline + LightGBM editor, all edit types tau .08, binary/palette images only (4 more probes 0.8546-0.8548) | dev32 +0.0004 | **0.8549** |
| 2026-12-20 | E23 s3: baseline + LightGBM editor, ADD .05 + REPLACE .02 on binary/palette, REPLACE .02 on colour (4 more 0.8549-0.8554) | dev32 +0.0007 (bp part +0.0006) | **0.8555** |

Decoder changes: local ≈ LB. Filter: local overestimates LB by ~0.04–0.06.

## Experiment log
| # | Name | Date | Status | CV | LB | Key takeaway |
|---|---|---|---|---|---|---|
| 1 | Host baseline + ROGII-1 minimal adaptations | 2026-11-26/27 | v1 cancelled; profile (bf16 on T4 → fp16, ~1.6×); v2 smoke OK; v2 run 1 died epoch 11 (two crop pools in RAM) → memmap; full_11h50 (47 epochs, mode-weighted, zone crops) died of OOM at epoch 44 after 6.9 h (RAM +0.47 GB/epoch) | b12 0.4838 (ep43) | — | Project RAM to the end of the run; cgroup, not psutil; checkpoint every epoch |
| 2 | Linking parameter tuning (CPU, ep43 weights) | 2026-11-28 | done, 7.8 CPU h | 0.4953 → 0.5106 (90 wells) | — | Only THRESHOLD 0.35 + DX_BASE 60 help; missed unchanged; maps not saved |
| 3 | Viterbi curve decoder (CPU, ep43) | 2026-11-29 | done (v1) | 0.5945 vs 0.5597 (50 wells) | — | Missed 2.06 → 1.51, spurious 1.17 → 2.31; best of 14 configs (selection bias) |
| 4 | Pretrained encoder U-Net | 2026-11-30 | smoke OK (v1 misaligned-address crash fixed) | val 0.4612 (5 wells, 3 epochs) | — | Full run: add E3 decoder + save prob maps |
| 5 | Decoder and TTA improvements (CPU) | 2026-11-30/12-01 | done (on E6 S0a maps, DEV/CONFIRM split) | E3 default 0.5204 → final 0.6047 | — | Only #15 (MIN_TRACK 1200, ACCEPT 12, DX_BASE 90) helps; ROGII-1 decoder tricks and TTA don't; oracle 0.679 |
| 6 | Training screens (GPU) | 2026-12-01 | done, 11 runs, 10.5 GPU h | all within seed noise (DEV 0.016) | — | Nothing passes; keep S1 decoy, S5 thin GT, S7 photometric; RAM +0.3–1.1 GB/epoch in every run |
| 7 | Full run S1+S5+S7 + final decoder | 2026-12-01 | done, 7.55 h (train 4.15 h, test 3.04 h), RAM slope −0.01 GB/epoch | 0.646 (90 wells) | 0.6463 | Leak = glibc malloc retention; fixed by mallopt/malloc_trim/persistent DP threads/worker recycling. Local ≈ LB |
| 8 | Representation ceiling test (CPU) | 2026-12-01 | done, 3 kernels | GT mask 0.811, thin GT 0.851 | — | >8-curve windows stay 0.45–0.59; C2 (slope/crossing head) rejected; C1 tracer undecided (geometric stand-in too weak) |
| 9 | Teammate colour_rows + LightGBM filter on E7 maps (CPU) | 2026-12-02/03 | done; test v1 deadlocked (fork after OpenMP), v2 OK | A1 0.741, B 0.732 | A1 0.6830, **B 0.6942** | Filter is the gain; it must be trained on our own maps; filter local overestimates LB by ~0.04–0.06 |
| 10 | colour_rows tuning + miss analysis + selector (CPU) | 2026-12-03/05 | sel done; fit2 hung 12 h (Pool deadlock after child LightGBM), adapt hung, miss died | sel_win m0.05 0.746 (DEV +0.018, CONF +0.010 vs CRB) | **0.7221** | Choosing FIN vs CR+B per 1600-row window helps; LB gain (+0.028) above local (+0.014) |
| 19 | Conditioned per-curve tracer (GPU) | 2026-12-07/08 | v2 full run running (v1 cancelled: no stop inside an epoch) | ep16 unguided within-2px 0.732 | — | split_v1 from here; no old artefacts |
| 20 | Readout oracle (CPU) | 2026-12-08 | done (v4, 304 wells; v3 cancelled) | gate PASS; top5 best, S4 0.885 / 0.883 | — | dp_l1 worst even on clean data |
| 21 | E19 tracer inference (GPU) | 2026-12-08 | built; CPU smoke PASS; decoder + readout chosen on SEL (`e21-sel`) before DEV/CONFIRM (`e21-infer`) | oracle top5_cut 1.000 | — | old E6_FINAL was tuned on old maps + DEV: replaced by a SEL grid |
| 22 | Embedding + multi-source selector on E7 (CPU) | 2026-12-13 | done; 5 test shards 1000/1000, FAILED 0; 5 LB submits | K3E 0.7552, CRE0 0.7566 | K3E 0.7348 | Old path (user OK). Threshold 0 gives +0.008 on LB; E15 embedding only +0.0014; nothing beats 0.7355 |
| 23 | Public 0.8545 baseline and residual editing | 2026-12-16 to 12-20 | done; editor and image-ranker gates failed | dev32 0.8663, editor 0.8635 | 0.8545, probes up to 0.8555 | Oracle +0.0605; trained editor -0.0028 on dev32 but +0.0001 to +0.0004 on the LB (5 probes); image ranker negative on training wells |

## Known baselines (from AGENTS.md)
- Official U-Net + skeleton linking baseline ≈ 0.42 public (one training batch). More batches help.
- Most loss = fragmentation and merging of curves, not pixel accuracy → focus on pixel-map → curve instances.
