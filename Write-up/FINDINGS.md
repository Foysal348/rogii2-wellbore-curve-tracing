# Write-up findings — ROGII 2: Wellbore Curve Tracing

Running log of findings for the final write-up. Updated after every experiment.

## Task summary
- Input: scanned well-log TIFFs (~1.1–1.7k px wide, up to >100k px tall). Output: curves as polylines `[x,y]`, `null` = gap.
- Metric: Curve-PQ, 4 px tolerance, Hungarian matching (F ≥ 0.5), `S = ΣF / (pairs + 0.5·missed + 0.5·spurious)`, in 1,600-row windows, only inside `zone`.
- Test: 1,000 wells (30 % public / 70 % private). Deadline 2026-12-20 23:00 UTC. 5 subs/day.

## Key findings
- **Research 0 (2026-11-21), ROGII-1 vs ROGII-2** (see `Resources/ROGII1_vs_ROGII2_comparison.md`): same domain, but ROGII-1 was tabular TVT regression (RMSE) and ROGII-2 is scanned-image curve tracing (Curve-PQ). Transferable: domain priors (curves are depth-monotonic, wrap-around/backup curves, line styles and colours), sequential tracking (PF, Viterbi, DP) for linking, self-verified post-processing, and well-grouped CV. Possible synthetic data from ROGII-1 GR logs if the rules allow it.
- Metric: fragments under 50 px are dropped; 1600-row windows are scored independently; spurious and missed each cost 0.5, so remove duplicates.
- **ROGII-1 top-10 lessons:** the winners framed the target as a path through a 2D map (U-Net giving a per-column distribution, then DP or soft-argmax decoding). Synthetic-data pretraining was the biggest lever (4th, 5th, 8th, 26th place). Other wins: diverse candidates, equal-weight ensembles and seed averaging, CV over LB. This maps onto ROGII-2 as per-curve x(y) tracking with Viterbi.
- **ROGII-2 baseline weaknesses:** one curve per skeleton component (crossings get merged), greedy endpoint linking, small U-Net, b01 only.
- **Rules:** external data and pretrained models are allowed (public or reasonable). Submissions are CSV or zip uploads.
- Public LB on 2026-11-21: top 0.894 vs baseline about 0.42.

## What worked / what didn't (updated 2026-11-30)
- Worked: fp16 + GradScaler on T4 (epoch 864 s → ~480 s); memmap crop slots (prefetch wait 79–149 s → 0–1 s); a checkpoint every epoch (saved ep43 of a run that died); mode-weighted sampling + zone-centred crops + fresh wells (ep43 b12 0.4838 vs host 0.4323 with host linking, +0.05 from training alone).
- Worked a little: host linking tuning (E2, 0.4953 → 0.5106 on 90 wells; only THRESHOLD 0.35 and DX_BASE 60 matter, missed 2.48 → 2.46).
- Worked: E3 decoder (0.5597 → 0.5945 on 50 wells, same ep43 maps; missed 2.06 → 1.51 but spurious 1.17 → 2.31). Best of 14 configs on the same wells, so selection bias; default config was worse (0.4986).
- Didn't: two crop pools in RAM (E1 v2 run 1 died, epoch 11); trusting psutil RAM (full_11h50 OOM at epoch 44/47); not saving prob maps (E3 had to recompute them, ~4 CPU h).

## Advanced EDA (v3 run, 2026-11-26), report in `Advanced EDA/EDA_v1_report.md`
- Train: 5,913 wells (b12 = 415). Test: 1,000. Width median 1700 px, height median ~50k px, max 283k px.
- Image modes: about 10% are binary ('1') and about 8% palette ('P'), so those images carry no colour cue.
- Curves per well: median 4, max 95. 46% of curves have gaps (median gap 62 rows). **0% backtracking: every curve is y-monotone.** 45% have spike or wrap jumps.
- 9 GT curves exceed the 2,000,000 px submission limit (longest 7.8M px), so long curves must be split.
- Scored windows per well: mean 39. Curves per window: median 3, p90 11.
- Crossings: 69% of wells. Highest in b11, lowest in b12 and b02, so b12 is an easy validation batch.
- Colour: 48% black. A third of curves share a hue with another curve in the same well. Only about 2.5% are dashed.
- Masks: line width about 2.2 px. In some wells the mask extends outside the zone (up to 100% of its pixels).
- **Metric sensitivity (b12, 150 wells):**
  - Shift tolerance: shifts up to ±3 px are free; 4 px gives 0.96, 5 px gives 0.58.
  - **Fragmentation is catastrophic:** cut every 200 rows 0.02, every 800 rows 0.45 (0.32 if the cuts fall inside windows), every 1600 rows 0.92.
  - **Merging is milder:** neighbouring curves merged in pairs 0.76; all curves merged into one 0.43.
  - Missed curves: 10% missed 0.93, 50% missed 0.61. Duplicates: 10% duplicated 0.97.
  - Spurious: 5 random lines 0.93. Bridging gaps with straight lines: 0.98.
  - **Conclusion: avoiding fragmentation inside windows matters more than avoiding merges.**

## Speed of the host baseline (E1 profiling run, 2026-11-26)
- The host training step (1.6–1.7 s, batch 64, 2×T4) is GPU-compute bound (GPU util ~99 %/92 %); data loading is under 1 % of it. DataParallel gives 2.1× over one GPU.
- Test inference: GPU predict (6.6–25.6 s per well) is larger than the CPU skeleton+link (4.3–18.3 s); decode is negligible.
- Likely cause: autocast in bfloat16 on T4, which has no native bf16 (`torch.cuda.is_bf16_supported()` is True through emulation). Fixed in E1 v2 `[E1v2-speed]` (float16 on GPUs below compute capability 8); to be confirmed by the smoke run.
- Smoke run confirmed float16 is active; it gave about 1.6× (epoch 807 s → ~480 s), not the ~10× hoped for, so bf16 was one cause, not the only one.

## Memory of the fresh-wells-per-epoch training (E1 v2, 2026-11-26)
- Keeping the crops of the current epoch and the prefetched next epoch in RAM costs ~16.8 GB (2 × 32,000 crops of 256 × 256 × 4 B). The first full v2 run died in epoch 11 with no Python error, most likely out of RAM (the smoke run had already peaked at 27.6 of 33.7 GB).
- Fix `[E1v2-mem]`: crops in disk-backed memmap files (page cache, reclaimable), checkpoint after every epoch, RAM printed per epoch.

## Full run full_11h50 (2026-11-27): OOM at epoch 44/47
- 47 epochs planned, mode-weighted (epoch-1 mix colour 68 % / binary 17 % / palette 14 %; test 62/19/18), zone-centred crops, 5,303 of 5,498 wells seen. Prefetch wait 0–1 s; epoch ~520–600 s.
- psutil RAM used grew ~0.47 GB per epoch from epoch 1 (4.3 → 23.8 GB at epoch 43). Died in epoch 44 after 6.9 h: "Your notebook tried to allocate more memory than is available" (shown only in the web Logs tab). The cgroup limit counts memmap page cache and long-lived Pool workers; psutil still showed 9.4 GB available.
- Likely leak: long-lived Pool workers opening huge TIFFs. Fix (in E4): `maxtasksperchild`, cgroup RAM log, `posix_fadvise(DONTNEED)`.
- Every-epoch checkpoints saved the work: epoch 43 is usable (b12 0.4838 with host linking). Checkpoints uploaded as private dataset `foysalemonshanto/rogii2-e1-checkpoints`.

## E2 / E3 / E4 (2026-11-28 to 11-30)
- E2 (CPU, ep43): see above. 7.76 h, of which the probability maps took 23,805 s. Maps were not saved.
- E3 (CPU, ep43, maps recomputed for 30 b12 + 20 b11): E3 0.5945 (b12 0.6273, b11 0.5454) vs host E2-tuned 0.5597; decode 11 s/well vs host 31 s. Synthetic test 0.900 vs 0.469 (README).
- E4 smoke (100 wells × 3 epochs): timm EfficientNetV2-S under DataParallel + fp16 crashed with "CUDA error: misaligned address"; fixed by contiguous inputs + `cudnn.benchmark=False`. Val 0.4612 on 5 wells; cgroup RAM 18–22 GB, flat over 3 epochs (too short to be sure).

## Process and Kaggle lessons (2026-11-30)
- Estimate runtimes only from real logs (the host baseline is 6.5 h, not "~1 h").
- Project RAM to the last epoch plus the test phase; any monotonic growth is a blocker.
- The Kaggle API gives no output or log while RUNNING; kagglesdk `get_kernel_session_logs_stream` (SSE) gives a live log. Errored kernel output cannot be used as `kernel_sources`: upload it as a dataset. `kaggle datasets create -p` needs a relative path on Windows.
- Always save probability maps from GPU inference runs; CPU maps cost ~3–4 min per well.
- A smoke submission with TEST_LIMIT (3 wells) must never be submitted.
- Full lessons in Bengali: `Write-up/ROGII2_consolidated_research.html` §10.

## E5: final decoder (2026-12-01, E6 S0a maps, 90 wells, DEV/CONFIRM)
- **Final decoder = E3 + MIN_TRACK 1200, ACCEPT 12, DX_BASE 90**: DEV 0.6572 / CONFIRM 0.5522 / all 0.6047 vs E3 default 0.5812 / 0.4597 / 0.5204 (+0.076 / +0.093). Gain = fewer spurious (−0.9/window) and fewer missed (−0.18). DX_BASE 60–90 is a plateau.
- ROGII-1 decoder tricks did not transfer: robust emission, stiffer prior, two-witness, temperature, ink/width all ≈ 0 or negative. Probability-level TTA (flip, binary, mask) gave no reliable gain.
- Window oracle (best of 70 variants per window): 0.679. So decoder tuning alone is nearly exhausted.

## E6: training screens (2026-12-01, 11 GPU runs, 10.5 GPU h)
200 wells × 6 epochs on E4b (EfficientNetV2-S U-Net), final decoder, 85 common wells. Baseline mean(S0a, S0b): DEV 0.6528, CONFIRM 0.5429. **Seed noise: DEV 0.016, CONFIRM 0.018.**

| run | change | ΔDEV | ΔCONFIRM | Δmedian |
|---|---|---|---|---|
| S1 | parallel decoy | +0.010 | +0.025 | −0.001 |
| S1b | S1, seed 1 | −0.009 | +0.012 | −0.001 |
| S2 | hard-well oversampling | −0.016 | −0.004 | −0.032 |
| S3 | row blanking | −0.005 | +0.005 | +0.005 |
| S4 | tall crops 512×256 | +0.001 | +0.001 | −0.018 |
| S5 | thin 1-px GT | +0.006 | +0.004 | +0.008 |
| S6 | crossing-weighted BCE | −0.006 | +0.002 | −0.018 |
| S7 | photometric aug + robust norm | +0.003 | +0.015 | −0.006 |
| S8 | zero-init head + grad clip | −0.001 | +0.011 | +0.005 |

- **Conclusion: every effect is within seed noise; nothing passes the strict rule.** S1 (CONFIRM positive with both seeds), S5 (positive on every metric) and S7 (CONFIRM +0.015) were kept for the full run. S2, S3, S4, S6 rejected.
- cgroup RAM rose in every run (+0.3 to +1.1 GB/epoch) → blocker for long runs (fixed in E7).

## E7: full run S1+S5+S7 with the RAM leak fixed (2026-12-01)
- **RAM leak cause:** not Python objects (tracemalloc flat) but native heap: glibc malloc retention/fragmentation. Big per-step numpy buffers fell under a raised dynamic mmap threshold, `nn.DataParallel` spawned 2 new threads per step (many arenas), long-lived Pool workers kept heaps of huge decoded TIFFs. Same leak killed E1 at epoch 44.
- **Fix `[E7-mem]`:** `mallopt` (M_MMAP_THRESHOLD 1 MB, M_ARENA_MAX 2, M_TRIM_THRESHOLD 1 MB) + `MALLOC_ARENA_MAX=2`; `malloc_trim` every epoch (main) and every well (workers); DataParallel replicas on 2 persistent threads (`DPPool`); workers recycled every 20 tasks with `gc.freeze()` before fork; per-epoch memory line.
- **Run:** 500 wells/epoch × 26 epochs, all b01–b11. Total 7.55 h (train 4.15 h, val 0.35 h, test 3.04 h), **RAM slope −0.01 GB/epoch (flat)**, cgroup 23.3 GB at end, 0 failed wells.
- **Score: local 0.646 (90 wells, final decoder) → public LB 0.6463.** Local ≈ LB for the decoder pipeline.

## E8: representation ceilings on GT input (2026-12-01, CPU, 90 wells)
| input | all | >8-curve windows |
|---|---|---|
| GT mask, E3 default decoder | 0.772 | 0.446 |
| GT mask, final decoder | **0.811** | 0.486 |
| thin 1-px GT, final decoder | **0.851** | 0.588 |
| thin GT + true slope + crossing cut (C2 ceiling) | 0.814 | 0.445 |
| geometric per-curve tracer, GT seeds (C1 stand-in) | 0.485 | 0.475 |
| S0a maps, final decoder (reference) | 0.605 | 0.416 |

- Thin target is +0.040 over the mask ceiling, mostly in dense windows; below the 0.88 bar for an S5-only full run.
- **C2 (direction/crossing head) rejected:** +0.003 over the mask ceiling.
- **C1 (learned per-curve tracer) undecided:** the hand-set geometric stand-in scores only 0.67 even on 1-curve windows, so it fails on real curve shape, not identity. Needs a learned tracer to test. Tracer robust to ±3 px guide shifts and 5 % swaps.
- Dense (>8 curves) windows stay at 0.45–0.59 in every linking variant: identity in dense tracks is the open problem.

## E9: teammate colour_rows + LightGBM curve filter on E7 maps (2026-12-02/03, CPU)
| config | local (90 wells) | DEV | CONF | Public LB |
|---|---|---|---|---|
| E7 final decoder (baseline) | 0.646 | 0.703 | 0.590 | 0.6463 |
| colour_rows, unfiltered | 0.689 | 0.735 | 0.642 | — |
| **A1** colour_rows + teammate c5 filter, keep 0.15 | 0.741 | 0.774 | 0.707 | 0.6830 |
| **B** colour_rows + filter retrained on our wells, keep 0.15 | 0.732 | 0.768 | 0.697 | **0.6942 (best)** |
| filtering our own decoder's curves (C1/C2) | 0.645–0.649 | | | — |
| union FIN ∪ CR + filter (D) | 0.681 | | | — |

- colour_rows splits touching curves by ink better than our Viterbi linking (missed 1.30 vs 1.54). The filter is the main gain: spurious 2.55 → 0.88.
- **On the LB, B beats A1** although A1 was higher locally: a filter must be trained on our own maps. A1's local score was likely inflated (possible b12 overlap with the teammate's training wells).
- **Filter local overestimates LB by ~0.04–0.06** (A1 −0.058, B −0.038), unlike the decoder (E7 local ≈ LB).
- **Test v1 deadlock:** the parent trained LightGBM (OpenMP thread pool) and then forked Pool workers, which hung in `predict`. v2: filter trained in a subprocess, 900 s per-well cap with decoder fallback, per-well `partial.jsonl`. 5 shards × 200 wells, 0.43–0.59 h each, 0 failures.

## E10: per-window selector FIN vs CR+B (2026-12-03/05, CPU)
LightGBM regressor of S_FIN − S_CRB per 1600-row window on label-free features (map probability, filter-B probability, counts, agreement, mode), cross-fit DEV ↔ CONFIRM; FIN in windows with pred > margin, CR+B elsewhere.

| policy | all (90) | DEV | CONF | LB |
|---|---|---|---|---|
| CRB (= E9-B) | 0.7323 | 0.7676 | 0.6970 | 0.6942 |
| sel_win m0.0 | 0.7487 | 0.7909 | 0.7065 | — |
| **sel_win m0.05** | 0.7460 | 0.7852 | 0.7068 | **0.7221** |
| oracle_window | 0.7660 | | | — |

- Leakage check: cross-fit, no GT feature, windows outside GT unscored by the metric. Paired bootstrap m0.05: CONF +0.0099, P(gain>0) 1.00, 14 wells up / 0 down. One well (edef9196) gives +0.33; without it the gain is +0.013.
- Gain largest on binary (+0.09, n 8) and palette (+0.03) scans.
- **LB gain +0.028 is twice the local gain.** Test kernels (5 shards, 0.5–0.6 h) re-ran E9-B exactly (shard_B identical to the E9-B submission) to get filter probabilities: save intermediate values next time.
- fit2 hung 12 h in a Pool after child-process LightGBM; adapt hung at well 58/90; miss died at start (likely OOM). Pool deadlock not solved by the child-process rule alone.

## Leaderboard history
| Date | Submission | Local | Public LB |
|---|---|---|---|
| 2026-11-21 | Host baseline | 0.4323 (b12) | 0.4161 |
| 2026-12-03 | E7 full run + final decoder | 0.646 | 0.6463 |
| 2026-12-03 | E9 A1 (teammate c5 filter) | 0.741 | 0.6830 |
| 2026-12-03 | E9 B (filter retrained on our wells) | 0.732 | 0.6942 |
| 2026-12-05 | E10 sel_win m0.05 on E9-B | 0.746 | 0.7221 |
| 2026-12-06 | E14 mix: E7-CRB + E11-FIN selector (Foysal) | 0.7555 | **0.7355** |
| 2026-12-13 | E22 K3E: FIN/CRE/CRR selector thr 0 | 0.7552 (CONF 0.7214) | 0.7348 |
| 2026-12-13 | E22 K3: FIN/CR/CRR selector thr 0 | 0.7519 (DEV 0.7890, CONF 0.7147) | 0.7334 |
| 2026-12-13 | E22 K4: FIN/CR/CRR/CRE selector thr 0 | 0.7536 | 0.7318 |
| 2026-12-13 | E22 CRE0: FIN/CRE selector thr 0 | 0.7566 (DEV 0.7951, CONF 0.7182) | 0.7304 |
| 2026-12-13 | E22 CRE: FIN/CRE selector m0.05 | 0.7504 (DEV 0.7879, CONF 0.7130) | 0.7224 |

## Lessons (E5–E9, 2026-12-03)
- Save probability maps from every GPU run (val and test): E8, E9 and the E6 re-scoring were only possible because of them.
- Print a progress line per well/epoch in long kernels; it is the only way to see a hang.
- **Never fork after OpenMP** (LightGBM, torch threads) in the parent: train in a subprocess or before any thread pool starts.
- A learned filter must be trained on the same maps/pipeline it filters.
- Local ≈ LB for decoder changes; filter gains are overestimated locally by ~0.04–0.06.
- Native-heap leaks need allocator control (mallopt/malloc_trim) and no per-step thread creation; tracemalloc alone won't show them.
- 6-epoch screens on 200 wells have seed noise (~0.016) as large as most training effects: run two seeds before believing a screen.

## E19 phase 1 CPU checks (2026-12-07, split_v1 DEV/CONFIRM, no model)
- **Training-label round-trip ceiling:** DEV 0.9937, CONFIRM 0.9934. Label error: mean 0.26 px; more than 2 px on 1.1–1.4 % of rows.
- **GT against the mask ink:** bias 0 px; 90–95 % of rows within 1 px.
- **Donor augmentation:** label-safe. Black GridDropout affects about 0.5 % of label pixels overall.
- **Close curves:** another curve within 3 px on 33–37 % of colour curve-rows (pal 14 %, bin 7–12 %). This is where the old map + linking path loses: its ceiling is 0.851 (E8).

## E19 full run + E20/E21 inference path (2026-12-08, no LB yet)
- **E19 v2** (hard stop inside the epoch at 11.75 h): epoch 16 unguided within-2px RAW 0.732 / EMA 0.732; bin weakest 0.615. Gain slows from about epoch 12; epochs take 495–524 s (crop prefetch waits). v1 cancelled: the guard only acted between epochs.
- **E20 v3** cancelled (no time guard, results saved only at the end; short segments n < 30 crashed). v4 = 4 kernels with a guard at 11.3 h and partial saves.
- **E21 local oracle** (12 real wells, GT guides + GT heatmap): top5 0.9861 → 0.9900 with adaptive crop rows for steep curves; top5_cut 1.0000 (real null gaps kept).
- **Rule gap found and fixed:** the guide decoder setting `E6_FINAL` was tuned on E7-era maps and on DEV (E5). Decoder and readout are now chosen on SEL only (`rogii2-e21-sel`: 40 E3 configs + 21 readouts); DEV/CONFIRM are measured once in `rogii2-e21-infer`.
- **CPU smoke:** whole path ran, no error. A CPU ink map takes 1,467 s/well, so the GPU is needed.

- **E20 v4 (304 wells):** gate PASS (S0 0.998–0.999). top5 is best in S2–S4 on both splits (S4: 0.885 / 0.883 vs argmax 0.874 / 0.872); dp_l1 is worst (0.69–0.76).


### E19 v2 final (2026-12-08)
- COMPLETE; time guard stopped training at epoch 78/200 (11.57 h, ~515 s/epoch). Cosine LR had reached ~5e-9, so stopping early cost little.
- Final validation (TRAIN-only model, val = held-out crops): EMA unguided within-2px 0.779, within-4px 0.876. Guided within-2px: colour 0.949, bin 0.937, pal 0.954. Unguided bin is weakest (0.646).
- Gain from epoch 55 to 78 was small (+0.004 w2): the run has plateaued.
- RAM flat (cgroup 28–31 GB, anon 7–13 GB). Weights: best.pth (ep 77), best_ema.pth, best_w2_ema.pth.
- Curve-PQ on DEV/CONFIRM is not measured yet: that is E21 (SEL choice, then infer).

### E21 SEL dry-run + tracer diagnosis (2026-12-09)
- GPU dry-run `rogii2-e21-sel-dry` (3 SEL wells, best_w2_ema): E3 baseline on E19 aux map **0.897** (E3 default 0.607); tracer best 0.871 (−0.026). Timing: map ~15 s/well, 40-config decode ~80 s/well (CPU pool, overlapped), tracer ~47 s/well (×2 with GT guides).
- Local CPU diagnosis on 013504bb (real weights): **GT guides → tracer 1.000** (1 wrong row of 36k; errors flat over crop offset) = no crop / offset bug. E3 guides → 0.9415, spurious 0.17. Cause: E3 also finds a line at x≈495 outside the zone (x ≤ 305), which the metric ignores; the tracer (a) filled guide null gaps and (b) wandered from these guides into the zone.
- Fixes: `[E21-gap]` keep the guide's null gaps (0.9415 → 0.9849); `[E21-dev]` drop tracer points > D px from the guide (D 8/16/32 all → **0.9994** = baseline). D is a guess grid, chosen on SEL (84 readouts).

### E21 SEL full run v1 (2026-12-09, `rogii2-e21-sel`, best_w2_ema)
- A) E3 guide decoder on 200 SEL wells (E19 aux map): best MIN_TRACK 800 / ACCEPT 12 / DX_BASE 90 **0.6145**; E3 default 0.5200; old E6_FINAL 0.6135. The 3-well dry-run (0.897) was not representative.
- Decode of 40 configs took ~6.6 h (planning error: estimate 1.5–2 h from 3 wells). MIN_TRACK only filters at the end (e3_decoder.py:241), so 40 decodes could have been 10. Tracer phase reached only **19 wells**.
- B) on 19 wells: tracer best (top5~32) 0.6208 vs baseline 0.6213 (**−0.0005**). Tracer on **GT guides 0.9970** (top5 / argmax), 0.9648 (top5@0.08).
- **Conclusion: the E19 tracer is near the ceiling when the guide is right; the E3 guide decoder costs +0.38.** Guide/curve finding is the bottleneck, not the tracer. (19 wells: direction is clear, size not exact.)

## E22: embedding + multi-source window selector on E7 maps (2026-12-13, CPU, old path, user OK)
- Sources per 1600-row window: FIN (E7), CR, CRR (prob ridge), CRE (colour_rows + E15 embedding, emb_w 40 / veto 1.0 / r 2).
  One LightGBM selector per source; the k-way rule picks the lowest predicted S_FIN − S_source, FIN if > thr.
- 5 LB submissions. Best K3E **0.7348**; none beats 0.7355 (E14 mix).
- **Threshold 0 (more FIN windows) gives the LB gain, the embedding almost none:**
  - CRE m0.05 0.7224 → CRE0 0.7304 (+0.008);
  - K3 0.7334 → K3E 0.7348 (+0.0014).
- Val ranked CRE0 first (0.7566); LB ranked it 4th. Local − LB = 0.016–0.028.
- Details: `Experiments/Experiment 22 - Embedding + multi-source selector on E7 (CPU)/README.md`.

## E23: public 0.8545 baseline and residual editing (2026-12-16 to 12-17)
- Public baseline (MatveyVarfolomeev) reproduced bit for bit and submitted unchanged: **LB 0.8545** (before: 0.7355). On 32 b12 wells: 0.8663.
- Oracles on the 32 wells: candidate fusion +0.0428 (public candidates) and +0.0605 (plus ours); guided tracer +0.0009; crossing repair +0.0013.
- **Trained residual editor (LightGBM, 177 wells): -0.0028 on the 32 wells, gate failed, not submitted.** Best OOF setting on training wells: -0.0003.
- Lesson: a large oracle gain did not mean a learnable gain. Curve and map statistics separate helpful from harmful edits too weakly (AUC about 0.7).
- Details: `Experiments/Experiment 23 - Public 0.8545 baseline and residual editing/README.md`.
- **E23 Phase 5 (2026-12-19): image-conditioned edit ranker (EfficientNet-B0, 8 channels, 177 wells): out-of-fold +0.00006, nested -0.0021; stopped before dev32.**
  AUC "edit helps" 0.58 to 0.64, below the table-only LightGBM (0.70 to 0.73). Each fold trained only 11 min (step-count bug). Joint dev32 oracle: +0.0575.
  Rerun with full 30-min folds: AUC 0.64 to 0.67, every policy negative on training wells, nested -0.0008. Image path closed (GPU ~82 of 120 min).
- **E23 Phase 6 (2026-12-19): 5 LB probes, the 0.8545 file plus LightGBM-editor edits: 0.8546 to 0.8549 (best p1, ALL edits tau .08 on binary/palette images, 71 wells).**
  All slightly positive; dev32 had called p5 -0.0028 (LB +0.0002), so 32 wells cannot resolve +-0.001. No CONFIRM split exists for this path (dev32 only).
- **E23 Phase 6, 12-20: policies split by image mode. Best s3 = 0.8555** (ADD .05 + REPLACE .02 on binary/palette, REPLACE .02 on colour; 524 wells).
  The gain sits in binary/palette images (376 of 1,000 test wells vs 30 of 177 training wells); the OOF gain scaled by that share predicted the LB gain (+0.0008).
  Colour DELETE+REPLACE -0.0002 on the LB. s2 0.8553, s4 0.8553, s5 0.8554, s1 0.8549.

