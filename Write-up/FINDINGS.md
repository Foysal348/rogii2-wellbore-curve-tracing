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

## What worked / what didn't
_none yet_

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
