# ROGII-2 public approaches (checked 2026-11-30)

## Public notebooks
There are **no public ROGII-2 notebooks apart from the host baseline** (`rogii-baseline-unet-2gpu-local.ipynb`; the user checked the Code tab).
The baseline scores 0.4323 local (b12) and about 0.42 public. Its full breakdown is in `baseline_summary.md`. Nobody has published how the 0.90 LB is reached.

## Discussions (Resources/ROGII2_discussions/)
There are only 4 ROGII-2 topics, and none of them says anything about approach or metric tricks:
- 760111 "Strange trace examples": some annotated traces do not follow the plotted lines, and some "jump" between lines. Treat this as label noise.
- 760252: the dataset gets stuck loading when attached in a notebook (UI issue).
- 760908: asks whether the datasets stay available after the competition.
- 761102: asks about prize eligibility for under-18 entrants.
The host has given no hints beyond AGENTS.md: the loss is mostly fragmentation and merging, linking is where the gain is, and junctions and merged curves are open problems.

## Decoding weak points in the baseline (ranked)
1. A connected skeleton component becomes one curve, so curves that cross or touch merge. Fix: split at junctions and re-pair branches by direction, colour and style continuity.
2. Linking is greedy, uses only endpoint dx, gap and *mean* colour, and has no slope extrapolation. Fix: a global assignment (Hungarian or min-cost flow) with direction-aware costs and tuned limits.
3. Chain points are in raster order, not walked along the path, and DP simplification on misordered points makes zig-zags.
4. The zone is ignored at inference, so spurious curves from other tracks and the grid fill the 300-curve cap.
5. Hard threshold 0.15 + skeletonize: spurs, loops and breaks at dots. Use hysteresis thresholds and spur pruning.
6. Hard-crop tiles with no blending and no TTA leave seams that cut curves.
7. MIN_TRACK=100 skeleton px is not tuned against the metric (the metric ignores pieces under 50 px). There is also no splitting of over-long merged tracks.
