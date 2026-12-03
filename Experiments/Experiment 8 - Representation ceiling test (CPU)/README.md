# Experiment 8 — Representation ceiling test (CPU)

**Status:** done (2026-12-01). 3 CPU kernels `rogii2-e8-ceil-k1..k3` (30 wells each, all 90 wells scored, no failures). Nothing submitted, no GPU.
Plan: `Write-up/PATH_TO_095.md` §3 (cheap first test, T0–T4). Full tables: `Experiment Results/analysis.txt`, `summary.csv`.

## Setup
- Wells: the 90 E5 val wells (60 b12 + 30 b11, `sample(random_state=0)`), with the E5 DEV/CONFIRM split (`ceil_src.py` uses the `sample_wells` code from `p2_eval_src.py` unchanged).
- Final decoder = E3 + MIN_TRACK 1200, ACCEPT 12, DX_BASE 90 (`e5_decoder.py`, copied unchanged). Official metric window by window, cross-checked against `metric.score_per_well`.
- Configs:
  - **T0-e3**: GT mask PNG with the E3 default decoder. This is the E5 reference and reproduces **0.772** exactly.
  - **T0**: GT mask with the final decoder.
  - **T0b**: thin 1-px GT (`gt_rows`/`thin_mask` copied from E6 S5).
  - **T1**: thin GT + true slope (±8 rows) + a "touching" cut map, decoded by `e8_decoder.py`. This is `e5_decoder` plus `SLOPE_MAP` (chain end slopes from the GT) and `CUT_MAP` (runs built with crossing pixels removed).
    - Cut is 2 px / ±3. The plan's 4 px / ±4 is run as **T1-4px**; on synthetic wells 4 px was worse (0.977 vs 0.997).
  - **T2**: per-curve tracer from GT seeds (each GT curve's x and slope at its first row in each 1,600-row window).
  - **T3**: the same tracer, seeded from the final-decoder chains on the S0a `val_prob` maps (kernel source `rogii2-e6-s0a`).
  - **T4**: T2 with every guide shifted ±3 px and 5 % of guides swapped to the nearest other curve.
  - **S0a**: final decoder on the S0a maps (reference 0.605, reproduced).
- Tracer stand-in (`e8_ceil.trace`):
  - It uses the forward-DP recursion of tatamikenn `dp_expected_level` (`gr2tvt_model.py` L747-785), with the state extended to (x, slope bin): ±24 px band, slope ±4 at 0.1 steps.
  - The learned moves are replaced by a hand-set prior: slope change σ 0.05 px/row², plus a 2 % floor on any slope.
  - Emission: 1 where a thin pixel lies within ±1 px, otherwise 0.02.
  - Read-out is the mode, not the mean (plan rev. 2).
  - Decoding loop: stop after 600 unsupported rows; sequential suppression of traced pixels; skip a seed within 3 px of an existing trace; dedup (< 4 px on 80 % of rows); one lane per trace slot, with a null between windows.
- Local test: the built notebooks were run end to end on a fake input with the Kaggle layout (synthetic wells, `Experiment Notebooks/Claude Notebooks/e8_synthetic_test.py`). Real train data is never stored locally.

## Results (90 wells; well mean = official; buckets = window mean by number of GT curves in the window)
| config | all | DEV | CONF | 1 | 2 | 3-4 | 5-8 | >8 | >4 | missed | spurious |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T0-e3 | 0.772 | 0.791 | 0.753 | 0.966 | 0.939 | 0.878 | 0.706 | 0.446 | 0.548 | 1.49 | 1.10 |
| T0 | 0.811 | 0.840 | 0.782 | 0.973 | 0.961 | 0.923 | 0.781 | 0.486 | 0.602 | 1.33 | 0.62 |
| **T0b** | **0.851** | 0.870 | 0.832 | 0.981 | 0.970 | 0.939 | 0.823 | **0.588** | 0.680 | 0.84 | 0.59 |
| T1 | 0.814 | 0.841 | 0.787 | 0.988 | 0.956 | 0.929 | 0.797 | 0.445 | 0.583 | 1.42 | 0.59 |
| T1-4px | 0.803 | 0.831 | 0.775 | 0.988 | 0.955 | 0.917 | 0.748 | 0.432 | 0.557 | 1.61 | 0.40 |
| T2 | 0.485 | 0.544 | 0.426 | 0.667 | 0.593 | 0.662 | 0.572 | 0.475 | 0.513 | 2.09 | 1.09 |
| T3 | 0.452 | 0.514 | 0.389 | 0.655 | 0.587 | 0.598 | 0.531 | 0.429 | 0.469 | 2.20 | 1.93 |
| T4 | 0.481 | 0.537 | 0.424 | 0.668 | 0.579 | 0.653 | 0.564 | 0.474 | 0.509 | 2.11 | 1.10 |
| S0a | 0.605 | 0.657 | 0.552 | 0.802 | 0.846 | 0.636 | 0.574 | 0.416 | 0.478 | 1.76 | 1.84 |

Paired deltas (same 90 wells): T0 − T0-e3 +0.039; T0b − T0 +0.040; T1 − T0 +0.003 (T1-4px −0.008); T1 − T0b −0.037; T3 − T2 −0.034; T4 − T2 −0.005.

## Go / no-go (plan thresholds)
- **T0b ≥ 0.88 → S5 full run first: NO** (0.851). Still, a thin target alone is +0.040 over the mask ceiling. Most of that gain is in >8-curve windows (0.486 → 0.588, missed 5.8 → 3.5).
- **T1 − T0 ≥ +0.05 → C2: NO** (+0.003). True slope plus a crossing cut does not beat the thin map: it is −0.037 vs T0b, and worse in >8 windows. A direction/crossing head is not worth GPU.
- **T2 ≥ 0.90 dense or ≥ 0.92 overall → C1: NO, but not conclusive.** T2 = 0.485 overall and 0.513 on >4. It scores only **0.67 on 1-curve windows**, where identity plays no role. So the geometric stand-in fails on real curves (jagged logs, large jumps, wrap-arounds), not on identity. T2 is a weak lower bound and does not reject C1. It does show that geometry-only tracing (hand-set slope prior) is far below linking.
- **T3 vs T2:** −0.034. Real seeds cost a little; spurious seeds roughly double the spurious count (11.5k of 29.8k seeds were traced to < 50 supported rows).
- **T4 vs T2:** −0.005. The rollout is robust to ±3 px shifts and 5 % swaps at this tracer quality.

## Key lessons
- The decoder ceiling on GT input is 0.811 (mask) and 0.851 (thin) with the final decoder, not 0.772.
- The >8-curve windows stay at 0.45–0.59 in every linking variant. Identity in dense tracks remains the open problem.
- A hand-set geometric tracer cannot stand in for a learned one. To test C1 cheaply, a learned tracer (or one with a stronger emission) is needed.

## Files
`Experiment Notebooks/Claude Notebooks/`: `ceil_src.py` (kernel source), `build_nb.py`, `e8_ceil.py`, `e8_decoder.py`, `e5_decoder.py`, `e8_synthetic_test.py`, `e8_analyze.py`. Results: `Experiment Results/k1..k3/` (per_well, windows with gt_n, trace_stats, logs).
