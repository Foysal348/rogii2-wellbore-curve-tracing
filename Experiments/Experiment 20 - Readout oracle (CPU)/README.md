# Experiment 20 — Readout oracle (CPU)

**Status:** running. **Best:** — (no model; PLAN step 1)

## Idea
- PLAN step 1, rule 4: prove the measurement path before the E19 full run.
- Compare the 6 readouts from the earlier competitions on per-curve heatmaps.
- The heatmaps are built from GT, with errors injected on purpose, and scored with the official Curve-PQ.
- No model and no old artefacts. Only split_v1 DEV / CONFIRM GT is used.

## Method
1. **Heatmap per curve and row.** Over a 128-px x window (window start re-drawn every 256 rows, with a ±16 px offset):
   - normal row: Gaussian σ 2 at the true x (+ jitter) plus a uniform floor;
   - swap row: the peak sits on the nearest other curve if it is within 10 px, otherwise ±5–20 px away; the true x keeps a smaller peak;
   - low-confidence row: weak peak (±4 px), mostly uniform;
   - multiplicative noise on every value;
   - row states come in runs (mean 20 rows).
2. **Scenarios:**

   | Scenario | Jitter sd | Swap rows | Low-confidence rows |
   |---|---|---|---|
   | S0 clean | 0 | 0 | 0 |
   | S1 | 1 px | 0 | 0 |
   | S2 | 1 px | 5 % | 10 % |
   | S3 | 2 px | 15 % | 20 % |

   These error levels are guesses, until the real E19 output exists.
3. **Readouts:**

   | # | Readout | Source |
   |---|---|---|
   | 1 | argmax | ECG 5th |
   | 2 | parabolic sub-pixel | ECG 2nd/3rd |
   | 3 | top-5 expectation | ECG 8th |
   | 4 | full softmax centroid | ECG 2nd/14th |
   | 5 | low-confidence → NaN → linear interpolation (gaps ≤ 256 rows) | ECG 8th/27th |
   | 6 | coherent DP: Viterbi with L1 cost λ\|dx\|, exact L1 distance transform, no band | ROGII-1 DP family |

4. **Scoring:**
   - Polylines use stride 1 and approximate_polygon 0.5 (E17), scored with the official metric per window.
   - Reported per scenario × readout, for DEV and CONFIRM, by kind.
   - Also reported: rows within 1 / 2 / 4 px, and close-curve rows (another curve within 3 px).
5. **Kernels:** rogii2-e20-oracle-dev and rogii2-e20-oracle-conf (CPU).

## Gate (PLAN step 1)
- S0 with argmax ≥ 0.95, so the measurement path is proven.
- Every readout runs without error.

## Limitations
- A 128-px window instead of a 512-px crop. The centroid's uniform-floor bias is therefore smaller than in a real crop.
- The error model is synthetic. Step 2 repeats the comparison on real E19 heatmaps.

## Versions and runs
| Version | Change | DEV | CONFIRM |
|---|---|---|---|

## Key lessons
## Next steps
