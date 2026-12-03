# Experiment 9: teammate colour_rows + LightGBM curve filter on the E7 maps (CPU)

**Status:** steps A0, A1, B, C, D done (2026-12-02).
- 4 CPU kernels: `rogii2-e9-cand-k1..k3` (30 wells each, no failed wells) and `rogii2-e9-fit`.
- Nothing submitted, no test kernel built, no GPU.
- Plan: `PLAN.md`.

## Setup
- **Wells and maps.**
  - The 90 E5 val wells (60 b12 + 30 b11), with the E5 DEV/CONFIRM split.
  - Maps: E7 `val_prob` (kernel source `foysalemonshanto/rogii2-e7-full`).
  - Scoring: official metric window by window (`windows()` from E8 `ceil_src.py`).
- **Ported code** (copied verbatim from `Resources/teammate_repo`):
  - `src/colour_rows.py` and `src/curve_feats.py`.
  - Labels: `work/crows_filter.py` `build()` L27-44.
  - LightGBM parameters: `crows_filter.py` L81-84 (300 rounds).
  - The c5 filter model. It was taken out of the zlib/base64 literal in `kaggle/kernel_rogii2-crows-variants/run.py` by parsing it with `ast`, without running the file. Saved as `filter_c5.txt`.
  - c5 kwargs `merge_px 10, merge_px_far 5`, mask threshold 0.4: the "c5_k20" variant in that same file.
- **One change to their labelling.** The competition masks are binary, so their dominant-label step has no curve ids to work with. Instead, each GT polyline is drawn with value index+1 and dilated by 3 px (`gt_labels` in `e9_cand_src.py`).
- **Candidate sets** (per well, in `e9_cand_src.py`):
  - **CR:** colour_rows.
  - **FIN:** our final decoder (E5 = E3 + MIN_TRACK 1200, ACCEPT 12, DX_BASE 90; `e5_decoder.py` copied unchanged).
  - **LOOSE:** our decoder with MIN_TRACK 400.
  - **UNI:** FIN + CR together, with features recomputed on the union plus a source feature.
- **Retrained filters** (B / C1 / C2 / D): cross-fit, trained on DEV → scored on CONFIRM and the reverse.
- **Local test:** both notebooks were run end to end on the E6 fake input, with fake val_prob built from blurred masks (`D:/DevCache/e9_local`).

## Results (90 wells; baseline FIN_raw = E7 final decoder, reproduced at 0.6464)
| config | keep | all | DEV | CONF | missed | spurious |
|---|---|---|---|---|---|---|
| FIN_raw (baseline) | - | 0.646 | 0.703 | 0.590 | 1.54 | 1.77 |
| A0 = CR_raw | - | 0.689 | 0.735 | 0.642 | 1.30 | 2.55 |
| **A1 = CR + their c5 filter** | **0.15** | **0.741** | 0.774 | 0.707 | 1.56 | 0.88 |
| A1 | 0.20 (their LB setting) | 0.736 | 0.774 | 0.699 | 1.63 | 0.80 |
| A1 | 0.10 / 0.25 / 0.30 | 0.738 / 0.728 / 0.720 | | | | |
| B = CR + retrained filter | 0.15 | 0.732 | 0.768 | 0.697 | 1.61 | 0.96 |
| B | 0.20 | 0.730 | 0.766 | 0.694 | 1.69 | 0.82 |
| C1 = FIN + filter | 0.10 | 0.645 | 0.694 | 0.597 | 1.69 | 1.48 |
| C2 = LOOSE + filter | 0.10 | 0.649 | 0.698 | 0.600 | 1.60 | 1.60 |
| D = FIN ∪ CR + filter | 0.30 | 0.681 | 0.718 | 0.644 | 1.86 | 1.17 |
| CR oracle filter | - | 0.753 | 0.788 | 0.718 | 1.65 | 0.62 |
| UNI oracle filter | - | 0.714 | | | | |

By part:

| config | b11 | b12 |
|---|---|---|
| FIN | 0.656 | 0.641 |
| CR_raw | 0.700 | 0.683 |
| A1 keep 0.15 | 0.732 | 0.745 |
| B keep 0.15 | 0.724 | 0.736 |

Full tables: `Experiment Results/fit/results.csv`, `per_well.csv`, `importance.csv`. Candidate logs: `Experiment Results/cand-k*/`.

## Reading
- **colour_rows wins on its own.** Unfiltered on our maps it is already +0.042 over our decoder: missed 1.30 vs 1.54. Splitting by ink grouping touching curves beats our Viterbi linking.
- **The filter is the main gain.** It cuts spurious from 2.55 to 0.8-0.9. A1 reaches 0.741, which is +0.094 over the baseline, and it beats the baseline on both DEV (+0.071) and CONF (+0.118).
  - That is within 0.012 of the oracle filter (0.753).
- **Their filter transfers to our maps without retraining.** Retraining on our 45 + 45 wells (B) is slightly worse (−0.008), most likely because of the smaller training set.
- **Possible leak in A1.** Their filter was trained on b12 wells that may include some of our 60 b12 val wells. But on b11 wells they never used, A1 is still +0.076 over FIN (0.732 vs 0.656). B, which has no leak, also gives +0.086.
- **Filtering our own curves does not help** (C1/C2 about 0.645-0.649). The decoder's chains are already length-gated, and our "oracle" labels penalize its curves, which cross windows.
- **The union (D) is worse than CR alone.** Duplicates across the two sources flood the filter: UNI raw has 6.5 spurious, and even the union oracle reaches only 0.714.

## Decision (rule: all ≥ 0.656 and no loss on DEV or CONF)
- **A1 passes:** 0.741 overall, with DEV and CONF both up.
- **B passes** as a leak-free fallback: 0.732.
- **C1, C2 and D fail.**
- **E is skipped:** D failed, but CR + filter already makes an E3/CR hybrid pointless.

**Recommended test config:** colour_rows (c5 kwargs, threshold 0.4) on the E7 `test_prob` maps, with the c5 filter at keep 0.15. Keep 0.2 is within noise (0.736). The test kernel is not built yet; per the brief, it waits for approval.

Expected LB: their local-to-LB gap was about −0.04, which gives roughly 0.70 on top of their 0.647. This is an estimate, not a measurement.

## Test run (2026-12-03): `rogii2-e9-test2-k1..k5` (CPU, 200 wells each)
- **Inputs:** E7 `test_prob` maps (kernel source `rogii2-e7-full`) and the cand pickles (for filter B).
- **Pipeline:** colour_rows c5 at mask threshold 0.4, keep 0.15.
  - **A1:** the teammate's c5 filter, unchanged.
  - **B:** filter retrained on all 90 of our wells (7,366 curves, 24.7 % positive).
- **v1 (`rogii2-e9-test-k*`) hung and was cancelled.**
  - Cause: the parent process trained LightGBM (OpenMP thread pool), then forked the Pool workers, which deadlocked in `predict`.
  - v2 fixes:
    - filter B is trained in a subprocess;
    - each well is capped at 900 s for colour_rows, falling back to our final decoder;
    - per-well results are written to `partial.jsonl` as they finish.
- **Runtime:** 0.43-0.59 h per shard, run in parallel. Mean 36 s/well, max 502 s.
  - 0 failures, 0 timeouts, so no well used the fallback.
- **Merged:** `Experiment Results/test2/submission_A1.csv.zip` (129 MB) and `submission_B.csv.zip` (152 MB).
  - Columns `id,curves`; 1000 unique ids, identical to the E7 submission's id set.
  - Every cell parses with `metric._parse_curves`.
  - Mean curves per well: A1 23.6 (1 well empty), B 28.1.
- **Not submitted.**
