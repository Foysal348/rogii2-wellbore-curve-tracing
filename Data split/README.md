# Test-like split v1.1 (2026-12-07)

`split_v1.csv` (from `make_split.py`, seed 2026) is the one split for every experiment from E19 on.

| split | wells | colour / '1' / 'P' | use |
|---|---|---|---|
| DEV | 152 | 96 / 28 / 28 | validation, model choice |
| CONFIRM | 152 | 96 / 28 / 28 | second check (gain must hold on both) |
| SEL | 200 | 124 / 40 / 36 | training wells for filter / selector / window choice only |
| TRAIN | 5,409 | 5,013 / 220 / 176 | model training (+ E13 binary / palette renders) |

- Mode mix of DEV / CONFIRM / SEL = test (1,000 images): colour 62.4 %, '1' 19.2 %, 'P' 18.4 %. Real wells, no renders.
- Inside each mode: 4 height bins with test's share (test quartiles of that mode), then curve-density terciles inside each bin.
  Result vs TEST: median height colour 68.5k / 68.0k (test 68.9k), '1' 31.2k / 28.1k (28.0k), 'P' 36.3k / 34.2k (35.9k);
  density (curves per window) DEV 2.0 / 3.0 / 6.05, CONFIRM 2.0 / 3.02 / 6.11, TRAIN 2.0 / 3.0 / 6.65 (25 / 50 / 75 %).
  All 12 batches present (7–21 wells per set). v1 (batch-stratified) had DEV height 52.5k vs test 68.9k and DEV/CONFIRM density 2.28 / 3.62: replaced. Real '1' / 'P' train wells match test size (median W '1' 1888 vs test 1960; 'P' 909 vs 909).
- Source: Advanced EDA output_v3 (`image_sizes.csv`, `windows.csv`).
- Old validation (E6: 60 b12 + 30 b11, ~10 % '1'/'P', easy b12) is retired. Note: E7/E11/E12 trained on most v1 validation wells,
  so their scores on v1 are optimistic; only models trained on split v1 TRAIN give clean v1 numbers.
- LB check: every new submission gets its DEV / CONFIRM score next to the LB in FINDINGS, to measure eval vs LB.
