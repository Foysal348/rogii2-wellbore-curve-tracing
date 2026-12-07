# Experiment 19 - Conditioned per-curve tracer (GPU)

Why: the E8 ceiling of the ink-map + linking path is 0.851; the E17 per-curve output ceiling is 0.98 (realistic 0.896).

## v2 (current): heatmap tracer, `build_e19.py`
- Model + loop: E16 notebook = E11 (ECG 3rd place ConvNeXtV2-tiny Coord-U-Net, stride-1 pixel head) + E13 test-like renders.
  **Starts from ImageNet** (not E11 best.pth: E11 trained on most split_v1 DEV/CONFIRM wells, which would leak).
- Input (ECG 7th, digi_5ch): 5 ch = RGB + guide of the target curve + max of the other curves; extra stem channels zero-init.
- Output / loss (ECG 5th, ColumnGaussianHeatmapCodec + MaskedColumnCCELoss): per-row Gaussian over x (sigma 2), soft CE; decode = argmax.
  Aux channel (ECG 9th): all curves, BCE pos_weight 10.
- Guide corruption = measured real E11 decoder chains (`rogii2-e19-guide-stats`, below).
- Binary renders: ECG 8th B/W scanner sim (random channel weights, brightness, gamma) before the E13 threshold.
- Validation = `Data split/split_v1.csv` DEV + CONFIRM (302 wells x 4 crops, test mode mix). Metric = rows within 4 px,
  split into **unguided rows** (the real test) and guided rows; per kind (colour / bin / pal) on raw weights, weighted by test shares.

## Guide stats (rogii2-e19-guide-stats v1, CPU, 7 min, 90 E6 val wells E11 never trained on, 687 GT curves)
Per GT curve, its best E11 chain (E5 final decoder) as guide. Row shares: on 45.8 % / swap 13.3 % / off 4.9 % / gap 36.0 %;
9 curves with no chain. dx of on rows: within 1 px 75 %, within 2 px 89 %. Run lengths (median, rows-weighted median):
on 7 / 428, swap 8 / 135, off 2 / 14, gap 141 / 32,203. Others channel: 80 % of rows covered, holes median 3 rows.
Modes: '1' off 11 %, 'P' off 17 %, others covered 70 %. Files: `Experiment Results/guide-stats-v1/`.

## Runs
| run | setup | result |
|---|---|---|
| smoke-v1 (2026-12-07, v1 digi) | ECG 7th regression, 3 epochs, BS 48, 2 x T4 | 520 s/epoch; rows within 4 px 0.036 -> 0.185 (old val). Replaced by v2. |
| smoke-v2 (2026-12-07) | v2 as above, 3 epochs | running |

Local CPU checks (v2): unguided within 4 px 0.03 -> 0.63 in 8 steps from ImageNet; empty label finite; guide has no effect at step 0;
generated guide shares 0.54 / 0.17 / 0.07 / 0.22 (gap lower than whole-well because crops inside long gaps are not traced);
eval-mode drop after 8 steps = BatchNorm running stats (decoder, momentum 0.1), gone after stat refresh.

Full run: `rogii2-e19-train`, time-based ([E19-time]: trains until the 11.7 h guard, LR schedule over time; ~95 epochs at 426 s), only after an explicit OK.
v1 (digi regression) kept in `build_e19_digi_v1.py`.

## Phase 1 CPU checks (2026-12-07, kernels rogii2-e19-p1-a-dev / a-conf / b / c, results in Experiment Results/phase1-*)
- **A, label round-trip ceiling:** training label → polyline → Curve-PQ.
  - DEV 0.9937 and CONFIRM 0.9934 (exact GT gives 1.0).
  - Label x error: mean 0.26 px; more than 2 px on 1.1–1.4 % of rows; 0.6–1.2 % of rows missing.
  - Label is fine; no change.
- **B, GT vs ink (isolated rows):**
  - Against the mask PNG: median offset 0 px; 90–95 % of rows within 1 px.
  - Image-threshold numbers are worse (Otsu artefact, not a label problem).
  - No label shift needed.
- **C, donor augmentation:**
  - No target rows lost; guide equals target after every transform; flips and elastic are safe.
  - Donor GridDropout fills black (`fill_value` is commented out in the donor). 2.6 % of label pixels land in holes when dropout fires (p 0.2), about 0.5 % overall.
  - Kept as donor.
- **D, close curves:** curve-rows with another curve within 3 px:
  - colour 33–37 %;
  - pal 14 %;
  - bin 7–12 %.
  - This is the main difficulty. It supports per-curve conditioning, and higher resolution / a wider decoder as the next B-class run.
