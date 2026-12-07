# PUSH_CHECKLIST: rogii2-e20-oracle-conf

- experiment: E20 readout oracle (PLAN step 1), split_v1 CONFIRM 152 wells
- what changes: v3 = window follows the curve row by row (v2 re-centred per 256 rows: steep / wrapping real curves left the 128-px window, clean S0 0.64); v2 = curve-length fix: to_poly splits a part (null) before the metric limit MAX_CURVE_LENGTH 2e6 px (metric.py:131-137; v1 failed "pred: curve 0 is too long" on real b12 wells); split count is reported. Scenarios S0-S4 x 6 readouts, official Curve-PQ
- proven source (file:line): readouts from ECG 5th / 2nd-3rd (postprocess.py:21-35) / 8th (+0.28) / 2nd-14th / 8th-27th, ROGII-1 DP family (TECHNIQUES_MASTER section H); windows() = E17 e17_src.py:28-41; gt_rows = e8_ceil (code-identical to E19)
- measured vs guessed: error levels of S1-S4 and DP lambda 0.5 are guesses (labelled in README); real E19 heatmaps come in step 2
- leakage check: no model, no old artefacts; DEV/CONFIRM GT only as GT
- open gaps: 128-px window (not 512 crop) understates centroid's floor bias; synthetic errors may favour DP (S4 added with correlated errors)
- smoke / local test: v3 on 15 real b12 DEV/CONFIRM wells locally (44.6 min, 0 failed): GATE S0 argmax 0.9994 PASS; 0 length splits. Length fix unit-tested (3.4M px curve: REJECTED before, ACCEPTED after)
- expected run time: ~20-60 min (guess; phase-1 A took 32-38 min on the same wells)
- success criteria: kernel finishes; gate S0 argmax >= 0.95 printed PASS; scores.csv / rows.csv saved
- user OK: yes, in chat 2026-12-07 ("ওকে": push after the local real-well gate passes)
