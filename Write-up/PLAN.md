# PLAN (2026-12-07 → 2026-12-20): per-curve tracer path

This plan is binding. Skipping a step, changing the order or taking a new path needs the user's OK in chat first.
After each step, write its result in the Status column.

## Goal and rationale
- Goal LB 0.90+. Current best 0.7355 (E14, old path).
- The old path (ink map → linking) tops out at 0.851 even with a perfect map (E8), so it is dropped.
- A per-curve output has a ceiling of 0.98 (realistic 0.896, E17). This is also what the top ECG solutions did (Resources/ECG_digitization_for_ROGII2.md).

## Fixed rules (every step)
1. No old trained artefacts: no weights, maps, filters or selectors from E7/E9/E10/E11/E12/E14. Everything comes from split_v1 TRAIN/SEL.
2. Measure only on split_v1 DEV + CONFIRM, with the real Curve-PQ (metric.py).
3. Before every push, fill PUSH_CHECKLIST. For GPU kernels, run a 5-minute dry-run first (2 GPUs, 2 steps).
4. Measurement before training: no full run until the measurement path is proven.
5. Timing is measured, never copied: after any change to model, loss or data, time 1–2 full-size epochs in the live session (Tools/kaggle_live) with a per-stage profile (crop build, GPU step, validation). The epoch count comes only from that measurement.
6. Adopting proven techniques (research 2026-12-07, TECHNIQUES_MASTER section H): A = cheap + strong evidence + low risk → main run together; B = big/expensive → separate run (A100), compared on DEV/CONFIRM; C = weak evidence → drop or label "guess". The E19 main run adds grad clip 1.0 and adaptive sigma 0.4 (class A).

## Full inference path
1. Run E19 with the guide and others channels empty; the aux channel is the ink map.
2. E5 linking code (code only, no trained artefacts) turns the map into rough chains, giving one guide per curve.
3. E19 tracer: for every curve and every 512 crop, a per-row heatmap.
4. Readout options:
   - argmax (ECG 5th);
   - top-k expectation (ECG 8th);
   - banded DP (ROGII-1 2nd/3rd).
5. Second pass: first-pass outputs become the new guide and others (ROGII-1 7th/26th).
6. Polylines → Curve-PQ, reported for DEV, CONFIRM, per mode and on dense windows.

## Steps, gates, timing

| # | Work | Where | Gate (stop if not met) | Status |
|---|---|---|---|---|
| 0 | Smoke v3 (3 epochs) | GPU ~45 min | No error; RAM flat; unguided within4px rises each epoch; epoch time logged | done (smoke v3 + live dry-run/timing: 426 s/epoch; within4px rises) |
| 1 | Measurement kernel: inference steps 1–6. **Oracle test:** put GT in place of the tracer → Curve-PQ ≈ E17 ceiling (≥ 0.95). Inject the measured errors into GT → the score drops accordingly | CPU | Oracle ≥ 0.95, and every decoder runs | done: E20 v4 on 304 wells, gate PASS (S0 0.998–0.999); top5 best in S2–S4 (v3 cancelled: no time guard + short-segment crash). E21 local oracle on 12 real wells: top5 0.990, top5_cut 1.000 (gate PASS) |
| 2 | Run the step-1 kernel with the smoke checkpoint on a few DEV wells (does the path run; the score does not matter yet) | GPU, small | No error; time per well measured; 1,000 test images fit in 9 h | half done: E21 CPU smoke (2 wells, ImageNet net) ran end to end, no error, submission written (2026-12-08). Time per well: GPU dry-run of rogii2-e21-sel after E19 |
| 3 | Full-run change: 10% of crops get empty guide and others channels (aux only; channel 0 masked). Local test, then dry-run | CPU + GPU 5 min | Tests pass | – |
| 4 | E19 full run (epoch count from the smoke epoch time, guard ≤ 11.5 h) | GPU ~11 h | RAM flat, validation improves | running: v2 pushed 2026-12-08 (v1 cancelled: no stop inside an epoch; v2 adds `[E19-hard]` stop at 11.75 h). Epoch 16: unguided within-2px 0.732 | **done** (2026-12-08): COMPLETE, time guard stopped at epoch 78/200 (11.57 h, LR already ~0 from cosine). Final EMA unguided w2 0.779 / w4 0.876; guided w2 colour 0.949, bin 0.937, pal 0.954; unguided bin 0.646. RAM flat (cgroup 28–31 GB). Checkpoints: best.pth (ep 77), best_ema, best_w2_ema |
| 5 | Measure on DEV/CONFIRM. **Baseline** = the same E19-aux map + E5 linking as the final output (no tracer) | GPU | Tracer ≥ baseline + 0.03 on both DEV and CONFIRM; otherwise stop and discuss with the user | ready: rogii2-e21-infer (reads the SEL choice; DEV/CONFIRM measured once) |
| 5a | **Decoder choice on SEL, before step 5** (user 2026-12-08: do it fully, no old tuning): rogii2-e21-sel. E3 guide decoder 40 configs (MIN_TRACK 400/800/1200/1600 × ACCEPT 8/12 × DX_BASE 15/40/60/90/120; old E6_FINAL is only one grid point) + 21 readouts (top5/top10/argmax × no cut / cut 0.02–0.16) on 200 SEL wells → e21_choice.json. **[E21-gtg]** (user OK 2026-12-09): the same tracer also runs on GT guides (top5 / argmax / top5@0.08); gap GT-guide − E3-guide = how much E3 costs | GPU ~? h (dry-run first) | Runs within guard; choice written | ready: built + local test on 3 real SEL wells PASS; waits for E19 checkpoint |
| 6 | Improvements, one at a time, each checked on DEV/CONFIRM: two-pass, per-mode settings (on SEL) | CPU/GPU | Gain ≥ +0.01 on both | – |
| 7 | Submit (user OK). Record LB next to DEV/CONFIRM and measure the eval–LB gap | – | – | – |
| 8 | If GPU time remains: second seed or more epochs, ensemble | GPU | Gain ≥ +0.01 | – |
| 9 | Dec 18–20: pick the final 2 submissions (by DEV/CONFIRM, not LB) | – | – | – |

## GPU budget (~35 h total)
- Planned:

  | Item | Hours |
  |---|---|
  | Smoke | 1 |
  | Dry-run | 0.5 |
  | Full run | 11.5 |
  | Inference (3 runs × ~3 h) | ~9 |
  | **Total** | **~22** |

- About 13 h remain for step 8.

## Stop conditions (discuss a change of path with the user; never switch alone)
- Step 0: within4px does not rise.
- Step 1: oracle < 0.95, meaning the measurement path is broken.
- Step 5: the tracer does not beat the baseline.
