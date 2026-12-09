# Experiment 21 - E19 tracer inference (GPU)

PLAN steps 2 + 5 + 7: inference path of the E19 tracer, measured on split_v1 DEV / CONFIRM, then test + submission.
Status (2026-12-08): built; CPU smoke PASS; decoder choice moved to SEL (kernel `rogii2-e21-sel`); waits for the E19 v2 checkpoint.

## What it builds
**Host:** E19's own `build_e19.py` (the training notebook). This way the model, the 5-channel normalisation and the CoordConv `dim=0` fix are exactly the trained ones.
- **Kept:** cells 2–6 (setup, `find`, split_v1, workers, E3 decoder + `E6_FINAL`) and the model part of cell 10.
- **Dropped:** crops, the training loop, EMA and the LR schedule.
- **Code taken from the E11 inference notebook:** only the tiled `predict` loop (TILE 1024, OVERLAP 32), the metric scoring and the submission writer. This is code only; no weights or other artefacts.
- **The old host was rejected (user 2026-12-08):** E11 inference has the old 3-ch / 1-out model and the CoordConv `dim=1` bug.

Changes:

| # | Step (PLAN "Full inference path") | Change to the host | Evidence |
|---|---|---|---|
| 1 | Ink map | Model = E19 net (5-ch stem, 2-ch head; `build_e19.py:190-198`), weights `best_w2_ema.pth` from `rogii2-e19-train`. `predict` feeds RGB + 2 zero channels; output = sigmoid of ch 1 (aux) | E19 trains 10 % blank crops on exactly this input (`build_e19.py:66-67`) |
| 2 | Guides | E3 decoder on the aux map → chains, with the config **chosen on SEL** (see below). These chains are also the **baseline** output (PLAN step 5) | `e5_decoder.py:230`. `E6_FINAL` was tuned on old E7-era maps and on DEV (CLAUDE.md §5), so it is only one grid point now |
| 3 | Tracer | For each chain k: draw chain k as the guide (ch 3) and every other chain as others (ch 4). Cut 512 × 512 crops along the chain (rows step 448 = 64 overlap; x window centred on the chain's median x in the block, clipped to the image). Per-row softmax of ch 0 | Same input as training (`build_e19.py:150`); crop 512 = `C` |
| 4 | Readout | **Chosen on SEL** from 21: top5 / top10 / argmax × (no cut, cut 0.02/0.04/0.06/0.08/0.12/0.16). Cut = no point where the peak probability is below the value (real null gaps). Rows: only inside the chain's own y-range; adaptive owned rows for steep curves (`[E21-fix1]`) | top-k: ECG 8th (k=10, +0.28 dB vs argmax); argmax: ECG 5th; cut: ECG 8th low-confidence rule + E20 `THR 0.08` (`e20_src.py:73`). Cut grid around 0.08, 1600 / 120 grid edges: guess |
| 5 | Second pass | **Not in this version.** Added later as one PLAN step 6 change, measured alone | PLAN step 6 |
| 6 | Output | Rows → polyline (`approximate_polygon` 0.5 px, `safe_split` 1.9e6) → Curve-PQ per well, DEV and CONFIRM, per kind | metric limits `metric.py:131-137`; E20 `to_poly` |

## Decoder choice on SEL (user 2026-12-08: full, no old tuning)
Two kernels:
- **`rogii2-e21-sel`** (GPU): 200 SEL wells (never trained on, not DEV/CONFIRM).
  - A) E19 aux maps on the GPU; E3 grid of 40 configs decoded in a CPU spawn pool at the same time. Grid = the E5 #15 knobs (the only E5 lever > +0.005): MIN_TRACK 400/800/1200/1600 × ACCEPT 8/12 × DX_BASE 15/40/60/90/120. Values from E3 defaults + E5 grid (`combo_configs.json`); 1600 and 120 = guess (grid edge).
  - B) Tracer on the chosen guides, all 21 readouts scored.
  - Output: `e21_sel_grid.csv`, `e21_sel_readout.csv`, `e21_choice.json` (best mean SEL Curve-PQ).
- **`rogii2-e21-infer`** (GPU): reads `e21_choice.json`, measures DEV/CONFIRM once (the gate number), writes the submission.

## How it is measured
- On all 151 DEV + 151 CONFIRM wells: baseline (chosen guides) vs tracer (chosen readout); top5 / argmax / top5_cut reported for information only.
- Output: Curve-PQ per well, per split, per kind (colour / bin / pal), and seconds per well (GPU + CPU).

## Gates
1. **Local CPU test first:** 10–15 real b12 wells with an ImageNet-start net (the score does not matter). Checks:
   - no error;
   - polylines pass `metric.py`;
   - oracle check: with GT polylines as the guides and GT read back, the score is ≥ 0.95.
2. **PLAN step 2:** a 5-minute GPU dry-run on 3 DEV wells with the smoke-style setup gives seconds per well. 1,000 test images must fit in 9 h. If not, crop stride / TTA are cut **before** the full run.
3. **PLAN step 5:** tracer ≥ baseline + 0.03 on both DEV and CONFIRM. Otherwise stop and discuss.
4. **Submission:** only with the user's OK (CLAUDE.md §5: gain ≥ +0.01 over LB 0.7355, no loss on DEV / CONFIRM).

## Risks (labelled)
- Guide quality on test is unknown until step 2 runs. The E19 guide simulation matches the measured E11 chain statistics, not the E19-aux chains (C1, user OK 2026-12-07).
- Time per well is a guess until the dry-run: ~10–40 curves × ~50 crops per curve.
- The real checkpoint exists only after the full run ends (~12 h). Until then, every test uses an ImageNet-start net.

## Results so far
- Local oracle (12 real b12 DEV/CONFIRM wells, GT guides + GT heatmap): top5 0.9861 → 0.9900 after `[E21-fix1]`; top5_cut 1.0000 after `[E21-fix2]`.
- CPU smoke v1 (Kaggle, 2 wells, ImageNet net): whole path ran, no error, submission written. Scores 0 as expected. CPU ink map 1,467 s/well (GPU needed).
- Local SEL test (3 real SEL wells, GT-drawn map, noisy GT heatmap): 32-config grid + 14 readouts ran, no error; cut readouts 1.000 vs top5 0.972 on the noisy well. Decode 43–282 s/well for 32 configs on one core.

## Files
- `Experiment Notebooks/Claude Notebooks/build_e21.py`: build script on E19's `build_e19.py` cells.
- `Experiment Notebooks/Claude Notebooks/e21_tracer.py`: steps 3, 4 and 6 as plain functions, unit-tested locally.
- `Experiment Results/`: Kaggle output.
