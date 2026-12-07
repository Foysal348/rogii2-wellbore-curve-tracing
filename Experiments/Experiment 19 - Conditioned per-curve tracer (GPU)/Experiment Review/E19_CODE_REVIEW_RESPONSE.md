# Response to the GPT code review (E19_CODE_REVIEW_BUNDLE.zip, 2026-12-07)

Every claim was checked against the generated notebook `rogii2-e19-train.ipynb`. Fixes are tagged `[E19-rev]` in `build_e19.py`.

## Confirmed and fixed

| ID | Finding | Check | Fix |
|---|---|---|---|
| H1 | The aux BCE target `(lab & 13)` misses other-curve rows | Bit 4 is set after the others-channel holes are punched, so about 20 % of other-curve rows were negatives | Bit 8 now holds all curves, set before the holes. Aux uses `lab & 8`. Unit test: 0 % missing (300 crops) |
| H2 | A crop with no candidate gets an all-zero label | Code returned `out` empty | No-candidate crops now take the blank branch, so aux still gets all curves |
| H3 | The guide gap share does not match the measured one | Simulated 20k crops: gap rows 24.3 % vs 36.0 % measured. Cause: the `u**0.5` approximation for the remaining length of the first run | Length-biased draw (256 samples weighted by length). Now on/swap/off/gap = 0.444/0.148/0.042/0.366 vs measured 0.458/0.133/0.049/0.360 |
| H6 | `np.roll` wraps the guide across the crop edge | True for shifts up to ±20 px near the edges | `_shift` with zero fill. Unit test passes |
| H13 | EMA is not in the resume state | True | `ema` and `best_ema` are saved in `state.pth` and restored on resume |

## Confirmed, decision for the user
- **H5: the donor's CoordConv planes are interleaved.**
  - `torch.stack([cx, cy], dim=1).reshape(1, 2, h, w)` mixes x and y rows. Reproduced on a 3×4 grid.
  - The bug is in the ECG 3rd-place donor itself, and that donor still placed 3rd.
  - Fix: `dim=0`. Effect on score: guess.
- **C1: guide statistics came from E11 chains on the old 90 E5 val wells.**
  - 5 of those wells are DEV/CONFIRM.
  - These are aggregate corruption rates (9 numbers), not labels.
  - CLAUDE.md §5 forbids old artefacts "even as a guide source". Re-measuring on E19-aux + E5 linking chains of TRAIN wells needs a trained E19, so it is possible only after the run.
- **C2: the measurement path is not yet proven.** PLAN rule 4 and step 1 (oracle ≥ 0.95) come before the full run (step 4). This is valid against our own plan.

## Confirmed, small, not changed now
- **H11, DataParallel mean of per-replica means:**
  - Batches are split evenly (14 + 14), every crop is positive, and valid-row counts per replica are similar. The weighting error is small.
  - Changing the loss return path risks a new bug.
- **H9, checkpoint selection uses DEV + CONFIRM together:**
  - Mild optimism in the selected epoch.
  - "Unguided" means rows inside guide gaps, which is the intended metric.
  - `crops_of(w, 999)` is the validation seed, not a decoy.
- **H10, render mix:**
  - Training gives about 22 % binary, 22 % palette and 56 % colour; test has 19 / 18 / 62.
  - The mild oversampling is deliberate (test-like data, E16).

## Rejected (with evidence)
- **H4:** blank crops train only the aux head by design. They are the ink map for inference step 1.
- **H8:** the label round-trip was measured on real wells. Phase 1 A: Curve-PQ 0.9937 (DEV) and 0.9934 (CONFIRM); mean label error 0.26 px.
- **H12:** measured in phase 1 C. Labels inside black holes are about 0.5 % overall.
- **H14:** `InferWrap` is not used in this train-only kernel. Inference will be a new notebook (PLAN step 1).
- **M2:** adaptive sigma 0.4 is the ECG 5th final config (+0.07 ablation).
- **M3:** no top team trained a presence head (research H, class C).
- **M5:** batch 28 ran full training steps live (timing-live-v2), peak 11.0–11.5 GB of 15 GB.
- **L3:** the zip was unpacked and `build_e19.py` rebuilt a notebook identical to the original.

## Not checked further (low)
- M1 time guard: the 8 min margin is kept.
- M6 crop RAM: cgroup RAM was flat in the live runs.
- M7, M8, M9, L1, L2: design notes; no change.
