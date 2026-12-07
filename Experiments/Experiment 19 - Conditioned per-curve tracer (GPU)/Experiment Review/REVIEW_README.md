# E19 full run: review package

## Task
- Kaggle `rogii-2-wellbore-curve-tracing`: trace every well-log curve in a scanned image.
- Scored with Curve-PQ (`repo/Resources/competition_files/metric.py`).
- Our best LB is 0.7355 (old path). The goal is 0.90+.

## Why the path changed
- The old path built an ink map and then linked pixels into curves.
- Even with a perfect map that path tops out at 0.851 (E8).
- E19 predicts one curve at a time instead. The ceiling of that output is 0.98 (E17).

## What E19 trains
The notebook to review is `repo/Experiments/Experiment 19 .../rogii2-e19-train/rogii2-e19-train.ipynb`.

- **Model:** ConvNeXtV2-tiny Coord-U-Net (ECG digitization 3rd place), starting from ImageNet weights.
- **Input:** 5 channels: RGB, the guide (a rough, deliberately corrupted line of the target curve), and the other curves.
- **Output:** a per-row Gaussian heatmap over x for the target curve, trained with masked soft cross-entropy (ECG 5th place).
- **Auxiliary output:** an all-curves BCE map.
- **Hardware:** Kaggle 2×T4 with DataParallel, batch 28.
- **Training extras:** EMA 0.999, grad clip 1.0, adaptive sigma, test-like renders (binary and palette).
- **Run length:** training runs until the time guard (11.7 h). The LR is a OneCycle shape driven by wall time.
- **Checkpoints:** `best.pth` (validation loss) and `best_w2_ema.pth` (EMA, best unguided within-2 px).

## How the notebook is built
The notebook is generated, not hand-written. Each builder applies tagged edits to the one before it:

`build_e6 → build_e7 → E11 build_donor (donor verbatim) → build_e16 → build_e19`

- Every change is a `R(old, new)` replacement tagged `[E19-...]`, `[E16-...]`, `[DONOR-ADAPT n]` and so on.
- To rebuild, run `python build_e19.py` inside the unzipped `repo/` tree.

## Donor code included
| Donor | Path | Used for |
|---|---|---|
| ECG 3rd place | `repo/Resources/ECG_digitization_code/physionet-ecg-image-digitization-3rd-place`, and the copy as used in `repo/Experiments/Experiment 11*/Resources/run1_convnextv2_ecg3rd` | model, training loop |
| ECG 5th place | `kaggle_ecg_digitization` | heatmap codec and loss |
| ECG 7th place | `PhysioNet-Competition` | 5-channel stem |

## Evidence and measurements
| Item | Where |
|---|---|
| Plan and rules | `Write-up/PLAN.md`, `CLAUDE.md` |
| Technique evidence table (section H) | `Resources/TECHNIQUES_MASTER.md` |
| Measured timing | `Experiment Results/timing-live-v2.log`: 426 s/epoch, crop wait 31 s |
| Smoke and dry-run logs | `Experiment Results/` |
| Guide-corruption statistics | `guide-stats-v1` (measured on real decoder chains) |
| Split | `Data split/split_v1.csv`: TRAIN, SEL, DEV, CONFIRM; validation uses DEV + CONFIRM only |

## Known open items (already found by us)
- The donor's GridDropout fills its holes black, because `fill_value=255` is commented out in the donor. The label stays inside those holes. Its size on real data is being measured by phase-1 test C.
- Phase-1 CPU tests (label round-trip ceiling, label-to-ink offset, augmentation fidelity) have not run yet.
- Inference (guides from E5 linking, readout, second pass) is a separate, later notebook. It is not in this run.
