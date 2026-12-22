# 186th place (private 0.8625): public 0.8545 pipeline + a mode-aware residual curve editor

**Team:** Md. Hamid Hosen, FOYSAL · **Private LB 0.8625** (rank 186 of 725) · Public LB 0.8555
**Code:** https://github.com/hamidhosen42/ROGII-Wellbore-curves-recognition

## TL;DR
- Our final submission is the public **"ROGII Curve-PQ Risk-Aware Curve Editing"** notebook by **MatveyVarfolomeev**, which builds on work by **Simon Makumi** and **Moran Zavdi / Aeterna**. We ran it unchanged and reproduced its file bit for bit. All credit for the base score goes to them.
- On top of it we trained a **residual editor**: a LightGBM model that predicts, for every 1,600-row window, how much the official Curve-PQ score changes if one baseline curve is deleted, one candidate curve is added, or one is replaced by another.
- The editor helps only on **binary and palette scans**. It adds +0.0010 on the public LB and +0.0002 on the private LB. That is small, and we say so honestly.
- Before that we spent four weeks on our own pipeline (U-Net maps, curve decoders, a LightGBM curve filter, window selectors). It reached **0.7355 public / 0.7510 private**. The lessons from that path are below.

![Architecture](figures/architecture.png)

## 1. Final pipeline

### A. Baseline (public notebook, run unchanged)
The notebook builds curves in stages: pixel-embedding tracing, candidate selection, map correction, a narrow-track specialist, dropping extra lines, an edit-utility model, optical context, reselection and shift, calibration, a second edit with short-gap filling, and a final pairwise choice with geometry. Its author reports the LB gain of each stage in the notebook.
- Our run reproduced all 1,000 rows (same ZIP SHA-256 as the author's run), CPU, about 49 minutes.
- Public 0.8545, **private 0.8623**. On our 32 development wells (batch 12, see below): 0.8663.

### B. Our residual editor
**Candidate bank (per window).** For each window we pool:
- the public pipeline's unused candidates;
- curves from our own models: E7 U-Net probability maps decoded with a colour-rows decoder (three variants: CR, CRR, CRE), and E11 ConvNeXtV2 maps with our final Viterbi-style decoder (FIN).

A candidate with F ≥ 0.5 exists for 95.3 % of true curves. The baseline output alone covers 91.7 %.

**Moves.** We use three kinds:
- DELETE a baseline curve inside the window;
- ADD a bank curve;
- REPLACE one curve by another.

All moves act on whole curves clipped to the window. This matches the metric: windows are scored independently, so a curve may be cut at window borders without penalty.

**Features (101).** For the curve that is removed and the one that is added:
- shape and probability-map support;
- the public pipeline's own confidence and keep / drop flags, or our curve-filter probability;
- how strongly the other candidate groups agree with the curve (coverage at 4 px);
- how well the current baseline already covers it.

We add pair features between the removed and the added curve, and window context: scan mode, number of curves per source, and position in the well.

**Target and model.** The target is the exact change of the window's Curve-PQ score when the move is applied. It is computed with the official matching (Hungarian, 4 px, F ≥ 0.5):
- data: 177 labelled wells of batch 12, 3,326 windows, 297,961 moves;
- LightGBM regression, 5-fold out-of-fold predictions grouped by well.

**Policy.** At most one move per window: the move with the highest predicted gain, if it is above a threshold. The thresholds depend on the scan mode:

| Scan mode | Moves allowed | Threshold |
|---|---|---|
| binary, palette | ADD | predicted gain > 0.05 |
| binary, palette | REPLACE | predicted gain > 0.02 |
| colour | REPLACE | predicted gain > 0.02 |

At test time the path is label-free. We wrote per-well deltas on Kaggle CPU and applied them to the baseline file. Unchanged rows stay byte-identical.

## 2. Validation

- **Splits.** Everything is split by well id: 177 training wells (out-of-fold) and 32 development wells, all from batch 12.
  - The development wells are outside the public pipeline's published validation sample.
  - Whether its late-stage models saw them is unknown.
- **Metric.** Every number here is the official `metric.py`. We checked that our window-level simulation equals the official score.
- **Oracles first.** Before training anything, we measured upper limits on the 32 development wells by choosing moves with the labels:

| Oracle (labels used, upper limit) | Gain over the baseline |
|---|---|
| DELETE only | +0.023 |
| ADD only | +0.021 |
| Any DELETE + ADD subset (exact optimum per window) | **+0.058** |
| Plus guided re-tracing of curves | +0.001 |
| Plus crossing repair | +0.001 |

There was room for the editor, but re-tracing and crossing repair were not worth building.

## 3. Results

| Submission | Public | Private |
|---|---|---|
| Public 0.8545 notebook, unchanged | 0.8545 | 0.8623 |
| + editor, REPLACE 0.02 on all scans | 0.8548 | **0.8626** |
| + editor, ADD 0.05 on binary/palette + REPLACE 0.02 on colour | 0.8553 | 0.8624 |
| **+ editor, ADD 0.05 + REPLACE 0.02 on binary/palette, REPLACE 0.02 on colour (final)** | **0.8555** | **0.8625** |
| same, but DELETE + REPLACE on colour (final, 2nd pick) | 0.8553 | 0.8625 |
| Our own best pipeline (E14 mix, before we found the public notebook) | 0.7355 | 0.7510 |

What we learned from the ten editor probes:
- **The gain lives in binary and palette scans.** They are 38 % of the test wells but only 17 % of our training wells, so out-of-fold numbers understated the effect.
  - Scaling the out-of-fold gain per binary/palette well by their test share predicted **+0.0008**, and the public LB showed **+0.0008**.
  - On the private split the gain shrank to +0.0002.
- **32 development wells cannot resolve differences of ±0.001.** One policy scored −0.0028 on them and +0.0002 on the LB.
- **The labels show +0.058 of headroom, but the learned editor finds about +0.001 of it.**
  - AUC for "this move helps" is only 0.70–0.73, and only about 10 % of possible moves help.
  - Curve and map statistics do not see what the label oracle sees.

## 4. What did not work

- **Image-conditioned edit ranker.** EfficientNet-B0 with 8 input channels: RGB, ink map, the baseline curves, and the removed / added / changed curve; plus the 101 table features.
  - Out-of-fold AUC 0.64–0.67, below the table-only LightGBM.
  - Every policy was negative on the training wells, so it was stopped before the development wells.
  - Lesson: on Kaggle's 4-vCPU GPU machines, CPU data loading capped training at ~70 samples/s until we built the images on the GPU.
- **Conditioned per-curve tracer and crossing repair:** oracle gains of +0.0009 and +0.0013, dropped.
- **Our own pipeline (E1–E22), from 0.42 to 0.7355 public:**
  - U-Net with a pretrained encoder plus a Viterbi-style decoder;
  - a colour-rows decoder (merging same-ink runs);
  - a LightGBM curve filter, which was the largest single gain. It must be trained on maps from the same model; filters trained on other maps lose 0.04–0.06 on the LB;
  - a per-window selector between decoders;
  - a pixel-embedding head (E15) that separated curves well but added only +0.0014.

  The main limit was crowded windows with more than 8 curves, where our maps-to-curves step stayed at 0.45–0.59 even on clean masks.
- **Engineering lessons:**
  - glibc malloc retention leaked about 0.5 GB of RAM per epoch; we fixed it with `malloc_trim`, persistent DP threads and worker recycling;
  - a fork after OpenMP or LightGBM deadlocked multiprocessing pools.

## 5. Credits and licences
- Base solution: MatveyVarfolomeev, *ROGII Curve-PQ Risk-Aware Curve Editing* (code Apache 2.0; model artefacts for competition and non-commercial research use), building on Simon Makumi and Moran Zavdi / Aeterna.
- Competition data: non-commercial use only.
- Thanks to the hosts for a hard and well-designed metric, and to everyone who shared notebooks.
