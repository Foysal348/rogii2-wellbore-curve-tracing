# Experiment 23: public 0.8545 baseline and residual curve editing, Phases 1-6 (2026-12-16 to 12-19)

Baseline: "ROGII Curve-PQ Risk-Aware Curve Editing" by MatveyVarfolomeev (code Apache 2.0, model files for competition and non-commercial
research use), built on work by Simon Makumi and Moran Zavdi / Aeterna. Notebook: https://www.kaggle.com/code/matveyvarfolomeev/rogii-curve-pq-risk-aware-curve-editing

## Result
- **Baseline reproduced bit for bit** (1,000 of 1,000 rows, same ZIP hash) and submitted unchanged: **public LB 0.8545**, rank 100 of 578.
- **Candidate fusion passes its gate.** Choosing better among existing curves could lift the 32 development wells from 0.8663 to at most 0.9268.
- **Guided tracer and crossing repair fail their gates** and are dropped for now.
- **The trained residual editor fails its gate** (-0.0028 on the 32 wells). See Phase 4.
- **The image-conditioned edit ranker fails already on the training wells**, also after a full-length rerun (nested -0.0008). The 32 dev wells were not used. See Phase 5.
- **LB probes with the residual editor (12-19 and 12-20, user's request): all 10 above 0.8545; best 0.8555** (s3: ADD and REPLACE on binary / palette images, REPLACE on colour images). See Phase 6.

| Gate (oracle gain) | Gain | 90 % interval | Rule | Verdict |
|---|---|---|---|---|
| Candidate fusion, O2 | +0.0428 | 0.031 to 0.057 | >= 0.020 | strong pass |
| Guided tracer, O4 over O3 | +0.0009 | 0.0004 to 0.0014 | < 0.003 | drop |
| Crossing repair, O5 over O4 | +0.0013 | 0.0002 to 0.0026 | < 0.004 | drop |

Added in another order, the tracer gives +0.0092 over DELETE alone and +0.0017 over O2. Crossing repair gives +0.0039 over DELETE alone.

## Development wells
32 b12 wells outside Makumi's published validation sample: 18 colour, 9 binary, 5 palette; 6,600 to 198,469 rows; 656 scored windows.
None was used to train the public encoder or our E7, E11, E15 and E19 networks. Whether the public late-stage models saw them is unknown.

## Scores (official Curve-PQ, mean over wells)
| Output | Score | Weighted to the test scan types | Public LB |
|---|---|---|---|
| Public baseline | 0.8663 (90 % interval 0.810 to 0.913) | 0.8694 | 0.8545 |
| Our E14 mix | 0.7485 | 0.7414 | 0.7355 |
| Our E22 K3E | 0.7473 | 0.7404 | 0.7348 |

- Baseline by scan type: colour 0.892, binary 0.837, palette 0.826.
- Baseline by true curves per window: 0.892 (1-2), 0.875 (3-4), 0.845 (5-8), 0.902 (more than 8).

**Loss of the baseline (0.1337 in total, parts add up exactly):** missed 0.0503 (not found 0.0208, merged 0.0168, partial 0.0098, noisy 0.0028,
identity switch 0.0001, split 0.0000), spurious 0.0440 (not on any true curve 0.0309, duplicate 0.0077, fragment 0.0048, mixed 0.0006), imperfect fit of
matched curves 0.0394.

## Oracles, one step at a time
| Step | Gain | 90 % interval | Score |
|---|---|---|---|
| O1: per window, baseline or our K3E | +0.0103 | 0.007 to 0.014 | 0.8767 |
| DELETE only | +0.0228 | 0.014 to 0.033 | 0.8891 |
| O2: plus unused public candidates | +0.0200 | 0.013 to 0.028 | 0.9091 |
| O3: plus our candidates | +0.0177 | 0.011 to 0.027 | 0.9268 |
| O4: plus traced curves | +0.0009 | 0.0004 to 0.0014 | 0.9277 |
| O5: plus crossing repair | +0.0013 | 0.0002 to 0.0026 | 0.9289 |
| SPLICE / JOIN over O4 | +0.0050 | 0.003 to 0.008 | 0.9326 |

- DELETE, ADD and REPLACE of whole curves: exact optimum per window (checked against brute force).
- SPLICE, JOIN and crossing repair: dynamic programming, at most 2 switches per curve. These are lower bounds.
- All oracles look at the labels and choose among 34 to 73 candidates per window, so they are upper limits, not expected gains.

## Candidate bank
- A candidate with F >= 0.5 exists for 95.3 % of true curves and with F >= 0.9 for 85.6 % (baseline output: 91.7 % and 78.8 %).
- Our five curve sets overlap strongly. CRE alone adds +0.0103 over O2, all five add +0.0177. FIN is the most distinct (+0.0027 that no other set gives).

## Public pipeline, stage by stage
Parent graph 0.779 (slab), 0.777 (selector), 0.796 (fields), 0.805 (seeds), 0.818 (sector). The trained editors then raise the kept set from 0.803 to
0.833 (+0.030, 90 % interval 0.018 to 0.043). Final geometry brings it to 0.866.

## Runtime and GPU budget
| Job (2xT4) | Wells | GPU time | Scaled to 1,000 test wells |
|---|---|---|---|
| Our E11, E7, E15 maps | 34 | 16.5 min | already cached |
| Public encoder and detectors | 35 | 4.7 min | 2.7 h (published outputs exist) |
| E19 tracer | 32 | 8.6 min | 3.4 to 5 h |
| **Total** | | **29.8 of 120 min** | |

CPU: 48.8 min for the baseline on 1,000 wells; 53 min for the rest of the public chain on 32 wells with three fills.

## Limits
1. 83 feature columns of the public system have no released code. A surrogate model fills them (agreement 0.983 with the real output on 160 test wells). Zero fill
   scores 0.8640 and mean fill 0.8592 here, so the baseline depends on them only a little.
2. The dev score is 0.015 above the LB. Small sample or earlier use of these wells by the public models: not separable.
3. 32 wells, all from b12. One binary well (fc78d0f2) scores 0 for every method.

## Kernels
`rogii2-e23-pub8545` (baseline), `-export` (candidate bank, 1,000 test wells), `-surro` (83 columns), `-ours-gpu`, `-ours-curves`, `-chain-gpu`, `-chain-cpu` (cached
public outputs on the 32 wells), `-tracer-gpu`, `-dev-pub`, `-dev-o4`, `-dev-cov` (evaluation). Phase 4: `-chain-gpu-trn`, `-ours-gpu-trn`, `-chain-cpu-trn1/2`,
`-ours-curves-trn`, `-table-dev`, `-table-trn1/2`, `-editor-fit`, `-testcands1..5` (test candidates, unused). All private, owner hosen42.

## Phase 4: residual editor (2026-12-17). Gate failed, not submitted
**Plan (approved in chat):** train a LightGBM editor that deletes, adds or replaces whole curves per window; choose its settings by 5-fold OOF on training wells;
evaluate once on the 32 development wells. Gate: gain >= +0.010, 90 % interval above 0, no scan type worse.

**Data:** 177 b12 wells (3,326 windows, 297,961 possible edits), none shared with the 32. 0 failed wells. GPU used: 28.6 of 75 min.

| Evaluation | Gain | 90 % interval |
|---|---|---|
| Best setting on training wells (OOF; DELETE + REPLACE, threshold 0.02, 1 edit per window) | -0.0003 | |
| **32 development wells, official metric** | **-0.0028** (0.8663 to 0.8635) | -0.0088 to +0.0020 |
| Same edits chosen with the labels (upper limit, training / development) | +0.0710 / +0.0331 | |

- Development wells: 10 better, 4 worse; the worst is faa80882 (-0.090). Colour -0.0060, binary +0.0017, palette +0.0004.
- The written curves give exactly the simulated score, so this is not an assembly bug.

**Why it failed (training wells only, `e23_editor_diag1.py`, `e23_editor_diag2.py`):** the features cannot tell which edits help.
- AUC for "this edit helps" is about 0.70 to 0.73. Only 10 % of the possible edits help.
- The 50 most confident deletions were predicted at +0.081 each and gave +0.010; 14 % of them helped.
- Six other versions were tried on the training wells: smaller models, no position columns, and predicting the F of each curve instead of the score change. The best reached
  +0.0003 (+-0.0002) with its setting picked on the same wells. The three curve-F versions gave -0.0019 to -0.0028 when the setting was picked on other folds.
- None was run on the 32 development wells.

**Decision:** stop this editor. The public pipeline already has its own trained editors (+0.030), and what is left is not visible in curve and map statistics.
Whether a model that looks at the image itself can see it is untested.

## Phase 5: image-conditioned edit ranker (2026-12-19). Stopped on training wells, dev32 not used
**Plan (user's Top-50 spec, pasted in chat 2026-12-19):** oracles first, then an image model that judges each edit, at most 2 h on 2xT4, no submission without approval.

**Oracles on dev32** (`e23_oracles_dev32.py`, pool = baseline + unused public candidates + CR, CRR, FIN; exact unless "greedy"):

| Edits allowed | Gain | 90 % interval |
|---|---|---|
| DELETE | +0.0228 | 0.014 to 0.033 |
| ADD | +0.0212 | 0.012 to 0.033 |
| REPLACE (greedy) | +0.0202 | 0.015 to 0.026 |
| **Any subset (joint, exact)** | **+0.0575** | 0.043 to 0.074 |
| One edit per window (greedy, true gains) | +0.0409 | 0.030 to 0.053 |

Earlier: crossing repair +0.0013, tracer +0.0009, SPLICE / JOIN +0.0050 (over O4). Joint headroom 0.058 to 0.066 falls in the spec's "0.035 to 0.060" band, so the model was
trained on DELETE, ADD and REPLACE.

**Model:** EfficientNet-B0 (ImageNet), 8 channels at 512 x 384 per 1,600-row window (RGB min-pooled, E7 ink map, all baseline curves, curve removed,
curve added, changed region) plus the 101 table features; Huber + 0.5 BCE (harmful) + 0.25 pairwise ranking; AdamW 3e-4, FP16; 2 well folds, one per T4.
Inputs: `e23_img.py`, `e23_img_src.py` (prep / train / infer / apply). Prep: 209 labelled wells and 1,000 test wells, 0 failed.

**Result (177 training wells, out-of-fold):**
- AUC for "this edit helps": DELETE 0.638, ADD 0.632, REPLACE 0.582. The table-only LightGBM editor had 0.70 to 0.73.
- Best policy (REPLACE, threshold 0.04, 1 edit): +0.00006, 5 wells better, 1 worse. With the policy picked on the other fold: -0.0021 +- 0.0013.
- Spec gate: below +0.002 means stop. The 32 dev wells were not scored with this model.

**Execution flaw:** the training length was fixed from the speed of the first 40 steps (34 samples/s, startup), so each fold trained 10.7 min (about
61,000 samples) instead of 30. Real speed was about 95 samples/s. The code now stops by wall clock. GPU used: about 36 of 120 approved minutes.

**Rerun with the fix (img-train2, 2xT4, user OK 12-19; three pushes were cancelled while queued, the fourth ran 15:48-16:34 UTC):** 30.0 min of training per fold
(about 3,000 steps each, 3 times v1). Out-of-fold AUC "edit helps": DELETE 0.638, ADD 0.669, REPLACE 0.639, still below LightGBM.
Every policy in the grid is negative on the training wells (best REPLACE 0.04, 1 edit: -0.00077); nested -0.0008 +- 0.0006. Gate failed again; dev32 not scored.
GPU used in total: about 82 of 120 approved minutes. Log and grid: `Experiment Results/img/img_train2.log`, `img_train2_oof_eval.txt`.

## Phase 6: LB probes with the residual editor (2026-12-19, user: "submit all of today's")
No candidate had passed a gate, so the five submissions were used as probes: the 0.8545 file plus edits from the Phase 4 LightGBM editor
(final model, 177 wells), five policies picked on training OOF and dev32 (`work/pub8545/diag/probe_pick.py`). The test deltas come from five CPU kernels
(probe-apply1..5, 1,000 wells, 0 failed; one pass writes all five policies). They are applied locally to the baseline file; unchanged rows stay byte-identical.

| Probe | Edits | Image modes | Wells changed | OOF | dev32 | **Public LB** |
|---|---|---|---|---|---|---|
| p1 | DELETE, ADD, REPLACE, tau 0.08 | binary and palette only | 71 | +0.00016 | +0.0004 | **0.8549** |
| p3 | REPLACE, tau 0.02 | all | 473 | +0.00004 | +0.0006 | 0.8548 |
| p2 | REPLACE, tau 0.02 | binary and palette only | 183 | +0.00005 | +0.0006 | 0.8547 |
| p5 | DELETE + REPLACE, tau 0.02 (Phase 4 choice) | all | 668 | -0.0003 | -0.0028 | 0.8547 |
| p4 | REPLACE, tau 0.05 | all | 78 | -0.00007 | +0.0001 | 0.8546 |

- All five gain +0.0001 to +0.0004 over 0.8545: the editor is weak but not harmful on the public LB.
- dev32 called p5 harmful (-0.0028), the LB says +0.0002. 32 wells cannot resolve gains of +-0.001.
- Test has far more binary and palette images (376 of 1,000) than dev32 (14 of 32) or the training wells (30 of 177).
- Kept as backup: 59974411 (0.8545).

**12-20: policies split by image mode** (user: "p1+p3 combo and 5 submissions"). `work/pub8545/diag/probe_pick2.py` scores each policy per mode group on OOF and dev32.
Binary / palette images: ADD at tau 0.05 beats p1's policy (OOF +0.00038, dev32 +0.00043). Colour images: nothing is clearly positive; colour ADD is negative on OOF.
New test deltas: probe2-apply1..5 (binary / palette wells only, 1,000 wells, 0 failed; new per-type threshold field "off"). Built with `work/pub8545/assemble_combo.py`.

| # | Binary / palette | Colour | Wells changed | **Public LB** |
|---|---|---|---|---|
| s1 | p1 (ALL, tau 0.08) | p3 (REPLACE 0.02) | 361 | 0.8549 |
| s2 | ADD 0.05 | REPLACE 0.02 | 416 | 0.8553 |
| **s3** | **ADD 0.05 + REPLACE 0.02** | **REPLACE 0.02** | 524 | **0.8555** |
| s4 | ADD 0.05 + REPLACE 0.02 | DELETE + REPLACE 0.02 | 658 | 0.8553 |
| s5 | ADD 0.05 + REPLACE 0.02 | none | 234 | 0.8554 |

- The gain comes from binary / palette images. Scaling the OOF gain per binary / palette well (+0.0020) by their test share (376 of 1,000) predicted +0.0008 for ADD 0.05; s2 got +0.0008.
- Colour DELETE + REPLACE costs 0.0002 (s4 vs s3): dev32 was right there, OOF was not. Colour REPLACE adds about +0.0001 (s3 vs s5).
- Per-mode threshold scans (palette and binary separately) found no neighbour of s3's policy better on both OOF and dev32.
- Suggested final pair: s3 (60141035, 0.8555) and the untouched baseline 59974411 (0.8545).

