# Experiment 23: public 0.8545 baseline and residual curve editing, Phases 1-4 (2026-12-16 to 12-17)

Baseline: "ROGII Curve-PQ Risk-Aware Curve Editing" by MatveyVarfolomeev (code Apache 2.0, model files for competition and non-commercial
research use), built on work by Simon Makumi and Moran Zavdi / Aeterna. Notebook: https://www.kaggle.com/code/matveyvarfolomeev/rogii-curve-pq-risk-aware-curve-editing

## Result
- **Baseline reproduced bit for bit** (1,000 of 1,000 rows, same ZIP hash) and submitted unchanged: **public LB 0.8545**, rank 100 of 578.
- **Candidate fusion passes its gate.** Choosing better among existing curves could lift the 32 development wells from 0.8663 to at most 0.9268.
- **Guided tracer and crossing repair fail their gates** and are dropped for now.
- **The trained residual editor fails its gate** (-0.0028 on the 32 wells) and was not submitted. Best LB stays 0.8545. See Phase 4.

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
