# 142nd Place Solution — Surface Least-Squares Field + Seed-Averaged Matching Bank

Authors: ikgm | votes 0 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/734731

First of all, thanks to ROGII and Kaggle for a genuinely fascinating competition, and congratulations to the winners. I finished 2002nd on the public LB and 142nd on private (6.892 public / 7.906 private), one of the larger climbs in the shake-up. My solution is a classical GR-matching engine plus two physics/statistics stages on top. Below is what worked, what didn't, and the measurements behind the final choice.
## TL;DR
• Base engine: a particle-filter style GR/typewell sequential matcher (128-seed decoder ensemble + selector + smoothing), plus small 1D-CNN correction legs (dilated Conv1d + cross-attention to the typewell, 100 checkpoints).
• Surface least-squares field: TVT + Z is a smooth geological surface. Solve it by sparse least squares from all training wells plus the test prefixes, level it on the prefix, and inject it into the base behind a spread gate. Biggest single lever: offline 7.44 to 7.24.
• Deploy-noise seed averaging: the only randomness left at deploy time was one jackknife draw. Averaging 4-6 redraws is a zero-parameter variance reduction. Direct LB proof: single-draw bullet scored public 7.346; the identical construction with seed averaging scored 6.928.
• GR common-error arm: the position of the matching-curve peak (not the match quality) carries a per-row correction. Design-averaged over 1344 segment configurations. Offline 6.96 to 6.85.
• Validation: 5-fold GroupKFold x 5 fold-seeds on 772 wells, pooled row RMSE, sign tests over 24 independent cells, shuffle-null controls, and a 148-well Monte Carlo. We measured the public LB to be a random ~26% sample with a paired-delta noise sd of ~0.22 ft, so public differences under 0.2 were never allowed to decide anything.
## The surface least-squares field (the biggest lever)
Within a well, TVT = S(x,y) - Z + c holds to 0.01 ft, so D = TVT + Z sampled along every well is a smooth geological surface. We solved S directly:
- Observations: D at every row of the 773 training wells, plus the prefix rows of the test wells.
- Model: bilinear grid (800 ft cells) + one constant per well + Laplacian smoothing, solved by sparse least squares. No GR, no typewell, no formation columns.
- Leveling: the constant for a test well is fit on its prefix with exponential weights (tau = 800 rows, heavier near the evaluation zone).
- Read-out: E = S - Z + c is a GR-free prediction of the whole evaluation zone.
E alone is weak (~11 RMSE) but decorrelated from the matcher, so injection pays: new = base + 0.20 * gate * clip(E - base, +-40 ft). The gate is essential: re-solve the surface 8 times on 60% donor subsamples and use the spread of E across replicates to flag wells where the field extrapolates into empty space (gate = clip(1 - spread/16, 0, 1)). Without the gate half of the gain disappears; without the cap the stage explodes.
This is essentially the same object as the XY-neighbor channels in the 1st place solution, and the same stage the 10th place writeup measured and dropped. We saw the same tension (CV liked it, public did not) and kept it because the mechanism is physical and every internal control was clean. On private that call was worth roughly -0.2 to -0.3.
## Deploy-noise seed averaging (a free -0.4 on the LB)
We audited where randomness actually survives at deploy time. The fold split does not (hidden test wells are never donors, so the main solve is deterministic); the only random object left is the jackknife draw behind the spread gate. Offline, identical configs moved 6.88 to 7.16 across draws, i.e. pure gate-estimation noise, and it must exist on the hidden set too.
Fix: reuse the main solve, redraw the jackknife 4-6 times, average the final predictions. Zero fitted parameters, Jensen guarantees the direction. LB proof: SJ (single draw) scored public 7.346; SK = SJ + averaging scored 6.928. If you deploy a single draw you are silently playing that lottery.
## GR common-error arm
On hard wells the matching quality is uninformative (several alignments look equally good), but the position of the matching-curve peak drifts coherently when a well's GR carries a systematic bias against the typewell. We turned that into a row-level correction: a design average over 1344 segment configurations (segment counts K in {2,3,4,6,8,12} x window/normalization variants), softmax-weighted by match sharpness, plus a wide-window (+-12 ft) argmax term that only acts beyond the +-4 ft core. Offline 6.96 to 6.85 with 24/24 sign cells and shuffle-null P = 0.000.
## Results ladder (offline 772-well pooled / public / private)
| bullet | offline | public | private |
| --- | --- | --- | --- |
| bank + NN legs | 7.67 | 6.995 | 8.275 |
| + surface field (row-level dose) | 7.19 | 6.920 | 8.074 |
| + learned dose gate + veto + gain | 7.07 | 6.924 | 7.981 |
| + drift gain, single seed (SJ) | 7.02 | 7.346 | 8.138 |
| SJ + seed averaging (SK) | 6.96 | 6.928 | 7.938 |
| + GR common-error arm (SN) | 6.85 | 6.924 | 7.979 |
| SN + seed averaging (SO, final) | 6.85 | 6.892 | 7.906 |

The offline-to-private ordering is nearly monotone while the public column is noise; SJ's 7.346 is the single-draw lottery, not a construction defect.
## What didn't work (the expensive lessons)
- Raw injection of a neighbor dip field: poison in 12 independent attempts. The same information helped when injected as a smooth solved field (the surface stage above). Fixed-function doses of noisy priors are the problem, not the prior itself; the gold solutions that won fed the same objects to a network as input channels instead.
- A -0.056 lever that passed every statistical test and was an oracle: it used formation-surface columns that exist only in the train files (the test header is MD,X,Y,Z,GR,TVT_input). Statistical validation does not check whether your inputs exist at deploy time. Check the test header first.
- Learned emission/decoder replacements (TCN, cross-attention, trajectory transformers): six gates, six rejections. The residual error is a per-segment two-way choice (the +-15 ft aliasing), which per-row features cannot see.
- Candidate rerankers over decoder bundles: oracles said about -1.1 ft was sitting inside the bundle; no truth-free selector ever recovered it.
- A 2D (TVT x MD) heatmap U-Net leg, added late: passed its coverage diagnostic but contributed only about -0.03 in the blend. Post-competition backbone experiments (custom vs ResNet34 vs EfficientNetV2-S/L at equal budget) showed the pretrained backbones help exactly in the worst decile - but the real gap to the gold zone was synthetic pretraining data and coherent whole-well decoding, not capacity.
## What we would do differently (after reading the gold writeups)
1. Build a synthetic well generator early - invent the surface, re-render the GR. It is the common foundation of nearly every gold solution and the reason their CVs were trustworthy around 5.0.
2. Decode the whole well as one coherent path (DP expectation / forward-backward / trajectory banks) instead of row-independent read-outs.
3. Diversify the reference: the well's own prefix and sibling laterals sharing the typewell. We diagnosed the single-typewell degeneracy and still never widened the reference side.
Most of the experimentation was run with a coding agent (Claude); every adopted change had to pass the acceptance battery above, and that discipline - not any single model - is what survived the shake-up. Thanks for reading, and questions are welcome.
