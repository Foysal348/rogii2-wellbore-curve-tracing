#  53rd Place - Another GPT5.6 Sol - Yolo

Authors: Y. Kim | votes 4 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733234

I joined the competition relatively late, with about four weeks remaining. The problem initially looked manageable, the dataset was not especially large, and I planned to make extensive use of AI agents. I therefore expected that earning a medal would be fairly straightforward.

In practice, this problem behaved very differently from the machine-learning problems I was familiar with. Progress on local validation often failed to transfer, and I eventually fell to around 1,800th on the Public LB. It was much harder than expected to keep going without giving up. I was able to finish the competition thanks in large part to the ideas, code, and discussions shared by the community. I am sincerely grateful to everyone who contributed.

## Research process

This solution was developed through a **human-directed auto-research loop**. The early phase used **GPT-5.6 sol at Max reasoning effort** to explore a wide range of model families and establish reproducible baselines. Max consumed a great deal of usage, however, and did not appear to provide a large practical advantage over xhigh for this research loop. I therefore switched to **xhigh reasoning effort** for the later phase, which focused on failure analysis, runtime, validation stability, and final aggregation. All code in the project was written through **Codex**.

The user set the major directions and supplied many of the observations that changed the research path: GR and TVT should both be treated as noisy; typewell and horizontal GR can have different sensor responses; `TVT + Z` is smoother than raw TVT; long wells need special attention; learned likelihoods should be weak and well regularized; and ensembling should wait until the individual models were mature. The agent translated those directions into experiments, implemented them, inspected the worst wells, and retained both successful and failed runs.

The loop was simple:

1. define one falsifiable change;
2. evaluate it on a fixed CV track;
3. inspect global RMSE, folds, and failure cohorts;
4. promote, refine, or reject it before starting the next branch.

This process produced thousands of recorded experiments. That breadth was useful early, but it also created a major risk: repeatedly choosing small gains on the same OOF data eventually overfit the validation set. Controlling that risk became part of the solution.

## Validation

Three validation tracks were used during the competition:

- **Early three-fold CV** was a well-level split used for rapid signal and model-family screening.
- **Public-notebook five-fold CV** reproduced a published GroupKFold setup. It enabled direct comparison with public approaches, but some spatial surface features were transductive across OOF folds, so it was not treated as the final generalization estimate.
- **Final typewell-grouped five-fold CV** placed all horizontal wells sharing the same canonical typewell curve in the same fold. This was the final model selection track.

All reported CV values are global suffix-row RMSE: predictions from all held-out wells are concatenated before one RMSE is calculated. Scores from different tracks are shown as historical checkpoints, not as exact parent–child deltas.

## Model lineage

### 1. Signal-processing baselines

The first goal was to determine how much information could be recovered from GR without a complex learned model.

| Model | CV | Public LB | Private LB | Main idea |
|---|---:|---:|---:|---|
| Last-known TVT | 15.9099 | — | — | Copy the final known TVT through the suffix. |
| Kalman TVT | 13.2367 | 13.693 | 13.330 | Smooth noisy local TVT movement with a state-space model. |
| Surface SVD | 12.5109 | 13.062 | 12.440 | Represent structural-height paths with a low-rank basis and predict their coefficients. |
| CWT range | 12.3402 | 12.791 | 12.299 | Match multi-scale GR level and derivative patterns over a range of TVT offsets. |
| CWT with prefix offset | 12.1973 | 12.355 | 12.161 | Estimate the typewell-to-horizontal GR level shift from the known prefix before matching. |
| Delta-TVT | 11.9498 | 12.429 | 11.889 | Predict local TVT change rather than absolute TVT. |
| Robust motif model | 11.7939 | 11.607 | 11.237 | Match persistent GR motifs across scales instead of isolated peaks. |

These experiments established four facts that remained important:

- typewell GR requires per-well calibration;
- missing GR must remain visible to the model;
- TVT is not necessarily monotone;
- path shape and absolute depth registration are separate problems.

SVD, transformers, bin-softmax regression, global Viterbi or beam search, DTW, and landmark fitting could all produce plausible paths. They were not strong enough because the main difficulty was selecting the correct GR registration, not generating a flexible path.

### 2. From one path to a particle posterior

Particle filtering was the first large improvement. The pipeline first created a bank of smooth cubic-Bezier paths anchored at the last known TVT. A particle state then represented residual offset and local rate around the selected backbone. Every 64-row block propagated those states and weighted them by the agreement between expected typewell GR and observed horizontal GR.

Two terms recur below:

- **FFBS** is forward-filtering backward-smoothing. It allows later suffix GR to revise earlier particle states without fixing the unknown endpoint.
- **ESS** is effective sample size. Low ESS indicates that the posterior has collapsed onto very few trajectories and that its correction is risky.

| Model | Track | CV | Public LB | Private LB | Change |
|---|---|---:|---:|---:|---|
| CWT five-fold replay | Public 5-fold | 12.3153 | 12.385 | 12.245 | Search endpoint offsets from -128 to +128 ft using continuous-wavelet features of GR level, slope, and curvature. Fit search policy only on the other folds. |
| Bezier fixed-lag PF | Early 3-fold | 9.4734 | 10.516 | 9.984 | Replace one endpoint shift with a smooth path bank, then estimate offset and rate with a limited-lookahead PF. |
| Bezier/FFBS confidence gate | Public 5-fold | 9.3744 | 9.097 | 9.657 | Use full FFBS and balance absolute GR error with centered within-block GR shape. Scale the correction from ESS and Bezier-path confidence. |
| Prefix-FIR calibration | Public 5-fold | 8.9421 | 9.371 | 10.232 | Fit a ridge finite-impulse-response filter on the known prefix to transform typewell GR into the horizontal sensor's level, scale, and local response. Mix it into the likelihood at weight 0.425. |
| Joint-FIR PF | Public 5-fold | 9.1999 | 8.875 | 9.731 | Run PF once, give only its best-matching suffix rows a small pseudo-weight of 0.10, refit the FIR while anchoring it to the prefix coefficients, and run PF again. No suffix TVT label is used. |
| Equal likelihood subset | Public 5-fold | 8.9258 | 8.904 | 9.537 | Average a cross-fitted subset of four likelihoods: block rejection, Pair-HMM with insert/delete states, Drop-DTW with unmatched-row skips, and joint FIR. Avoid continuous blend-weight tuning. |
| Diverse seven-path LightGBM | Public 5-fold | 8.5009 | 8.148 | 9.152 | Learn a residual correction from seven different paths, including CWT, FFBS, GR motifs, Pair-HMM, and PF variants. |
| Common-delta LightGBM | Public 5-fold | 8.3277 | 8.238 | 9.296 | Convert nine paths to the same anchor-relative delta-TVT coordinates before fitting a regularized residual LightGBM. |

The FIR results were especially informative. Prefix calibration greatly helped some hard wells but damaged easy wells when applied unconditionally. The joint version was safer because suffix GR could update the transfer function only after a plausible first path had been found.

### 3. The failure that changed the research protocol

An adaptive PF composite reached CV **6.5544** but scored **9.619** on public LB and **9.804** on private LB. It was not one clean model. It was a long decision list containing alternate PF dynamics, endpoint corrections, pseudo-start tests in the prefix, length and missingness cohorts, and rare hard switches. The final switch affected only the top 0.3% of wells by a particle-lineage diagnostic.

There was no suffix leakage and the metric was correct. The problem was adaptive validation overfitting: the lineage contained 76 recorded positive steps, 58 smaller than 0.05 ft. The pooled RMSE improved, but the gain was concentrated in a small number of wells and did not transfer.

After this failure, candidate models were also checked for fold consistency, well-bootstrap confidence, largest-win concentration, worst-well regression, seed sensitivity, and agreement between local and Kaggle inference graphs. The final typewell-grouped folds were introduced during this reset.

### 4. CUDA PF and learned GR likelihood

The full PF was too slow for broad validation. Its two-pass, 512-particle, five-seed FFBS computation was therefore batched by well length and moved to a single GPU. Later models reused the same PF graph instead of recomputing it.

| Model | Grouped CV | Public LB | Private LB | Change |
|---|---:|---:|---:|---|
| CUDA PF replay | 8.1466 | — | — | Reproduce the CPU model with a batched single-GPU FFBS implementation before further tuning. |
| Split-cap PF | 7.5073 | 8.235 | 9.147 | Cap the first FIR-calibration pass at 40 ft but allow 48 ft in the final pass, preserving calibration stability while recovering long-well drift. |
| GR-likelihood MLP | 7.3220 | 7.929 | 7.939 | Replace part of the manual block cost with a small model over 13 features: raw and derivative correlation, absolute and centered errors, trend and curvature agreement, coverage, and signal scale. Train against 16 hard offset negatives using a Brier loss, feature dropout and noise, and consistency regularization. |
| Multi-view likelihood MLP | 7.3021 | 7.897 | 8.020 | Train and infer on small affine perturbations of horizontal GR, typewell GR, and MD. Average six views across five PF seeds. |
| Spatial-prior correction | 6.4065 | 7.213 | 7.136 | Use a weak neighboring-well structural estimate only through a bounded MLP correction whose strength depends on endpoint uncertainty and suffix length. |

The learned likelihood was deliberately small. It reweighted evidence already available to the PF instead of directly generating an unconstrained TVT path. Larger networks and stronger targets tended to become overconfident about ambiguous GR matches.

### 5. PathStack, moving least squares, and segment registration

In **PF-MLS**, MLS means **moving least squares**. A spatial-gradient MLS model used nearby training wells to reconstruct a smooth local structural surface. It was weak by itself, but its broad trend errors differed from those of the current-well PF.

PathStack combined this diversity without selecting one complete model per well. It used nine inference-valid candidate paths, including several PF paths, deterministic and landmark paths, spatial surface models, MLS, and last-known TVT. During training, the true residual produced a soft target indicating the most useful bounded correction in each 128-row segment. A shallow LightGBM learned that target from GR quality, geometry, typewell residuals, and path disagreement. The oracle target was never used at inference.

A second correction stage then examined **local GR registration**. The suffix was divided into broad windows, the current path was shifted over a narrow TVT offset grid, and each shift was scored by its implied typewell-to-horizontal GR agreement. The resulting offset posterior supplied both a correction and its uncertainty.

| Model | Grouped CV | Public LB | Private LB | Change |
|---|---:|---:|---:|---|
| PathStack with PF and MLS teachers | 5.4957 | 6.763 | 7.088 | Add PF-surface and spatial-MLS paths to a 104-feature soft-segment LightGBM. Limit the output correction to 1 ft, scale it by 0.4, smooth over 1,001 rows, and warm it in over 768 ft. |
| Reliability-scaled PF-MLS | 5.4394 | — | — | Scale the correction from prefix match margin, suffix GR coverage, phase dispersion, Z span, and proposed correction magnitude. Bound the final strength to 0.5–3.0. |
| Full-chain smoothing | 5.3431 | — | — | Smooth the complete new-minus-parent correction with a cubic 1,001-row Savitzky–Golay filter, set it to zero at the anchor, and apply a 768-row warm-up. |
| Four-window registration | 5.3038 | — | — | Replace a terminal-only offset with four tied suffix windows and scale their shared correction using posterior spread and phase agreement. |
| Phase-and-slope controller | 5.2938 | 6.583 | 7.151 | Add the direction of offset drift across eight segments, separating persistent register movement from noisy disagreement around zero. |
| Wider posterior variants | 5.241–5.244 | 6.620–6.635 | 7.190–7.211 | Broaden or sharpen offset support and correction amplitude. CV improved, but larger corrections amplified GR aliases on LB. |
| Gap/length fallback | 5.2288 | 6.604 | 7.218 | Use the wider correction only when the suffix exceeds 3,750 rows and contains at least ten consecutive missing-GR rows. |
| Segment-likelihood MLP | 5.2682 | 6.621 | 7.121 | Score 33 offsets from -16 to +16 ft in six segments with an eight-unit listwise MLP. Average five seeds, decode by posterior mean, and interpolate the segment offsets. |
| Multicue terminal controller | **5.1755** | 6.788 | 7.285 | Combine endpoint ratio, zero-centered attenuation, distance ramp, negative-trend recovery, and terminal-mean extrapolation. It improved every fold and bootstrap audit, but not either leaderboard. |

The strongest lesson from this branch was that smooth, bounded corrections were more reliable than flexible path selection. Missingness and length were also useful model inputs, not merely data-quality statistics.

### 6. Fold aggregation and final ensemble

Each outer fold produced a separately fitted controller for the same PF-MLS correction. At inference, five controllers therefore produced five correction scales. The strongest public checkpoint used the largest scale for each well and blended it with the simple gap/length fallback:

```text
anchor = 0.80 * maximum_controller_scale_output
       + 0.20 * gap_length_fallback_output
```

The maximum is taken over controller scales, not over row predictions. This anchor scored CV **5.2759**, public LB **6.574**, and private LB **7.170**.

The last step combined genuinely different model families rather than more seeds of the same model:

1. spatial-coordinate MLP;
2. pure particle filter;
3. PathStack LightGBM;
4. segment-likelihood MLP;
5. PF-MLS multicue controller;
6. maximum-scale PF controller with the gap/length fallback.

Their row-wise median was deliberately shrunk toward the strongest anchor:

```text
median6 = row_median(
    spatial_mlp,
    pure_pf,
    pathstack_lightgbm,
    segment_likelihood_mlp,
    pf_mls_multicue,
    anchor,
)

prediction = 0.70 * anchor + 0.30 * median6
```

The post-competition private scores made the aggregation trade-off clear:

| Aggregation | Grouped CV | Public LB | Private LB |
|---|---:|---:|---:|
| Mean of five fold controllers | 5.2942 | 6.583 | 7.151 |
| Maximum of five fold controllers | 5.2940 | **6.574** | 7.162 |
| Maximum 80% + gap/length fallback 20% | 5.2759 | **6.574** | 7.170 |
| Equal mean of phase, controller, and raw PathStack paths | 5.2766 | 6.636 | 7.080 |
| Row median of five distinct model families | 5.3534 | 6.728 | **7.012** |

The median limited failures unique to one model family, while the 70% anchor weight prevented the diverse but weaker components from moving easy rows too far. The expensive PF path was computed once and shared by all downstream components, keeping the ensemble within the Kaggle runtime limit.

## Main conclusions

The private leaderboard separates genuine advances from validation or public-LB overfitting more clearly than the public scores did.

**Changes that transferred:**

- The early signal-processing lineage was reliable. Kalman, SVD, CWT, prefix-offset CWT, delta-TVT, and the motif model all retained their ordering reasonably well on private LB. For example, CWT had CV 12.340 and private 12.299, while prefix calibration reached CV 12.197 and private 12.161.
- Moving from the motif model to particle tracking was a real structural gain: private RMSE fell from 11.237 to 9.984 with the Bezier PF and to 9.657 with FFBS confidence control.
- Learning the GR likelihood was one of the largest genuine improvements. The split-cap PF scored 9.147 private, while the small likelihood MLP reached 7.939. Adding the bounded spatial prior improved it further to 7.136.
- Cross-family diversity was the strongest late-stage signal. The five-family row median had a worse public score than the controller anchor, 6.728 versus 6.574, but the best private score, 7.012 versus 7.170.

**Changes that were overfit or too weak:**

- Fixed prefix-FIR mixing improved CV to 8.942 but worsened private LB to 10.232, below the preceding FFBS model's 9.657. The sensor-calibration idea was valid, but the fixed 0.425 strength was not robust. Joint FIR recovered part of the loss at 9.731 but still did not beat FFBS privately.
- The common-delta LightGBM improved CV over the diverse seven-path model, 8.328 versus 8.501, yet private LB worsened from 9.152 to 9.296. Preserving algorithmic path diversity mattered more than the extra CV gain.
- The adaptive PF composite was the clearest overfit: CV 6.554 became private 9.804. Its many small OOF-selected rules did not generalize.
- Multi-view MLP tuning reduced CV and public LB slightly, but private LB worsened from 7.939 to 8.020. The base learned likelihood was meaningful; the affine-view refinement was not.
- Most late PF-MLS controllers optimized the same OOF population too heavily. PathStack scored 7.088 private, while the phase-and-slope controller scored 7.151, the gap/length fallback 7.218, and the lowest-CV multicue controller 7.285. Their CV improvements were not private improvements.
- Public-LB optimization also misled the final controller choice. The fold maximum and 80:20 anchor tied at public 6.574, but their private scores, 7.162 and 7.170, were worse than the simple fold mean at 7.151.

Overall, the robust core was prefix-anchored GR alignment, particle uncertainty, a small learned likelihood, a bounded spatial correction, and aggregation across genuinely different model families. Fine-grained controller tuning and rare cohort rules mainly optimized CV or the small public partition. The final 70:30 hedge improved the anchor privately, but the retrospective result shows that it still placed too much weight on the public-optimized controller.

The absolute CV calibration also deteriorated over time. Early signal models were usually within about 0.1 ft of private LB, whereas PathStack had a CV-to-private gap of 1.592 ft and the multicue controller a gap of 2.110 ft. Typewell grouping removed one source of leakage, but it could not undo repeated model selection on the same 773 wells or fully reproduce the hidden-well distribution. Late CV remained useful for controlled comparisons, not as an unbiased estimate of the final score.

## Final result

| Final checkpoint | Grouped CV | Public LB | Private LB |
|---|---:|---:|---:|
| Strongest public-LB anchor | 5.275882 | **6.574** | 7.170 |
| Lowest and most stable CV | **5.175466** | 6.788 | 7.285 |
| Best retrospective private score: five-family median | 5.353377 | 6.728 | **7.012** |
| Officially selected 70:30 robust ensemble | 5.273726 | 6.590 | 7.122 |

The officially selected 70:30 ensemble achieved a private RMSE of **7.122 ft** and finished **53rd**. Once every private score became visible, the unselected five-family median was better at **7.012 ft**. The hedge was therefore safer than the public-LB anchor, but not conservative enough toward model diversity.

**Final submission code(Private LB 7.122)**: [https://www.kaggle.com/code/ywkim22/rogii-final-anchor70-median6-v1](https://www.kaggle.com/code/ywkim22/rogii-final-anchor70-median6-v1)