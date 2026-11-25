# From GR Events to Structural Landmarks

Authors: Enai | votes 0 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733549

The short version: my selected Kaggle submission was my first classical spatial
contact-spline model, which scored in the 13.x range. None of my later neural
models beat it, but my final research program substantially changed my
understanding of the problem.

I started by treating gamma ray (GR) as a signal from which a sufficiently
strong sequence model might reconstruct true vertical thickness (TVT). I ended
by treating GR as something more subtle: an ordered log of rock-response events
that can provide intermittent correspondence evidence, but not a unique map of
structural position.

That led me from a GR-only relative coordinate model in Experiment 12 to a
multimodal Typewell landmark and road model in Experiment 13.

This writeup explains that transition, what worked, why evaluation became hard,
and why I chose not to claim a final Experiment 13 model.

## Competition result

I made 20 completed submissions.

- Best public score across my submissions: **13.018**.
- Best private score across my submissions: **13.592**.
- These occurred on different submissions.
- My Experiment 12 neural submission scored **24.058 public / 24.966 private**.
- The submission selected for final Kaggle scoring was my first contact-spline
  model, with a **13.x** score.

The 13.x submissions came from my earlier contact-spline family. None of the
later neural structural models was promoted to a competition submission.

The competition has ended. The private leaderboard is still preliminary pending
Kaggle's verification, so I am not claiming a finalized rank here.

## The idea I had to unlearn

GR is a local measurement of natural gamma radiation around the borehole. It is
often related to lithology, and a sequence of GR readings contains real
geological information: peaks, valleys, transitions, broad shapes, repeated
patterns, and intervals with weak contrast.

It is tempting to think that this sequence is a hidden coordinate system. If two
GR shapes look similar, perhaps they occupy the same TVT interval. If a model
sees enough context, perhaps it can infer the TVT direction and continue the
trajectory.

My experiments showed why that is not generally true.

GR does tell me something about the local rock response. It does **not** uniquely
tell me:

- where that event sits in structural coordinates;
- whether TVT is increasing or decreasing along the horizontal well;
- the local dip and deformation;
- which copy of a repeated pattern I am seeing;
- whether a Typewell motif should be shifted, stretched, locally deformed,
  traversed in reverse order, or partly skipped to match the horizontal well.

The most useful way I found to say it is:

> GR is an ordered log of local geological events, not a unique map of the
> well's structural path.

## Experiment 12: can GR alone predict a relative TVT field?

Experiment 12 was a deliberately pure test. The model received normalized
horizontal-well GR and a usable-data mask. It did not receive Z, MD, TVT,
Typewell, well identity, or an absolute coordinate.

Instead of predicting independent row pairs, it predicted one continuous TVT
coordinate field over an 800-row window. Pairwise changes derived from that
field are automatically consistent inside the window. I then fused overlapping
fields and integrated the result from the known prefix.

This worked better than the idea might sound. The model learned useful local
shape. My strongest five-well development result reached:

- 9.749-ft pooled suffix RMSE;
- 9.359-ft macro RMSE;
- 7.557-ft MAE;
- +2.529-ft mean signed bias.

But those five wells were a repeatedly inspected development monitor, not final
validation. I never opened `combined16` for Experiment 12, and the Kaggle score
was much worse than the monitor.

### The failure was slow drift, not random noise

The model's local changes could look reasonable while small signed errors
accumulated over thousands of rows. The reconstructed trajectory would slowly
bend or drift onto the wrong path.

Changing model size, receptive field, padding, overlap phase, reversal,
long-span losses, and Z-derived branches taught me a lot, but did not remove the
core ambiguity.

**Small Local Errors Accumulate into Large Structural Drift**

*Experiment 12 drift diagnostic. Locally plausible signed changes can integrate
into large, slowly varying structural errors across the suffix. This is a
diagnostic checkpoint view, not the final competition result.*

Then I ran the experiment that changed my direction.

## The identifiability test

I took more than 1.7 million target-blind GR windows from 752 wells. For each
query, I retrieved a similar GR shape from another well. Only after retrieval
did I inspect whether the TVT trajectories were actually similar.

Compared with random different-well matches, nearest GR matches improved:

- motion difference by only 8.3%;
- bend difference by only 7.2%;
- internal trajectory mismatch by only 8.8%.

Most importantly, motion-sign agreement was **51.15%**, compared with **49.90%**
for random matches. Adding a few observed-prefix geometry descriptors moved it
only to **51.23%**.

Similar GR shapes could correspond to different TVT paths.

This did not mean GR was useless, and it did not prove that no sufficiently
powerful GR-only model could ever do better. It meant that raw cross-well GR
similarity contained remarkably little information about the corresponding TVT
motion, and I found little evidence that simply adding more capacity to the same
GR-only formulation would resolve the ambiguity.

I needed a reference against which the sequence could be localized.

## Why I moved to the Typewell

The same-ID Typewell provides a reference GR curve indexed directly by TVT.
When sampled along the true path, it was clearly related to horizontal-well GR:

- pooled suffix correlation: 0.860;
- median per-well correlation: 0.755;
- median suffix coverage: 69.71%.

But it was not a pointwise oracle. Some wells had weak correlation even with
good coverage. Horizontal-well GR could be noisier, sharper, shifted, stretched,
locally deformed, traversed in the opposite TVT direction, or missing local
extrema.

**Same Reference, Different Identifiability: Typewell GR Is Evidence, Not an
Oracle**

**Strong Typewell and Horizontal-Well GR Agreement**

**Weak Typewell and Horizontal-Well GR Agreement**

*The same reference mechanism can produce very different identifiability. In
the left diagnostic, the same-ID Typewell follows much of the horizontal-well
GR structure. In the right diagnostic, substantial Typewell coverage still
does not produce reliable agreement. These retrospective plots use true TVT to
show the relationship; they are not blind localization results.*

This suggested a two-stage problem:

1. Find several plausible Typewell positions for each informative
   horizontal-well region.
2. Connect those local candidates into globally coherent structural roads.

A structural quantity that became useful in this work was:

`R = TVT + Z`

In the training data, I found relationships of the form:

`TVT + Z = S_contact + K_contact`

where `S_contact` is a geological contact surface and the relevant
`K_contact` is associated with the contact and its master-Typewell
relationship.

I did not use EGFDU or the other formation-top columns as ordinary inference
features. Those columns are train-only, and through the structural relation
above they are also algebraically entangled with the target.

## Experiment 13: probability factors, landmarks, and roads

My early classical matching tests failed. I could not find one blind motif
scale that reliably separated truth from controls. That was important: I did
not assume a landmark existed in every window and jump directly to a larger
neural matcher.

An oracle study showed that sparse correct anchors could reconstruct the
structural path well. With true anchors every 100 ft and endpoint support,
interpolation RMSE was about 3.325 ft across 757 development wells. Without an
endpoint, open tails failed badly. This was a ceiling, not a detection result.

I then trained a local probability factor over possible Typewell positions.
The factor could preserve multiple separated modes. That mattered because the
mean of two plausible positions can be an implausible position with little
probability mass.

My strongest balanced local-factor reference had:

- exact NLL 3.139;
- 67.60% probability mass within 5 ft of truth;
- 95.70% rank-2 persistence.

These were held-out Dev40 window metrics, but they were still local,
teacher-forced metrics. The checkpoint was not a complete decoder.

## The unpublished Phase 11.11 model

Phase 11.11 was my most complete learned factor model, but it remained an
internal experiment. It was never run on the competition test set, submitted to
Kaggle, assigned a public or private leaderboard score, or published as a
finished method. Every result in this section is from fit data or the held-out
40-well development fold, Dev40.

### Architecture

The model did not directly regress one TVT value. It predicted a two-dimensional
probability factor describing several possible Typewell positions along a
horizontal-well interval.

Each example contained 1,025 horizontal-well rows:

- 128 observed causal-history rows;
- 897 prediction rows;
- 129 native output anchors, spaced every eight rows;
- 301 candidate TVT cells per anchor, spaced every 0.5 ft.

The native output therefore had shape `[batch, 129, 301]`. History rows were
excluded from the loss and evaluation.

The horizontal-well input had three channels: GR missingness, normalized raw
GR, and a seed marker. Its encoder used a width-128 convolutional stem,
depthwise-separable residual blocks, and three learned/average downsampling
stages from 1,025 rows to 129 anchor descriptors. The Typewell input contained
normalized Typewell GR and its seed marker. A separate width-128 encoder used
seven residual dilated-convolution blocks to produce descriptors over the 301
candidate cells.

At every anchor/cell pair, the model combined:

- horizontal-well and Typewell descriptors;
- their elementwise products and absolute differences;
- eight learned similarity maps;
- an eight-channel teacher-history encoding;
- an eight-channel relative-structure encoding.

This produced 152 pairwise evidence channels. A pointwise nonlinear
`152 -> 64 -> 32` mixer then fed a three-level two-dimensional U-Net with
32/64/128/256 channels, skip connections, GroupNorm, and GELU. The final layer
produced one logit for each of the 301 candidate cells at each native anchor.

The relative-structure map was target-free within a window:

`relative_R = 0.5 * (cell - q) + Z[row] - Z[0]`

where `q` was the current candidate-grid center. The history map encoded known
past positions as narrow Gaussian traces. Keeping these as separate context
encoders let the network compare local GR evidence with both prior path history
and the structural coordinate `R = TVT + Z`.

### From GR evidence to multimodal structural roads

The trained factor model and the proposed decoder formed this pipeline:

```text
TRAINED PHASE 11.11 FACTOR MODEL

[HW GR + missingness + seed]       [Typewell GR + seed]
              |                              |
              v                              v
 [HW encoder: 1,025 -> 129]        [Typewell encoder: 301]
              |                              |
              +------- [pairwise GR evidence]
                                      |
[teacher-history map] -> [history encoder]   |
[relative-R map]      -> [relative-R encoder]|
                                      |
                                      v
                         [152-channel evidence grid]
                                      |
                                      v
                           [three-level 2D U-Net]
                                      |
                                      v
                    [129 x 301 multimodal probability factor]

PROPOSED DECODER - NOT TRAINED END TO END

                    [multiple local modes and corridors]
                                      |
                                      v
                    [persistent roads + retained alternatives]
                                      |
                         +------------+------------+
                         |                         |
                         v                         v
               [confident support]       [unresolved evidence]
                         |                         |
                         v                         v
            [bounded interpolation in R]        [abstain]
                         |
                         v
                    [TVT = R - Z]
```

The upper half was the learned Phase 11.11 probability model. The lower half
was the intended structural decoder and abstention policy, which remained a
separate, unfinished stage.

### Eight-view training and loss

Each physical training example generated eight supervised views: two views at
the base candidate-grid center and six shifted views at +/-2, +/-5, and +/-10
ft. The views varied raw versus smoothed GR and the amount of teacher-history
conditioning. All retained the same physical target, seed, and row identity.

The supervised term was sparse-neighbor cross-entropy. The true cell received
weight 1.0 and its immediate left and right neighbors received weight 0.2 each,
with edge renormalization. This avoided treating a half-foot neighboring cell
as completely unrelated while preserving a sharp local target.

Two consistency terms connected the shifted views after alignment in absolute
TVT:

- conditional Jensen-Shannon divergence between neighboring views;
- discrepancy in the probability mass shared by aligned views.

Each complete auxiliary bundle was adaptively scaled toward 5% of the detached
supervised loss, with a scale cap of 10. It was not 5% per pair. All eight views
were supervised equally and consistency gradients were symmetric.

Training used 43,633 stride-64 fit frontiers, 436,224 parent exposures, and
3,489,792 supervised view exposures. AdamW ran for 1,704 updates over ten
epochs, with cosine learning rate decay from 0.003 to 0.0003. Internal compute
used BF16, while logits, loss, gradients, and optimizer state remained FP32.
The run used exactly one compiled training graph and one padded validation
graph, with zero graph breaks, OOMs, or retries.

The original run completed validation through milestone M17 and disappeared
during M18 validation. An exact-M17 resume produced M18-M20, but that tail was a
numerically divergent replay rather than a bitwise continuation. The selected
midpoint M10 result preceded that interruption.

### Native probability results

M10, at update 852 and halfway through training, was the best balanced
checkpoint. It was not the final checkpoint and was not promoted as a complete
model.

| M10 metric | Conditional Dev40 windows | Observed-prefix first window |
|---|---:|---:|
| Exact NLL | 2.792 | 2.786 |
| Probability mass within 5 ft | 75.06% | 74.16% |
| Relative mass within 5 ft | 86.24% | 84.82% |
| Rank-1 target corridor | 85.57% | 84.31% |
| RPS | 0.0114 | 0.0120 |
| Hard low-mass gap | 3.35% | 2.59% |

Across the two evaluation modes equally, M10 reached exact NLL 2.789, 74.61%
mass within 5 ft, 84.94% rank-1, and RPS 0.0117. Relative to the preceding Phase
11.10 M5 reference, it improved equal-mode NLL by 3.7% and rank-1 by about 1.71
percentage points while losing 0.27 percentage points of 5-ft mass.

Different nearby milestones exposed a real selection tradeoff. M9 was strongest
on signed-offset NLL. M11 raised equal-mode 5-ft mass to 76.63% but weakened
probability calibration and signed robustness. Later milestones increasingly
concentrated probability on easy anchors while NLL, RPS, hard gaps, tail errors,
and per-well reliability worsened. After M10, lower training loss was not better
held-out probability quality.

### Selective anchor results

The corrected prediction-only evaluation covered all 5,194 conditional Dev40
windows and exactly 113 prediction anchors per window, for 586,922 overlapping
anchor instances. Acceptance was ranked target-blind using top-corridor mass.

| Accepted conditional anchors | Within 5 ft | More than 10 ft wrong | Anchor RMSE |
|---:|---:|---:|---:|
| 25% | 99.744% | 0.001% | not selected for reporting |
| 50% | 98.185% | 0.217% | 2.167 ft |
| 100% | 86.508% | 4.874% | not selected for reporting |

At 50% acceptance, M10 also had 1.632-ft MAE, -0.228-ft bias, 3.979-ft P95
absolute error, and 6.030-ft P99 absolute error. On the observed-prefix first
window from each Dev40 well, 50% acceptance placed 98.894% of anchors within 5
ft and 0.044% more than 10 ft away.

These were strong local statistics, but the conditional windows overlapped and
used truthful history. They were neither deduplicated path errors nor generated
rollout results. Smoothness was also not sufficient evidence of correctness:
later checkpoints produced some very long accurate segments, but also localized
smooth wrong runs as long as 31 anchors.

### Oracle-reset reconstruction

An adjacent-window oracle test asked whether accepted M10 anchors could support
structural reconstruction if every later factor was reset with true suffix
history and a true-centered candidate grid. At 50% anchor acceptance,
interpolation in `R = TVT + Z` reached:

- 2.797-ft RMSE and 2.100-ft MAE;
- 0.842% of rows more than 10 ft wrong;
- 90.62% outer-span coverage.

That result was optimistic. The median maximum anchor gap was 761 rows and the
largest was 913 rows. Enforcing a 64-row maximum interpolation gap reduced
coverage to 45.51%, with 2.231-ft RMSE. Accepting every anchor gave full
coverage but worsened RMSE to 4.796 ft and more-than-10-ft exposure to 5.283%.
Interpolating structural R was consistently about 0.41-0.50 ft better than
interpolating TVT directly.

### Decoder idea

The model output was designed as evidence for a decoder, not as the final path.
The proposed decoder would:

1. Extract several local probability modes or corridors at each anchor.
2. Link compatible modes through births, deaths, splits, and merges into
   persistent candidate roads.
3. Preserve multiple roads when repeated GR motifs supported several plausible
   structural correspondences.
4. Rank roads using corridor mass, entropy, persistence, cross-view stability,
   history compatibility, and domain support.
5. Abstain where no road was sufficiently distinctive or stable.
6. Reconstruct piecewise `R = TVT + Z` between accepted anchors with bounded
   interpolation gaps, then recover `TVT = R - Z`.

The later formalized version treated protected ridges as decoder states and
used endpoint-first global piecewise-linear R scoring, predecessor
backtracking, and multiple retained paths rather than one greedy posterior
mean. This was intended to preserve multimodality and make uncertainty visible.

Phase 11.11 therefore produced a promising probability factor and a concrete
decoder design, not a finished solution. The decisive missing test was whether
the system remained safe when every new factor depended on its own generated
seed and history. The next sections explain why that distinction mattered and
why the resulting model remained unpublished and unscored.

## The evaluation trap

I eventually had several numbers that looked good but answered different
questions:

- **Teacher-forced windows:** is the local factor useful when centered with true
  history?
- **Overlapping windows:** does truth receive probability across many local
  views?
- **Oracle reset:** can accepted factors reconstruct a path if true history
  keeps resetting the model?
- **Best-of-set:** was a near-truth candidate available somewhere in the
  retained set?
- **Selective segments:** are the highest-ranked local branches accurate on the
  rows I accept?
- **Generated rollout:** does the decoder remain correct when it must consume
  its own previous decisions?

Only the last one was a real end-to-end test of the proposed decoder.

**A Multimodal Local Probability Factor Is Not a Decoded Path**

*Representative M10 fit-well diagnostic. The probability heatmap retains
multiple candidate corridors. This view is conditioned on true fit-well history,
and truth is shown only as a retrospective overlay. It demonstrates candidate
evidence, not causal rollout performance.*

This distinction became especially important in multimodal regions. On one
small multimodal subset, the top branch was within 5 ft only 57.89% of the time,
while one of the top two branches was within 5 ft 100% of the time. The factor
had useful information, but the selector was not reliably choosing the right
road.

## The honest rollout result

My first all-Dev40 generated-history rollout was the critical test.

The adaptive policies failed to complete the suffix safely. A compulsory
uniform path completed all wells and reached:

- 9.527-ft pooled RMSE;
- 7.080-ft median-well RMSE;
- improvement over the final-prefix baseline on 34 of 40 wells;
- **20.72% of rows more than 10 ft wrong**.

The first three numbers could support a positive story. The fourth number was
the reason I did not promote the model.

A structural decoder that spends roughly one fifth of its rows more than 10 ft
from truth still has too much large-error exposure for reliable downstream path
decoding, even if its average RMSE is respectable.

## Selective roads: promising, but unfinished

I next allowed the decoder to retain multiple roads and abstain when it could
not select safely.

On five fit-well pilots, the final selective road policy achieved:

- 26.23% selected suffix coverage;
- 2.555-ft RMSE on selected rows;
- zero selected rows more than 10 ft wrong;
- 97.71% candidate coverage.

However, three of the five wells received no selected path. Candidate coverage
also meant only that some retained candidate was near truth after labels were
opened; it was not blind selection accuracy.

**Selective Road Decoding: Safe Abstention Versus Partial Path Selection**

**Abstention Despite Multiple Plausible Road Families**

**Selective Piecewise Path from Retained Road Families**

*Both panels were generated target-blind and closed before labels were opened;
truth was added afterward for evaluation. The left well abstains despite many
plausible families. The right well receives a selected path over part of its
suffix. Together they show the central precision-versus-coverage tradeoff.*

The next planned phase was a 710-fit-well road-family resolver, followed by one
frozen Dev40 causal evaluation. I did not complete those phases before the end
of the competition. `combined16` stayed sealed for Experiment 13.

That is why there is no final Experiment 13 score. I had useful local evidence,
a failed honest rollout, and a promising low-coverage pilot, but not a frozen
decoder that earned a final validation run.

## Two side paths that clarified the problem

### Manual decoder exploration

Experiment 14 tested shifted views, confidence rules, Viterbi paths, dynamic
programs, beams, and regional voting on hard wells.

Shifted views made a near-truth candidate available very often. Oracle candidate
RMSE was roughly 2.25-2.98 ft across five hard wells, with 96.08-99.74% of rows
having a candidate within 5 ft.

But no blind selector put more than two of the five wells below 5-ft RMSE.

This gave me a clean diagnosis:

> Candidate availability was becoming solvable; blind road selection was not.

### High-precision local contacts

Experiment 15 tried a conservative local transfer method using nearby labelled
wells with compatible contact geometry.

On its one protected `combined16` evaluation, it achieved:

- 0.854-ft RMSE on selected rows;
- predictions on 11 of 16 targets;
- 704 predicted rows;
- five abstentions.

This was a real, strong result for a short local-contact specialist. It was not
a 0.854-ft complete-well model. When I broadened the geometry and replayed more
realistic horizontal events, failures appeared and exact eligibility on the
former `combined16` population fell to zero.

Again the tradeoff was precision versus coverage.

## Training and runtime work

Experiments 16 and 17 moved the structural factor system onto Kaggle T4 GPUs.
I built reproducible prepared caches, dual-T4 training, milestone retrieval,
validation workers, numerical parity checks, and dynamic dual-GPU inference.

I completed stable hero and eight-view training runs and qualified runtime
orchestration. I did not complete the matched structural evaluation needed to
promote the new checkpoints.

This was valuable engineering, but runtime readiness is not scientific
validation. I kept those claims separate.

## What I would keep

1. **Test identifiability before scaling architecture.** My 1.7-million-window
   retrieval study was more decisive than another round of model tuning.
2. **Preserve multiple modes.** Repeated stratigraphy makes ambiguity real, not
   merely a calibration defect.
3. **Evaluate the generated path.** Local NLL, target mass, and oracle reset are
   useful diagnostics, but they do not measure rollout stability.
4. **Report coverage with selective error.** A 2.5-ft selective RMSE means little
   without the 26% coverage beside it.
5. **Measure large-error exposure.** Wrong-over-10 rates and long wrong runs
   revealed failures hidden by average RMSE.
6. **Separate availability from selection.** Finding a good candidate and
   choosing it blindly are different tasks.
7. **Treat runtime qualification as runtime qualification.** Numerical parity
   and throughput should never be presented as model quality.

## Final takeaway

My later experiments did not beat the first contact-spline model that became my
selected Kaggle submission, and Experiment 13 did not reach a defensible final
evaluation before the competition ended.

The main lesson was still worth preserving:

> The GR curve is a record of the rock-response events encountered by the drill.
> Those events can support distinctive, multimodal landmarks, but they do not
> uniquely determine the structural path. A reliable solution must preserve
> alternatives, combine evidence across regions, and know when not to commit.

I made substantial progress on representing the alternatives. By the end, I was
often able to generate plausible structural roads and, on difficult wells, to
retain a near-truth candidate with very high coverage.

I did not solve the final target-blind selection problem: deciding, using only
test-visible evidence, which of those plausible roads was the correct one.

## Thank you

Thank you to ROGII and the competition organizers for creating such an
interesting and unusually challenging problem. Thank you as well to the Kaggle
staff who made the competition possible, and to all the Kagglers who competed
and shared their ideas, questions, experiments, and insights. Following those
discussions helped me reconsider assumptions, find better questions, and learn
from approaches I would not have explored on my own.

It is a shame that my most promising model remained unpublished and unscored. I
would have liked to see how the Phase 11.11 factor model and decoder idea
performed on the hidden competition data. Still, I am genuinely thankful for
the opportunity to work on the problem and learn from the community. That
learning was the real prize for me.

For the complete phase chronology, metrics, validation boundaries, source index,
and all 20 verified submissions, see:

`reports/2026-08-07-experiments-12-17-competition-retrospective.md`
