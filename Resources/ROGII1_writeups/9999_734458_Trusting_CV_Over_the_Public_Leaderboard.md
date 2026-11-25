# Trusting CV Over the Public Leaderboard

Authors: Haruki Kasamatsu, Ryuuga89, Bossaerts vincent | votes 1 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/734458

# Trusting CV Over the Public Leaderboard: 172nd Place in ROGII Wellbore Geology Prediction

> **Official result:** 172nd place, Private RMSE 8.044  
> **Public leaderboard at the end:** 3155th place, RMSE 8.144  
> **Team:** Ryuuga89

## Transparency note

Our official final leaderboard result is **172nd place with Private RMSE 8.044**. It matches our v15 submission, which added a small posterior-mean correction to our v14 pipeline.

We also had a later submission, v19, that was eventually evaluated at **Public 8.158 / Private 7.487**. CV had identified v19 as our strongest candidate, and we intended to select it for the final leaderboard. The submission was created at 23:10 UTC, close to the 23:59 UTC deadline, but its evaluation did not finish until 00:33 UTC. While the run was still pending, v19 could not be explicitly selected. Kaggle therefore applied its automatic Public-LB-based selection among the available submissions, and v19 was not included in our final selections. Its score would have fallen between the published 79th- and 80th-place scores, but it is **not** our official rank, and we do not claim an 80th-place finish. We discuss v19 because it is useful evidence about our validation strategy.

## TL;DR

- We treated the task as structured trajectory inference rather than independent row-wise regression.
- Our main defense against leaderboard shake-up was well-grouped cross-validation: no well appeared in both training and validation.
- We used seed 42 for development, froze all choices, and used seeds 43--46 only for confirmation.
- We evaluated not only pooled RMSE, but also paired well bootstrap intervals, P90 well error, common worst-10% well SSE, and five geographic fields.
- Our official selected model used a peer-conditioned GR reference, a learned multi-scale GR likelihood, and a global posterior-mean correction.
- Our best scored submission added a hierarchical 40-shape x 5-shift selector and three clean spatial/geological corrections, but its evaluation finished after the selection deadline.
- Public scores could not separate our late candidates: v14, v15, v17, and v19 were within 0.024 ft on Public, but 0.585 ft apart on Private.

The main lesson was simple: **we trusted leakage-resistant CV over tiny Public leaderboard differences, and the Private leaderboard largely confirmed that decision.**

## 1. Problem formulation

The task was to predict True Vertical Thickness (TVT) along horizontal wells. Each horizontal well contained measured depth, spatial coordinates, Gamma Ray (GR), and a `TVT_input` series whose prefix was known while the evaluation interval was hidden. Each well also had an associated vertical reference log, or typewell, with TVT and GR.

We interpreted the task as log correlation:

1. use the known TVT prefix to establish the initial datum;
2. align the horizontal-well GR pattern with plausible locations in the typewell;
3. propagate a continuous TVT trajectory through the hidden interval;
4. account for local dip, curvature, formation surfaces, and regional drift.

This formulation matters because adjacent rows are not independent samples. They are points from one physical trajectory. A random row split would put nearly identical pieces of the same well into both training and validation and would severely overstate generalization to an unseen well.

The competition metric was row-pooled RMSE. We therefore grouped splits by well but computed the primary score over all validation rows, matching the official metric and retaining the larger contribution of long wells.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F26628338%2F68f7390d2d8687d56b7a10a9afd87d53%2F01_problem_formulation.png?generation=1786461741079485&alt=media)

## 2. Validation was the core of the solution

Our most important model was the validation protocol itself.

### 2.1 Well-grouped outer folds

We used five outer folds grouped by well. All candidate generation, peer construction, spatial interpolation, and model fitting excluded the outer-validation wells. A validation well's hidden TVT was read only after its candidates and target-free features had been completed.

The training set contained 773 wells and approximately 3.78 million OOF evaluation rows per seed. This made row-pooled RMSE stable, but the effective number of independent geological units was still closer to 773 than to 3.78 million. For that reason, row-level confidence intervals would have been misleading.

### 2.2 Development and confirmation seeds

We assigned different roles to our CV seeds:

- **seed 42:** hypothesis development, candidate selection, weights, and thresholds;
- **seeds 43--46:** untouched confirmation after all choices were frozen.

When a method required hyperparameter or blend selection inside an outer fold, we selected it only from the remaining fold-safe OOF data. We did not retune a candidate after observing its confirmation-seed result.

This rule rejected several attractive one-off gains. It also prevented us from replacing a preregistered candidate with the second-best development candidate after seeing confirmation results.

### 2.3 Distribution-aware diagnostics

Pooled RMSE alone was not enough. For each serious promotion candidate, we also checked:

- improvement on all four confirmation seeds;
- 20,000 paired well-cluster bootstrap resamples;
- well-level RMSE P90;
- SSE on the common worst 10% of baseline wells;
- per-fold gains;
- gains in five geographic fields defined from median well coordinates.

This changed real decisions. Some components improved average RMSE but were rejected because one geographic field reversed or because the tail became worse.

### 2.4 Leakage boundary

We prohibited information that would not be available for a genuinely unseen test well:

- hidden TVT from the validation interval;
- test-well-ID lookup or well-specific hand tuning;
- constants or weights selected from Public leaderboard feedback;
- external submission predictions;
- horizontal-well formation columns that existed only in train;
- the validation well itself as a peer or spatial interpolation source.

For the final spatial chain, we also perturbed arrays derived from hidden TVT by up to one million feet and verified zero prediction change. The production code used only information available at inference time.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F26628338%2F475ddc9f852aa705df15486c89c684e4%2F02_validation_design.png?generation=1786461900475557&alt=media)

## 3. Base trajectory system

Our solution evolved through several generations, but the common idea was to construct physically plausible TVT trajectories and then score or average them instead of predicting every row independently.

The late pipeline represented each well with **200 candidate trajectories**:

```text
40 base trajectory shapes x 5 datum shifts
shifts = {-15, -7.5, 0, +7.5, +15 ft}
```

Candidate features combined GR alignment, particle-filter diagnostics, geometry, and trajectory-level information. Earlier versions treated all 200 candidates as exchangeable and used a flat LightGBM risk model plus a safety gate. The later Phase 0 model factorized selection as:

```text
p(shape) x p(shift | shape)
```

It learned shape risk and within-shape shift regret separately, then recombined the two probability distributions. Architecture, temperatures, and safety gates were selected with three inner folds inside each outer split.

The hierarchical selector improved the matched candidate stage by an average of 0.118875 ft on confirmation seeds. This narrowly missed our preregistered 0.125 ft threshold, so its formal result remained **FAIL**. However, it improved all four confirmation seeds, 23 of 25 outer folds, P90, and all five geographic fields. We later adopted it as an explicitly documented exception rather than rewriting the statistical decision.

## 4. GR alignment improvements

### 4.1 E3: peer-conditioned high-resolution reference GR

A typewell alone did not always capture the GR expression observed in a horizontal well. E3 built a higher-resolution reference from training horizontal wells assigned to the same physical typewell group.

For a target well, we used only its known prefix to select the five most relevant training peers. A non-negative 21-tap FIR filter with weights summing to one aligned their GR profiles. A confidence estimate controlled shrinkage back to the original typewell reference. The target validation well was always excluded from the peer bank.

At the particle-filter stage, a 75% E3 / 25% original blend improved seed-42 pooled RMSE from 11.90977 to 11.41077. Through the complete downstream pipeline, the five-seed paired gain averaged 0.21271 ft; all five seeds and 21 of 25 folds improved.

E3 became Kaggle v13 and scored Public 8.172 / Private 7.920.

### 4.2 E4: learned multi-scale GR likelihood

Point-wise squared GR difference had difficulty separating geologically similar candidate locations. E4 trained a Siamese 1D CNN on multi-scale GR windows.

Its channels were raw GR, first difference, low-pass, high-pass, and missingness. Window widths were 32, 64, 128, and 256 ft. Hard negatives came from nearby, highly correlated but incorrect TVT locations in the same typewell.

Calling the CNN for every particle would have been too expensive. Instead, we precomputed a table of log-likelihoods between observed rows and candidate TVT positions, normalized it by row, and interpolated it inside the particle filter.

The production v14 model kept E3 as a rollback branch and blended:

```text
0.42 x E3 branch + 0.58 x E4 branch
```

Against E3, the frozen E4 pipeline improved all four confirmation seeds by an average of 0.06492 ft. It missed the original absolute 0.125 ft automatic-promotion threshold, so we preserved the formal FAIL and adopted it as an explicit exception. Kaggle v14 scored Public 8.144 / Private 8.072.

## 5. Official final model: E7 global posterior mean

E4 produced local likelihoods, but independently choosing the best local match could create implausible jumps. E7 promoted those likelihoods into a global sequence model.

The state contained:

- TVT offset from the current anchor;
- local dip;
- curvature.

The transition model penalized extreme dip, curvature, jerk, and departure from the datum anchor. We used exact log-domain forward-backward on the registered finite grid rather than keeping only one Viterbi path. The output was the posterior mean offset, which allowed ambiguous regions to hedge between plausible paths.

The final E7 branch did not replace the whole particle filter. It applied a small correction after the established v14 pipeline. On confirmation seeds 43--46:

| Metric | Result |
| --- | ---: |
| v14 mean OOF RMSE | 8.60559 |
| E7 mean OOF RMSE | 8.57080 |
| Mean improvement | +0.03479 ft |
| Seed consistency | 4/4 improved |
| Fold consistency | 19/20 improved |
| Paired-well bootstrap 95% interval | [+0.01944, +0.05047] ft |

The gain was only about one third of our fixed 0.125 ft threshold, so E7 also remained a formal FAIL and was adopted as a controlled exception. Its improvement was small, but consistent across seeds and folds.

This became Kaggle v15: Public 8.157 / Private 8.044. Its Private score matches our official 172nd-place result.

E7 also gave us a limited form of predictive uncertainty. It retained a posterior over offset/dip/curvature trajectories rather than only a MAP path. This is different from the bootstrap interval above, which quantified uncertainty in the **RMSE improvement**, not a per-row prediction interval.

## 6. Best scored model: clean spatial and geological corrections

Late in the competition, we re-examined high-scoring public notebooks. We did not use their leaderboard-tuned stacks, target-well locks, test-ID branches, external predictions, or Public-score response curves. Instead, we isolated physically transferable components and re-evaluated each one under our well-grouped protocol.

The final chain was built on the hierarchical 40-shape x 5-shift model.

### 6.1 E16: spatial formation surfaces

E16 interpolated six formation surfaces from outer-training wells using XY inverse-distance weighting. The resulting spatial surface was aligned to the target well's known TVT prefix, then applied as a bounded correction:

```text
base + 0.20 x clip(surface - base, -9, +9)
```

Against v14, E16 improved the four confirmation seeds by 0.194137 ft on average, with a paired-well bootstrap interval of [+0.124722, +0.262886]. All five geographic fields improved.

### 6.2 E17 to E18: rejecting a globally good correction

E17 added a BUDA formation-depth model using a first-order XY trend plus residual inverse-distance weighting. Its average confirmation gain was positive, but its bootstrap interval crossed zero and geographic field 0 became worse on every confirmation seed.

We therefore rejected global application. In a separately registered experiment, E18 used only median XY to assign each target well to a geographic field and disabled the correction in field 0. No target values or test IDs were used by the gate.

After freezing that gate on seed 42, E18 improved E16 by 0.053515 ft on the confirmation seeds, with a 95% interval of [+0.002400, +0.103705]. This was a useful example of why average RMSE alone was not enough.

### 6.3 E19: regional drift

E19 extracted a clean regional component from another public pipeline while removing its external neural/GBM stack, test-well branches, and Public-LB-dependent layers. The retained component combined regional drift, a GR correction, and a projection in `U = TVT + Z` space.

We blended this component 30% into E18. Relative to E18, its confirmation-seed gain was 0.386142 ft, with a paired-well 95% interval of [+0.180559, +0.578509]. It improved all four seeds and all five geographic fields, reduced common worst-10% SSE by 9.977%, and improved P90 on every confirmation seed.

The complete E16 -> E18 -> E19 chain improved v14 by 0.633794 ft on average. When attached to the Phase 0 hierarchical base, it improved that base by 0.596905 ft, with a 95% interval of [+0.320891, +0.856133].

This became Kaggle v19 and scored Public 8.158 / Private 7.487. The Public score was 0.014 ft worse than v14, while the Private score was 0.585 ft better. Because we did not submit isolated Private ablations of Phase 0, E16, E18, and E19, the 7.487 score validates the **complete chain**, not an exact Private contribution for each component.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F26628338%2Fa997e15589b384a44563552db011447b%2F03_final_pipeline.png?generation=1786461927400158&alt=media)

## 7. What did not work

We kept negative results because they were often more useful than another tiny positive screen.

### Candidate recall was not the final bottleneck

One line of work improved survival of the oracle candidate from about 62% to 90.3%, but final OOF barely moved. Pairwise and listwise rankers also failed to reliably distinguish near-duplicate datum trajectories. Good candidates existed; the observable features were often insufficient to identify the best one for an unseen well.

This was our signal to stop extending the same candidate-selection family and move toward independent spatial and geological information.

### Improving an old model was not enough

The E5 row-wise combiner improved an older v12 anchor by 0.21431 ft, but its strict nested additional value over the current v14 pipeline was -0.01486 ft. We kept it as research only. Every candidate had to improve the current champion, not merely a weaker historical baseline.

### Positive mean, rejected distribution

- **E17:** mean improvement, but a bootstrap interval crossing zero and consistent geographic reversal;
- **E20:** +0.084547 ft mean, but one negative confirmation seed and a worst geographic-field gain of -0.353370 ft;
- **E21:** +0.020310 ft with a positive bootstrap interval, but P90 worsened on three of four confirmation seeds.

These decisions were conservative, but they prevented us from turning every statistically attractive mean into a production change.

## 8. Public versus Private

| Version | Main change | Public | Private | Public - Private |
| --- | --- | ---: | ---: | ---: |
| v1 | PF hedge + NN + GBDT | 9.780 | 10.533 | -0.753 |
| v2 | geo prior + hedge + NN + GBDT | 9.955 | 10.071 | -0.116 |
| v3 | candidate scorer | 9.887 | 9.986 | -0.099 |
| v4 | emission v2 | 9.766 | 9.792 | -0.026 |
| v5 | emission v4.1 | 9.912 | 9.780 | +0.132 |
| v6 | tuned candidate scorer + PF | 9.257 | 8.061 | +1.196 |
| v13 | E3 peer-reference PF | 8.172 | 7.920 | +0.252 |
| v14 | E4 learned GR likelihood | **8.144** | 8.072 | +0.072 |
| v15 | E7 posterior mean | 8.157 | **8.044** | +0.113 |
| v17 | E10 PS warmup | 8.168 | 8.036 | +0.132 |
| v19 | Phase 0 + E16/E18/E19 | 8.158 | **7.487** | +0.671 |

Our first four submissions were worse on Private than Public. After the well-grouped, multi-seed validation system matured, every listed submission from v13 onward was better on Private.

More importantly, v14, v15, v17, and v19 were separated by only 0.024 ft on Public but by 0.585 ft on Private. Selecting only the Public champion would have rejected the strongest scored submission.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F26628338%2F2c74a050783db9b0209938a69b35b066%2F04_public_private_scores.png?generation=1786461942572271&alt=media)

## 9. Reproducibility and operational lessons

For the v19 package, we recorded 83 artifact files totaling 427,836,520 bytes, checked hashes after staging, and ran a three-well end-to-end test with 14,151 rows. All IDs matched, all predictions were finite, all three wells used the spatial chain, and no fallback fired.

The local and Kaggle-generated predictions were not byte-identical: RMS difference was 0.037058 ft and maximum absolute difference was 0.245742 ft. IDs, branch decisions, finite-value checks, and formulas matched. The difference started in the base inference before E19 and was likely numerical environment drift. For small late-stage improvements, environment parity should be treated as part of validation.

Our largest operational failure was submission timing. CV had already identified v19 as our preferred final candidate. We started its competition submission at 23:10 UTC and believed that the remaining margin was sufficient, but evaluation was still running at the 23:59 UTC deadline and completed only at 00:33 UTC. Because v19 had not finished scoring, we could not explicitly select it before the deadline. Kaggle's automatic selection was therefore determined by Public LB scores among the submissions that were available for selection; the official score ultimately matched v15.

This was not a model-selection decision to prefer v15 over v19. It was a failure to budget for the full end-to-end latency between starting the final run, completing evaluation, and making the explicit final selection. In future competitions, the strongest candidate must finish with a large deadline buffer, and a fallback candidate should be manually selected before any late run begins. A final run is not operationally complete until its score is available and its final-selection state has been independently verified.

## 10. Final takeaways

1. **Match the validation split to the physical unit.** Millions of rows did not replace the need to hold out complete wells.
2. **Separate development from confirmation.** A fixed set of untouched seeds made post-selection much easier to detect.
3. **Measure tails and geographic reversals.** Mean RMSE alone would have promoted several unstable components.
4. **Use public solutions as sources of hypotheses, not as score guarantees.** We retained transferable geological ideas and removed leaderboard-dependent layers before OOF testing.
5. **Distinguish statistical decisions from owner overrides.** Our fixed 0.125 ft gate was too coarse for late-stage improvements, but we did not rewrite formal FAIL results after adopting an exception.
6. **Budget for scoring latency, not only inference runtime.** Finish the intended final candidate early enough to absorb queueing and evaluation delays, verify its selection, and keep a manually selected fallback.

Our official finish was 172nd place, moving from 3155th on the Public leaderboard to 172nd on Private. The larger technical result was that a Public-worse candidate could be identified by leakage-resistant CV and score substantially better on Private. The larger process lesson was that the same rigor must extend from validation through runtime planning, score completion, and the final leaderboard selection.

---

**Acknowledgement:** The spatial experiments were inspired by public competition notebooks. Before publication, this section will include direct author and notebook credits for every retained component.
