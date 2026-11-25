# 247th Place / Silver Medal — A CV-Robust Ensemble of Tabular Models, Local GR 

Authors: kunai | votes 4 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733289

# ROGII — Wellbore Geology Prediction  
Solution write-up · 247th place · August 2026

First, thank you to the organizers for hosting a fascinating competition. This was not a top-ranked solution, but its OOF score of 8.406 was closely reproduced on the Private leaderboard at 8.384. I am sharing it in case the validation design, model-diversity analysis, and unsuccessful experiments are useful to future participants.

I had no prior experience with geosteering, and the task turned out to be much more than ordinary row-wise regression. GR logs contain recurring patterns, so a similar-looking waveform can correspond to several possible TVT depths. Choosing the best match row by row can make the predicted TVT jump between those candidates. The challenge was to recover one continuous, geologically plausible path across the whole well.

My final result was:

| Metric | Score |
|---|---:|
| Pooled 5-fold nested OOF | **8.4064 ft** |
| Public LB | **8.360 ft** |
| Private LB | **8.384 ft** |
| Final rank | **247th / Silver Medal** |

The most satisfying result was not only the medal, but the agreement between CV and Private: the difference was just **0.022 ft**. My second selected submission had a better Public score of 8.191 but fell to 9.340 on Private. The final choice was therefore a useful lesson in trusting nested OOF instead of leaderboard ordering.

## 1. Summary

The pipeline started with a strong tabular prediction, refined it locally with a neural GR matcher, added several independently constructed trajectory estimates, and combined them using nested OOF weights.

The final solution was a fixed blend of five prediction paths:

1. **EXP003 projected** — a neural local GR refiner around a strong tabular/PF ensemble, followed by a degree-4 trajectory projection.
2. **EXP051 stateful decoder** — an independent semi-Markov trajectory decoder, inspired by ideas from the public SEGN and STRIDE write-ups, in the structural coordinate `U = TVT + Z`.
3. **Raw stack9** — a separate nine-model LightGBM/CatBoost/physics ensemble.
4. **Projected stack9** — the same stack9 path after robust polynomial projection.
5. **EXP053 balanced** — a continuous GR matcher built around a GR-free structural surface inferred from nearby training wells.

The final blend was:

```text
final = 0.50703347 × EXP003_projected
      + 0.10788567 × EXP051_backbone
      + 0.06664651 × stack9_raw
      + 0.16826966 × stack9_projected
      + 0.15016470 × EXP053_matcher_balanced
```

All weights were non-negative and fitted from OOF predictions after the model family had been selected by nested evaluation. The direct structural-surface weight was zero because EXP053 already used that surface as its anchor.

The overall lesson was simple: my strongest individual path was already reasonably accurate, but most late gains came from adding weaker estimators whose errors were different.

## 2. Validation

The competition metric is pooled row-level RMSE, so every model was compared on all unknown rows from all 773 training wells:

```text
RMSE = sqrt(mean((TVT_pred - TVT_true)^2))
```

Wells, not rows, defined the five validation partitions. For the final ensemble, each outer fold was predicted using blend weights fitted on the other four folds. Matcher variants were selected again inside the outer-training portion, so the held-out outer fold was not involved in either variant selection or weight fitting.

The nested blend was formulated relative to EXP003 projected (`track`):

```text
prediction = track + Σ wi × (expert_i - track)
wi >= 0
Σ wi <= 0.70
```

The non-track cap prevented the optimizer from replacing the strongest stable path with a collection of individually weaker candidates. It also made the final full-data weights conservative.

The five outer-fold RMSE values were:

| Fold | RMSE |
|---:|---:|
| 0 | 7.0776 |
| 1 | 8.3277 |
| 2 | 8.4273 |
| 3 | 9.9204 |
| 4 | 8.0552 |

The folds were not equally difficult, but EXP053 improved the preceding five-way ensemble on all five folds.

## 3. Public write-ups that influenced the design

Two public solution write-ups influenced different parts of my pipeline:

- [SEGN: Autoregressive Cost-Map View of TVT](https://www.kaggle.com/writeups/kishorevishal/segn-an-autoregressive-cost-map-view-of-tvt), by Kishore Vishal, motivated the idea of representing local GR alignment as a cost map. My EXP003 differs in that it uses V5 as a per-row anchor and predicts only a local correction rather than performing a complete autoregressive decode.
- [STRIDE: A Joint Posterior over Depth and Distance](https://www.kaggle.com/writeups/shreygandhi/stride-a-joint-posterior-over-depth-and-distance), by Shrey Gandhi, motivated the stateful trajectory view used in EXP051: keeping multiple segment-level hypotheses and combining segment length, rate persistence, and GR evidence.

These were conceptual references rather than code bases. The implementations, validation, and final combination described below were developed separately for my pipeline.

## 4. Methods and results

### 4.1 V5: the tabular/PF base — CV 9.0348

My starting point was `stack_ens_v5`, a non-negative ridge blend of seven existing components:

```text
lgbm_exp047
lgbm_exp037
cb_child-009
cb_child-010
cb_exp038
cb_exp040
exp006_physics
```

The tabular models used trajectory, GR, formation-landscape, and particle-filter-derived features. The physics leg was weaker alone but useful inside the blend. This base reached pooled OOF **9.0348 ft**.

Its mean-per-well RMSE was 6.81 ft and its median-per-well RMSE was 5.11 ft. The much worse pooled score came from a small number of catastrophic wells, with the worst per-well RMSE above 50 ft. This pattern remained throughout the competition: the median well was already good, while a few branch or cycle mistakes dominated total SSE.

### 4.2 EXP003: neural local GR refinement — CV 8.9639

EXP003 did not predict TVT from scratch. It treated V5 as an external anchor and learned a local correction around it:

```text
EXP003 = V5 + neural local correction
```

Following the cost-map perspective described in the SEGN write-up, each row was represented by a landscape of possible GR alignments. My implementation compared a horizontal-well GR patch with typewell GR patches at candidate TVT offsets. A shared dilated 1D CNN acted as a Siamese patch encoder, followed by cosine/bilinear matching to construct the local cost volume.

Main settings:

| Parameter | Value |
|---|---:|
| Search radius | ±75 ft |
| Grid step | 2.5 ft |
| Patch offsets | -24 to +24 ft, every 4 ft |
| Embedding dimension | 32 |
| Attention heads | 4 |
| Chunk length | 192 |
| Posterior sigma | 5 ft |
| Epochs | 3 |
| Steps per epoch | 100 |
| Batch size | 48 |

The training anchor was the V5 OOF path for that row. Stretch/compress augmentation and GR noise were used to make the matcher less sensitive to local scale differences.

This improved V5 from **9.0348 → 8.9639 ft**. The gain was small, but it occurred across all five folds and was the first successful neural model in my experiments.

### 4.3 Robust polynomial trajectory projection — CV 8.7902

Row-wise estimates can contain small local inconsistencies even when their large-scale trajectory is correct. I transformed the path to the structural coordinate

```text
U = TVT + Z
```

and fitted a robust degree-4 polynomial against normalized well progress. The projected trajectory was blended back with the raw path:

```text
projected = 0.25 × raw + 0.75 × polynomial_projection
```

This reduced EXP003 from **8.9639 → 8.7902 ft**. Applying another projection after the final ensemble did not help; nested selection chose projection weight zero. Projection was useful for individual noisy paths, but repeating it after blending removed valid complementary structure.

### 4.4 EXP051: a stateful semi-Markov trajectory decoder

In simple terms, EXP051 kept several plausible TVT trajectories alive instead of choosing one GR match at every row. It rewarded paths that matched GR while changing depth smoothly, then averaged the surviving candidates.

A local GR match can look convincing at several different TVT offsets. Selecting the best offset independently at every row creates an unstable path, while committing too early to one offset can cause an entire downstream segment to follow the wrong GR cycle.

EXP051 addressed this by treating the unknown trajectory as a sequence of segments rather than unrelated rows. Its state used the structural coordinate

```text
U = TVT + Z
```

so the known well trajectory `Z` was separated from the geological surface movement. At each segment boundary, the decoder proposed several combinations of:

- segment length;
- change in structural depth;
- structural rate carried from the previous segment.

Each hypothesis received three kinds of score:

1. a prior over plausible segment lengths;
2. a persistence score that discouraged abrupt rate changes;
3. a robust Cauchy likelihood comparing horizontal GR with typewell GR along the proposed path.

Only a diverse set of high-scoring `(U, rate)` hypotheses was retained at each MD endpoint. The final prediction used a posterior mean over the remaining trajectories. This stateful candidate search was informed by the joint-posterior view in the STRIDE write-up, while the implementation choices and tuning were specific to this experiment.

Two persistence settings were run for every well:

```text
sigma = 0.05
sigma = 0.10
```

The final backbone was a fixed consensus:

```text
EXP051 = 0.75 × sigma_0.05 + 0.25 × sigma_0.10
```

Its standalone OOF was **17.5514 ft**, so it was not competitive as the main prediction. However, it made errors through a different stateful decoding mechanism, and nested optimization retained about 10.8% weight. This was an important recurring observation: standalone score was not sufficient to decide whether an expert belonged in the ensemble.

### 4.5 stack9: an independently trained second tabular ensemble

V5 and stack9 used similar broad ingredients—gradient-boosted trees and physics-derived features—but they were not the same ensemble under different names.

V5 contained:

```text
2 LightGBM models
4 CatBoost models
EXP006 physics
```

stack9 contained a separate bank of checkpoints:

```text
4 LightGBM child models
3 CatBoost child models
EXP006 physics
EXP008 residual model
```

The component models, fitted coefficients, and residual leg were different. stack9 was inferred independently and did not use V5 predictions as its output. I retained it because its model bank had a different error profile from the newer V5/EXP003 path.

Its standalone OOF was:

| Variant | OOF RMSE |
|---|---:|
| stack9 raw | 9.0688 |
| stack9 projected | 8.9319 |

Although both variants were weaker than EXP003 projected, the optimizer retained both. Raw and projected paths made related but not identical errors, so using both was better than choosing only one.

The strict four-leg nested blend of EXP003 projected, EXP051, raw stack9, and projected stack9 reached **8.5277 ft**.

### 4.6 EXP052: a GR-free structural surface — CV 8.4213 in blend

EXP052 ignored GR and estimated the large-scale formation shape from nearby training wells. The known TVT prefix of the current well was then used to align that surface vertically.

EXP052 was designed to add an information source independent of GR and the previous prediction paths. It estimated the structural coordinate `U = TVT + Z` from other training wells.

For every held-out query well:

1. The query well was excluded from the donor set.
2. Formation surfaces from the remaining wells were sampled in XY space.
3. Twelve unique nearby donor wells were selected.
4. A local plane removed the regional trend.
5. Inverse-distance weighting interpolated the residual surface.
6. The surface was anchored to the query well's known `TVT_input` interval.
7. Predictions were shrunk toward carry-last TVT when spatial support was weak.

The support gate transitioned from full structural use at 300 ft to fallback at 1500 ft.

The structural estimator was **12.0469 ft** standalone, but its row-residual correlation with the existing four-way blend was 0.573. Adding it reduced nested CV from **8.5277 → 8.4213 ft**.

This was one of the clearest examples of diversity beating standalone accuracy.

### 4.7 EXP053: structural-anchor continuous GR matching — final CV 8.4064

EXP053 searched only around the EXP052 structural path. It used local GR similarity to make small corrections, while averaging ambiguous matches instead of committing to a single offset.

EXP053 used EXP052 as a coarse geological anchor, then applied a conservative local GR correction.

The horizontal GR and typewell GR were robustly normalized per well. Around the structural anchor, candidate offsets were evaluated on a dense grid:

```text
offsets = -40, -39, ..., +39, +40 ft
```

For every candidate, I computed centered GR correlations in two windows:

```text
corr = 0.65 × corr_250ft + 0.35 × corr_750ft
```

The short window reacted to local detail, while the long window suppressed noisy one-cycle matches. Rather than taking the argmax offset, the correlation landscape was converted into a posterior:

```text
log p(offset) ∝ score_strength × correlation × coverage
                - 0.5 × (offset / prior_sigma)^2
```

The posterior mean provided a continuous correction measurement. Ambiguous rows received low precision using posterior entropy and the gap between separated correlation peaks. A weighted first-difference smoother then produced one continuous correction trajectory, with correction fixed near zero at prediction start.

Three variants were tested:

| Variant | Score strength | Prior sigma | Smoothness |
|---|---:|---:|---:|
| conservative | 10 | 8 | 120 |
| balanced | 14 | 14 | 80 |
| wide | 18 | 22 | 50 |

Variant selection was performed inside every outer training split. `balanced` was selected independently in all five folds.

EXP053 balanced was **12.0448 ft** standalone, but its residual correlation against the previous five-way blend was only 0.685. It improved all five outer folds and reduced nested CV from **8.4213 → 8.4064 ft**.

The direct EXP052 weight became zero in the final optimization. This was expected: EXP053 was already the EXP052 structural path plus a GR-derived correction, so it replaced the uncorrected structural path.

## 5. Final pipeline

```text
V5 tabular/PF stack
    └─ EXP003 local GR refinement
         └─ degree-4 / 0.75 projection ───────────────┐
                                                      │ 50.70%
EXP051 semi-Markov sigma consensus ───────────────────┤ 10.79%
                                                      │
stack9 raw ───────────────────────────────────────────┤  6.66%
stack9 projected ─────────────────────────────────────┤ 16.83%
                                                      │
EXP052 GR-free structural surface                     │
    └─ EXP053 continuous GR correction ───────────────┤ 15.02%
                                                      ↓
                                               final TVT
```

Standalone and ensemble results:

| Stage / component | Pooled OOF RMSE |
|---|---:|
| V5 | 9.0348 |
| EXP003 local refiner | 8.9639 |
| EXP003 + projection | 8.7902 |
| EXP051 standalone | 17.5514 |
| stack9 raw | 9.0688 |
| stack9 projected | 8.9319 |
| strict four-leg nested blend | 8.5277 |
| + EXP052 structural gated | 8.4213 |
| + EXP053 balanced | **8.4064** |

Final OOF distribution:

| Statistic | RMSE |
|---|---:|
| Pooled | 8.4064 |
| Mean per well | 6.3948 |
| Median per well | 4.9439 |
| Worst well | 51.3971 |

The gap between median and pooled RMSE shows that the remaining error was concentrated in a small catastrophic tail. Many later experiments improved some of those wells dramatically, but reliably detecting those cases was harder than producing an alternative path.

## 6. Public/Private shake-up

My final selected model transferred almost exactly:

| Evaluation | Score |
|---|---:|
| OOF CV | 8.406 |
| Public | 8.360 |
| Private | 8.384 |

By contrast, my other selected submission scored **8.191 Public / 9.340 Private**. It looked stronger on the visible leaderboard but was much worse on the hidden data.

The Public leaderboard represented a relatively small subset of the test wells. With a few catastrophic wells, leaderboard ordering can change substantially depending on which wells happen to be included. The final result strongly favored the submission selected by nested OOF rather than the one selected by Public score.

I also found a more aggressive structural blend with pooled nested CV 8.316. However, it improved only three of five folds, while the gated structural route improved four and EXP053 improved all five. I kept the more stable EXP053 model as the primary final submission. A lower pooled number was not enough when the gain came from only a subset of folds.

## 7. What worked

- **Treating TVT as a trajectory, not independent rows.** Local corrections were always smoothed or projected into coherent paths.
- **Using `U = TVT + Z`.** This separated geological structure from the known drilled trajectory.
- **Refining a strong anchor instead of predicting from scratch.** EXP003 was successful because it only had to solve a local alignment problem around V5.
- **Robust polynomial projection.** It removed row-level noise from individual paths without imposing a hard constant-rate shape.
- **Weak but complementary experts.** EXP051 and EXP052/053 were much worse standalone but still improved the ensemble.
- **Posterior means instead of hard GR argmax.** Hard selection was unstable under repeated GR patterns; posterior averaging hedged nearby aliases.
- **Nested OOF for model choice and blending.** Matcher variants and blend weights were evaluated at the well level.
- **Trusting CV over Public LB.** This was directly validated by the final Private result.

## 8. What did not work

- **Autoregressive neural matching from scratch.** Oracle chunk anchors produced approximately 4-ft RMSE, showing that the local matcher was strong, but autoregressive rollout accumulated errors and exceeded 30 ft.
- **Per-well catastrophe gates.** Many gates looked promising on selected bad wells, but nested OOF usually assigned almost zero weight or made easy wells worse.
- **Larger compressed lattices.** Retaining more hypotheses rescued several catastrophic wells but damaged already-correct wells; the gate could not identify the rescue cases reliably.
- **External typewell replacement.** After a train/test-consistent audit, the external Webb typewell won the scoring rule for only 3 of 773 wells.
- **Self-correlation/global DP routes.** Short-range self-matches were excellent where covered, but coverage was too low and long-range repeated patterns were ambiguous.
- **Distilling formation direction alone.** A model could predict down/flat/up states with roughly 96% sampled accuracy, but small slope errors accumulated into 14–16 ft TVT RMSE.
- **Repeated final projection.** Once the diverse paths were blended, another polynomial projection worsened CV; nested optimization selected zero projection weight.
- **Public-LB-driven contact overrides.** These could improve the visible score but were unstable on Private and were not part of the final model.

## 9. What I would try next

After reading the top solutions, the main limitation of my pipeline became clearer. EXP003 evaluated local GR patches around an existing V5 trajectory, so it was effective as a refiner but could not reliably escape when the anchor had already selected the wrong repeated GR pattern.

If I revisited the competition, I would formulate the unknown interval as a full two-dimensional cost map:

```text
horizontal axis: MD position along the lateral
vertical axis: candidate TVT depth
```

I would provide GR similarity, `dZ`, the known TVT prefix, particle-filter probabilities, and structural priors as separate channels to a two-dimensional segmentation model. The model would then estimate one probability distribution over TVT for every MD position and recover the complete trajectory jointly, rather than applying independent local corrections around a fixed anchor.

Synthetic pretraining and geometry-preserving augmentation would also be priorities. In particular, path generation, GR affine perturbations, stretch/compression, reversal where physically valid, and corruption of hint or PF channels could teach the model to recover from imperfect anchors. This would combine the strongest components of my separate experiments into one global path estimator. These are post-competition conclusions, not results included in the reported score.

## 10. Closing

I spent much of the competition trying to build one very strong backbone. In the end, my best result came from a more modest recipe: start with a strong anchor, refine it locally, add physically different weak paths, and validate every decision at the well level without trusting the Public leaderboard too much.

The final rank was 247th, but moving up 2,869 places in the shake-up and earning a silver medal made the validation work worthwhile. Most importantly, CV 8.406 and Private 8.384 showed that the offline pipeline was measuring the right thing.

Thank you to the organizers and everyone who shared geological and modeling insights in the discussions.

This solution and write-up were developed with assistance from Claude and OpenAI Codex; all reported scores and implementation details were checked against the saved OOF artifacts and inference code.

