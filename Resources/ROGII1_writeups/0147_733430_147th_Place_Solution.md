# 147th Place Solution

Authors: Yanis Belami | votes 1 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733430

## The problem

The beginning of each horizontal well contains the true TVT curve. After a cutoff, TVT is hidden, but the well path, gamma ray (GR), and a typewell remain available. The task is to continue the curve without creating a jump at the cutoff.

The inference schema is deliberately small: `MD`, `X`, `Y`, `Z`, `GR`, and `TVT_input` from the horizontal well, plus the typewell `TVT`/`GR` template. The hidden `TVT` column is a training label, never an input feature.

The core difficulty was not producing a smooth continuation. It was selecting the correct geological layer. GR often admits several locally plausible alignments, so a curve can look visually convincing while still being wrong in absolute TVT.

I therefore used two stages: generate several physically plausible TVT paths, then learn only a small smooth correction to their consensus. A frozen learned prior and an upstream LightGBM/CatBoost trajectory branch provide additional parent signals; the final correction head is a low-rank Ridge decoder.

All candidate generation and inference features are target-free. Hidden TVT labels are used only inside source folds to fit the learned parent models and the residual decoder; they never enter a query well's feature vector.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F16262757%2F0834ac0030b944127e7f0243a1c1f63d%2F04_pipeline.png?generation=1786041135208522&alt=media)

## 1. Start with a physical path

We first build several trajectories using only information available for the query well:

- the known TVT prefix as a hard anchor;
- measured depth and the 3-D well geometry;
- GR alignment against the supplied typewell and reference curves;
- smooth trajectory and formation-surface constraints;
- independent tracking and alignment variants.

The trajectories are intentionally different. Their disagreement is useful: it tells us when the physical evidence is strong and when several geological interpretations are plausible. A stable parent path is formed from these independent clues, rather than from many copies of the same model.

The parent bank covers several complementary route families: GR-texture alignment, residual alignment, dip/formation-field extrapolation, particle-likelihood tracking, and formation-surface/stride extrapolation. A non-negative blend produces one parent curve per well; its weights and candidate spread become features for the residual model.

The geometry is expressed relative to the last known row. A useful physical coordinate is the anchored surface

```text
S = TVT + Z
TVT(t) = S(t) - Z(t)
```

so the routes extrapolate changes in the surface rather than an unconstrained absolute TVT level. In parallel, each candidate TVT is used to sample the typewell GR profile. The route cost combines robust GR mismatch, absolute mismatch, local texture/derivative mismatch, and the amount of valid GR support. The visible prefix provides query-specific calibration and confidence statistics.

All curves are aligned by well identifier and hidden-tail offsets before any regression is run. This matters because the wells have different lengths and different prediction cutoffs; a one-row shift would look like a geological error while actually being a data-integrity error.

## 2. Model architecture: a low-rank residual decoder

The deployed predictor is hybrid; the learned and physical parent signals are described above. The final correction head does not predict TVT from scratch: it predicts a small, smooth correction to the physical parent. This head is a multi-output Ridge readout.

For a well `w`, let `b_w(t)` be the physical parent on a normalized hidden trajectory coordinate `t`. During training only, the residual is

```text
r_w(t) = TVT_w(t) - b_w(t)
```

The remaining error is usually a whole-well offset, drift, or curvature rather than independent row noise. A row-wise model would spend capacity fitting high-frequency wiggles, so the residual is resampled on a fixed grid and transformed with a discrete cosine basis. Keeping only the lowest-frequency coefficients turns the problem into a small regression of whole-well bias, slope, and curvature.

The fixed-length state combines four blocks:

1. **Geometry:** normalized X/Y/Z progress, measured-depth and horizontal lengths, azimuth, and the local slope/innovation of the anchored surface.
2. **Signals:** robust summaries of the recent GR prefix, observed GR support in the hidden tail, and a normalized typewell GR profile.
3. **Parent shape:** the parent increment from the anchor, its endpoint, roughness, and low-frequency coefficients.
4. **Candidate disagreement:** low-frequency coefficients of each candidate minus the parent, endpoint/slope/RMS/max-absolute deltas, and resampled mean, standard deviation, and range across the candidate bank.

These features are computed once per well, not independently for every row. That makes a variable-length continuation a comparable tabular regression problem while preserving the full trajectory through the decoder.

The decoder is a regularized linear model:

```text
z_w        = P_16 DCT_256(R_256(r_w))
z_hat_w    = x_w^T B
delta_raw  = I_(n_w <- 256) IDCT_256(P_16^T z_hat_w)
TVT_hat_w  = parent_w + cap(0.20 * delta_raw)
```

Here `R_256` resamples a variable-length residual to 256 points, `P_16` keeps the first 16 DCT modes, and `I_(n_w <- 256)` interpolates the reconstructed curve back to the well's original hidden-tail length. If `X` is the robustly scaled matrix of per-well states and `Z` is the matrix of retained residual coefficients, the multi-output Ridge solution is

```text
B_hat = (X^T W X + lambda I)^(-1) X^T W Z
```

`B` has one column per DCT mode and `W` contains the well-length weights. Equivalently, `B_hat` minimizes

```text
||W^(1/2) (Z - X B)||_F^2 + lambda ||B||_F^2
```

This is a deliberately low-variance readout: it can learn a shared offset, slope, and curvature response, but cannot independently overfit every hidden row.

This multi-output Ridge learns one coefficient vector per retained DCT mode. Feature centers/scales, regularization, and length weighting are fit within the training folds. The deployed decoder uses a 256-point grid, 16 modes, median/MAD scaling clipped to [-8, 8], 20% shrinkage, an 8-ft pointwise cap, and a 4.5-ft whole-well RMS cap.

Operationally, if `q(t)` is the inverse-DCT correction, the deployed cap is

```text
u(t) = clip(0.20 * q(t), -8, +8)
delta = u,                    if RMS(u) <= 4.5
delta = 4.5 * u / RMS(u),    otherwise
TVT_hat(t) = parent(t) + delta(t)
```

The limits are applied after inverse-DCT reconstruction, so they constrain the physical curve that is actually submitted, not just the coefficients.

For a well with `n` hidden rows, the variable-length physical candidate matrix `C` in `R^(n x 5)`, together with the auxiliary prior/overlay channels, is mapped to one fixed-length state `x_w`, then to 16 residual coefficients, and finally back to a correction in `R^n`. This fixed-size statistical learner plus variable-length reconstruction is the central architectural split.

At inference the sequence is simple: split the visible prefix from the hidden tail, build the parent bank and state, predict 16 coefficients, inverse-DCT and interpolate the correction, apply the bounds, and restore the original sample ID order.

The frozen neural prior proposes a plausible path, while this low-rank decoder shares information across the whole hidden tail and makes only a bounded correction. In that decomposition, the learned prior proposes, the physical bank exposes ambiguity, and the DCT decoder enforces a coherent continuation. This is the low-capacity readout used after the path proposals.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F16262757%2F5bf082b7ec6eebe779e8101fe8ca0b96%2F01_well_continuation.png?generation=1786041155853899&alt=media)

*Illustrative out-of-fold training well. The blue curve is the visible TVT prefix; the black curve is shown only for diagnosis; orange is the physical parent and red is the corrected path. Measured GR remains available through much of the hidden tail.*

## 3. Why the conservative correction matters

Some wells are easy: the parent and corrected path follow the same geological layer and the residual model removes a small bias. Other wells contain a hard alias. Two layers can explain the same GR wiggles, and no method can recover information that is absent from the inputs.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F16262757%2Fa44b372dd1a228f9e255a1c3dbfc9fd0%2F02_hard_alias_case.png?generation=1786041169610015&alt=media)

*A difficult out-of-fold well. The error is smooth because the path has chosen the wrong layer, not because individual rows are noisy. An unconstrained model could make the error worse; the bounded correction limits the damage.*

The bounds are important because a wrong layer identity is a smooth failure, not row noise. When the evidence is ambiguous, the decoder is allowed to make only a small correction rather than amplify the wrong path.

## 4. Honest validation and result

We used five grouped outer folds: every row from a well stayed in one fold, and the same pipeline was run once on each untouched query fold. The regression unit was one state vector per well, while the final score was pooled over all hidden suffix rows. Target-conditioned candidate oracles were reported only as diagnostics.

The reported score is the literal pooled metric, not the mean of fold RMSEs:

```text
pooled_RMSE = sqrt( sum_w sum_t (TVT_wt - TVT_hat_wt)^2
                    / sum_w hidden_rows_w )
```

For each outer fold, the remaining four folds performed leave-one-source-fold-out selection of Ridge regularization and length weighting. The model was then refit on all four source folds and run once on the query fold.

Formally, for outer fold `o`, hyperparameters are chosen using only `T_o = {w : fold(w) != o}`; the final model is fit on `T_o` and predictions are sealed for `V_o = {w : fold(w) = o}`. The pooled OOF vector is the concatenation of those five disjoint `V_o` predictions.

Before writing the submission, we verify finite predictions, exact sample-ID coverage and order, and matching tail lengths for every well.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F16262757%2Fad4e71b203b1218234e1db3906222d82%2F03_oof_summary.png?generation=1786041193645368&alt=media)

This pipeline reached:

- **6.275 pooled five-fold OOF RMSE**;
- **5.766 public leaderboard score**.

The physical parent alone scored 6.368 pooled OOF RMSE. The residual model improves the typical well while remaining deliberately conservative on the long tail of ambiguous wells.

## The GPT-5.6 research loop

The workflow was a small, auditable research loop rather than a prompt asking an AI to find a better model.

**Sol Max** was the research lead: it formed hypotheses, designed tests, and challenged whether a gain was real and reproducible. **Luna Max** was the execution engineer: it implemented the specification, ran folds, produced diagnostics, and packaged reproducible artifacts.

Codex `/goal` supplied the control objective:

```text
minimize pooled grouped-OOF RMSE
subject to fold-pure inference and reproducible artifacts
```

Each GPT-5.6 iteration followed:

```text
observe → formulate → pre-commit → execute → seal → score → explain
                         ↑                         ↓
                    reject / archive ← promote only if the evidence survives
```

Before each run, scoring and promotion criteria were fixed. A candidate was promoted only after reproducing the same pooled grouped-OOF result. The submitted kernel contains neither agent and is fully deterministic at inference.

## Acknowledgements

Thank you to the Kaggle team and the ROGII competition hosts for organizing such an interesting and technically rich wellbore-geology challenge. The dataset made it possible to combine geometry, physical priors, signal alignment, and modern machine-learning validation in one problem.

Thanks to @tuckerarrants for sharing practical ideas about compact neural models and aligned GR signals for this problem. Thanks also to @cdeotte (https://www.kaggle.com/competitions/playground-series-s6e5/writeups/2nd-place-autonomous-codex-yolo) for the clear autonomous Codex writeup and for showing how to document an agent-assisted competition solution.
