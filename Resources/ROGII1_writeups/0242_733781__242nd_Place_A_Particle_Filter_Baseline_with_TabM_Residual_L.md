# [242nd Place] A Particle-Filter Baseline with TabM Residual Learning

Authors: FX-6300 | votes 1 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733781

# A Particle-Filter Baseline with TabM Residual Learning

First, I would like to thank ROGII and the competition organizers for providing an engaging problem and dataset. I am also deeply grateful to the participants who shared insights, validation results, and implementation examples through the Discussions and public notebooks. Their contributions greatly helped me understand the problem and iterate on the solution.

> **Terminology:** See Appendix A.1, “Terminology and Generation Rules,” for definitions of PF, ESS, DOI, NCC, OOF, and other solution-specific abbreviations.

## Highlights

- **Result:** Before the deadline, I had to select two submissions for final evaluation, but I did not include v16, which was later revealed to have a Private score of **7.974**. The selected submissions produced the official result of **242 / 6,125 teams (top 4.0%, Private RMSE 8.370)**.
- **Solution:** I used a Particle Filter to construct a physically smooth TVT baseline from the well trajectory and the correspondence between observed GR and typewell GR. TabM then learned the correction from that baseline using well-trajectory geometry; GR differences, local statistics, and matching scores; the PF prediction and confidence measures (trajectory-hypothesis spread and ESS); known-section backtests; virtual DOI; neighboring formations; and azimuth.
- **Validation:** I used 5-fold Group CV over 773 wells and enforced a leakage-safe pipeline in which neither spatial features nor backtests could access the unknown suffix TVT.
- **Best model:** A fixed blend of direction-specific TabM models and an Azimuth TabM achieved OOF **7.8648**, Public **7.995**, and Private **7.974**.
- **Conclusion:** The most reproducible gains came from a physical baseline, leakage-safe well-level CV, and a simple fixed average of two models that performed well on different wells: the direction-specific TabM and the Azimuth TabM. In contrast, GR matching could not reliably choose the correct TVT path from several plausible candidates and tended to shrink large corrections toward the center.

## Results

- **Official final rank: 242 / 6,125 teams (Private RMSE 8.370)**
- Public Leaderboard: **RMSE 7.527, rank 2,638**
- Unselected v16: **Private RMSE 7.974** (the best of all 25 submissions, revealed after the competition)

Before the deadline, I had to designate two submissions for final evaluation using the Public score and Local CV. I did not place the later **blend of direction-specific TabM models and the Azimuth TabM (v16)** in either slot, so the official Private score was `8.370`. After the competition revealed the Private scores of all submissions, the unselected v16 was my best at `7.974`. This value became available only after the competition and therefore could not have informed the decision to select v16 at the time.

## 1. Problem

[ROGII - Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/overview) was a regression competition in which the goal was to predict **TVT (True Vertical Thickness)** for an unknown suffix of a horizontal well. The available clues were `MD / X / Y / Z / GR / TVT` in the known section of the horizontal well and `TVT / GR` from a typewell. The metric was row-level RMSE.

The main difficulty was that similar GR patterns could occur at multiple depths, making it easy to select the wrong correspondence, while trajectory, geology, and log characteristics also varied substantially from well to well.

## 2. Solution Overview

The final approach was based on a simple principle: **use a physical model for the broad trajectory, then use machine learning only to correct its errors**.

```text
Horizontal well + typewell
    ↓
Generate a TVT baseline and uncertainty with a Particle Filter
    ↓
Add trajectory, GR correspondence, backtest, spatial, and azimuth features
    ↓
Use TabM to regress residual = true TVT - PF TVT
    ↓
Blend TVT-decreasing and TVT-increasing expert TabMs with the Azimuth model
```

### Particle Filter baseline

To separate vertical movement of the wellbore from the formation trajectory, the particle state used the structural coordinate `S = TVT + Z` and its rate of change. Starting from the last known TVT, Sequential Monte Carlo tracked the unknown section while matching the observed GR against the reference GR from the typewell.

The initial implementation drew on Corenflos et al., [*Differentiable Particle Filtering via Entropy-Regularized Optimal Transport*](https://proceedings.mlr.press/v139/corenflos21a.html), and its public implementation, `JTT94/filterflow`. I ported the classical SMC components to PyTorch. The final solution, however, used **systematic resampling** only when ESS fell below 50% of the particle count. It did not implement entropy-regularized optimal transport, Sinkhorn iterations, or differentiable resampling, which are the central contributions of that paper, and the PF was not trained end-to-end by gradient descent. The final method was therefore a bootstrap Particle Filter, not a Differentiable Particle Filter.

The Particle Filter was not accurate enough on its own, but it provided a stable foundation with several useful outputs:

- A physically smooth TVT baseline
- Uncertainty measures such as posterior variance, ESS, and between-chain spread
- Candidate correspondences to the typewell and measures of their ambiguity
- Per-well backtest errors obtained by pseudo-hiding part of the known section

### Residual learning with TabM

TabM learned `true TVT - PF TVT`, not TVT itself. Its inputs were roughly 1,000 inference-time features covering the well trajectory; GR lags, differences, and local statistics; PF state and uncertainty; shifted typewell correlations; virtual DOI features that mimic different reference-GR response widths; known-section backtests; neighboring formations; and azimuth.

Validation used 5-fold Group CV with the 773 wells as groups. A random row split would place the fingerprint of the same well on both sides and produce an overly optimistic score. Spatial features also excluded validation wells from their lookup dictionary, and each training well was prevented from using itself as a neighbor.

### Domain feature engineering with a technical book and Codex

The physical feature ideas were informed by Philippe P. Theys, [*Log Data Acquisition and Quality Control*](https://books.google.com/books?id=5ZWZCgAAQBAJ) (Editions TECHNIP, 1999). I borrowed the [book through Internet Archive](https://archive.org/details/logdataacquisiti0000phil), launched its reading browser in **CDP (Chrome DevTools Protocol) mode**, and made the pages accessible to Codex. After giving Codex the competition problem and the available columns, I asked it to propose inference-time features based on discussions of measurement depth, tool response, vertical resolution, DOI, apparent dip, and related concepts.

```text
Borrow the technical book from Internet Archive
    → Let Codex inspect it through a CDP-connected browser
    → Translate the concepts into observable GR, trajectory, and typewell quantities
    → Implement them as leakage-safe features
    → Validate with well-level CV and a feature-importance proxy
```

The competition did not provide real sensors with different DOI values, so the quantities from the book could not be used directly. Instead, the response width applied to the typewell GR was treated as a **virtual DOI**, and the concept was adapted into boundary shifts across widths, zero-DOI extrapolation, apparent dip, and causal/anti-causal response features. Appendix A.9 gives the details.

These book-inspired features were more than brainstorming artifacts: **nine** appeared in the Top 30 of the within-well correlation importance proxy. `doi_boundary_position_1p0` ranked ninth and `doi_zero_boundary` ranked tenth, while boundary positions from the other virtual DOI values appeared at ranks 12–16 and 18. This ranking is based on univariate correlation, however, and does not establish causal contribution inside TabM.

### Best-submission ensemble

The best Private submission combined two model families with different error behavior:

1. A soft-routed model built from two TabMs trained separately on wells whose TVT decreased or increased, with a Focal Loss auxiliary objective in the router (5-fold OOF **7.9433**)
2. An independent TabM with explicit azimuth and geometry features along the main well axis (5-fold OOF **7.9258**)

For each training well, direction was defined from `mean(TVT_suffix - last known TVT)`. A negative value assigned the well to the **TVT-decreasing expert (internally named UP; 348 wells)**, while a positive value assigned it to the **TVT-increasing expert (internally named DOWN; 425 wells)**. UP and DOWN are internal names for the direction of change in the TVT value; they do not refer to azimuth or the physical direction of the well trajectory. The true direction is unavailable at inference time, so the router estimated continuous weights for the two experts from observable trajectory, GR, PF, and backtest features.

The blend ratio was fitted by cross-fitting while holding out entire geographic blocks, and the Azimuth weight was fixed at approximately `0.529`. I also tried an adaptive blend that changed the Azimuth weight for each well using the disagreement between the two models, growth of that disagreement toward the end of the well, and the direction router's probability and entropy. It achieved OOF `7.8660`, slightly worse than `7.8648` for the fixed blend. The simple fixed blend was therefore the best model, with Public **7.995** and Private **7.974**.

## 3. Selected Submission Results

The table below omits duplicate submissions and highlights changes in the approach.

| Stage | Model | Local CV | Public | Private |
|---|---|---:|---:|---:|
| Initial | Shape/level prior + rule-based gate | 12.40 | 12.623 | 10.847 |
| PF | Structural-coordinate PF | 9.2852 | 9.579 | 9.651 |
| PF | AR(1) whitening of consecutive GR-matching residuals | 9.2205 | 10.073 | **9.088** |
| TabM v8 | PF features + basic TabM | 8.9468 | 8.830 | 9.086 |
| TabM v10 | Virtual observation width (DOI), GR shape correlation (NCC), beam, and spatial features | 8.1657 | 7.896 | 8.367 |
| TabM v11 | Well-relative confidence features | 8.0347 | **7.527** | 8.430 |
| TabM v12 | Azimuth features | 7.9258 | 7.667 | **8.370** |
| TabM v13 | Azimuth folds 4/2/3 ensemble | — | 7.752 | 8.189 |
| TabM v14 | Non-Azimuth 5-fold ensemble | — | 7.935 | 8.253 |
| TabM v15 | Risk gate with a short-/long-term GR trend (MACD) model | 8.0493 | 8.155 | 8.381 |
| **TabM v16** | **Soft routing of TVT-decreasing/increasing models + fixed Azimuth blend** | **7.8648** | 7.995 | **7.974** |
| TabM v17 | Top-100 features + UNet1D-64 embedding | 8.0427¹ | 8.565 | 8.320 |
| TabM v18 | Float64/parity-stabilized v17 | 8.0427¹ | 8.553 | 8.298 |

¹ Fold 0 only; not directly comparable with 5-fold OOF.

## 4. What Worked and What Did Not

### What worked

- **Retaining the standard PF as the residual-learning baseline:** v16 used the standard PF, not the AR(1) variant. The standard PF scored `9.651` on Private by itself; correcting its predictions with TabM and ensembling produced `7.974`. The AR(1) result of `9.088` was a separate PF-only ablation.
- **Well-level CV:** This avoided leakage from row-level splitting and evaluated domain shift to unseen wells.
- **Uncertainty and known-section backtests:** The features represented not only the prediction but also how much the PF should be trusted for each well.
- **A simple blend of two models that were strong on different wells:** The fixed blend of the direction-specific model and the Azimuth model improved all five geographic calibration folds.
- **Inference parity checks:** Hashes of the wheel, model, and spatial context were compared with visible-test predictions to detect differences from the Notebook environment.

### What did not work

- CNN, EfficientNet, MTP, Axial Attention, and Viterbi models over the GR cost volume—an image-like table of GR mismatch for every well position and candidate TVT offset—could not select the correct correspondence reliably and did not beat PF/TabM.
- Multi-step output used a non-recursive MIMO-style design: one row of features jointly predicted the next 16 residuals, and predictions from overlapping anchors were averaged. It produced smoother curves but shrank extreme residuals toward the center and did not improve RMSE. Removing overlap averaging changed little, so the main cause was joint training of 16 outputs rather than aggregation.
- I also trained learned gates on OOF errors to choose between TabM and PF or between the standard and MACD models, either per well or per 128-row segment. Model disagreement helped indicate that a well was difficult, but did not reliably classify which prediction would have the smaller error. Likewise, allowing the direction-specific/Azimuth blend weight to vary by well did not beat the fixed blend.
- The Top-100 features plus a UNet1D embedding performed well on fold 0, but both Public and Private scores were worse than v16. I placed too much confidence in a single-fold improvement.

## 5. Retrospective

- **I chose the wrong two submissions for final evaluation.** I left out v16, which had Private `7.974`, and the official result was therefore `8.370`. Even `7.974`, however, was roughly `2–3 RMSE` worse than the first-place score, so the absolute quality of the solution was a larger issue than submission selection.
- **I attempted to implement the ROGII-related patents but could not obtain a competitive score.** A core part of the patents involves distributed representations learned from large collections of well logs using triplet networks or CNNs. No suitable pretrained representation was available, so I replaced it with a UNet trained only on the 773 available wells and hand-crafted GR similarities. This forced the core log-matching component to be a simplified approximation and was likely one reason for the weak result.
- **Attempts to mitigate shortcut learning also produced no major gain.** The high-capacity TabM could memorize training-well-specific feature patterns in addition to general geological relationships, then degrade on unseen wells. Reducing the feature count and shrinking TabM narrowed the train–validation gap, but neither produced a large OOF or Leaderboard improvement.

---

# Appendix

## A. Feature Details

### A.1 Terminology and Generation Rules

| Term | Meaning in this writeup |
|---|---|
| PF | **Particle Filter**. A Sequential Monte Carlo method that tracks many weighted TVT-trajectory hypotheses in parallel and updates their weights according to agreement with observed GR. |
| TabM | The main tabular neural network used to learn corrections to the PF baseline. It maintains multiple prediction members in a parameter-efficient form. |
| OOF | **Out-of-Fold prediction**. Each well is predicted only by a model that was not trained on that well. RMSE over the combined fold predictions was used as Local CV. |
| Learned gate / risk gate | A hard selector trained on OOF model errors to choose which of two predictors to use for each well or segment. |
| Adaptive blend | Unlike a fixed blend that uses the same ratio for every well, this method estimates a continuous per-well blend ratio from model disagreement and confidence measures. |
| Prefix / known section | The first part of a well, where `TVT_input` is available. |
| Suffix | The contiguous later section whose TVT must be predicted. GR and well trajectory remain observable in the suffix. |
| Pseudo-mask | A backtest that temporarily replaces `TVT_input` near the end of the known section with missing values and predicts it as if it were unknown. The original TVT is used only for evaluation. |
| Anchor | The final known row immediately before the suffix. `*_from_anchor` denotes a difference from this row. |
| Structural coordinate | `S = TVT + Z`, a coordinate used to separate vertical movement of the wellbore itself from TVT. |
| Typewell | The reference `TVT-GR` curve used to map the horizontal-well GR onto stratigraphic depth. |
| Hypothesis | A TVT path proposed independently by PF, beam, NCC, spatial interpolation, or another method. |
| ESS | **Effective Sample Size**. It measures how many trajectory hypotheses effectively share the Particle Filter weight. For normalized weights `w_i`, `ESS = 1 / Σw_i²`. A value near the particle count `N` means that many hypotheses remain similarly plausible, while a value near 1 means that the weight has collapsed onto only a few. This solution resampled when ESS fell to 50% of `N` or below. |
| Beam search | Path search that does not commit immediately to one TVT candidate at each location, but retains only the top few candidates in parallel. `beam` in this solution refers to the search algorithm, not a physical beam or measurement device. |
| GR cost volume | An image-model correspondence table that, for every suffix row, records the mismatch between observed GR and candidates obtained by shifting the PF TVT by several offsets. `volume` does not refer to a physical volume of rock. |
| DOI | **Depth of Investigation**. In this solution it is not a measured sensor value but a “virtual observation depth” produced by varying the smoothing width of the typewell GR. |
| NCC | **Normalized Cross-Correlation**. A cross-correlation that normalizes mean and amplitude to measure shape similarity between two GR windows. |
| EMA | **Exponential Moving Average**. A smoother that assigns larger weights to nearby observations and exponentially smaller weights to more distant ones. This solution uses MD distance rather than row count; the half-life is the physical distance at which the weight falls by half. |
| MACD | **Moving Average Convergence Divergence**. Features derived from the difference between short- and long-term EMAs of GR, representing local trends and changes in them. |
| DDPM | **Denoising Diffusion Probabilistic Model**. A self-supervised objective that progressively adds Gaussian noise to a clean sequence and trains a UNet to predict the added noise. Here it did not generate TVT; it learned the sequential structure of the top 100 hand-crafted features without TVT labels, after which the UNet1D bottleneck was extracted as a 64-dimensional embedding. This was a later experiment and was not part of the best v16 submission. |
| AR(1) | **First-order AutoRegressive model**. It represents the current error as `coefficient φ × previous-row error + new noise`, modeling error continuity across neighboring rows. |
| Residual whitening | Subtracting the persistent component predictable from the previous row and standardizing the remaining innovation. This reduces serial correlation and makes each row easier to evaluate as new evidence. |

The feature generator never reads the hidden suffix `TVT`. During training, `TVT - PF_TVT` is added as the target only after all features have been generated. Features that filter suffix GR in both directions are not leakage because GR itself is observable for every row at inference time.

### A.2 Schema of the Best v16 Submission

The base v16 cache contained **1,135 columns**. The Azimuth model generated **1,147 columns** after adding 12 more. Explicitly excluded columns and columns that were constant in a training split were then removed, leaving the following actual TabM inputs.

| Component | Generated columns | Used for training |
|---|---:|---:|
| TVT-decreasing expert (internally UP) | 1,135 | 969 |
| TVT-increasing expert (internally DOWN) | 1,135 | 967 |
| Azimuth TabM (each fold) | 1,147 | 979 |
| Soft router for the direction-specific models | 963 well-level aggregate features generated from 139 row-level sources | 898 |

The two-column difference between the direction-specific experts occurred because different columns became constant when restricted to the wells used to train each expert. At inference time, columns are selected by the names stored in each checkpoint, so later additions to the feature generator cannot alter the training-time schema.

The mutually exclusive source breakdown of the base 1,135 columns is shown below. Relative transforms such as within-suffix percentiles are counted under their source family.

| Family | Columns | Main information |
|---|---:|---|
| Well trajectory and position | 45 | MD, XYZ, displacement from anchor, derivatives, structural-rate extrapolation |
| GR time series | 140 | Differences, lags/leads, smoothing and high-pass filters, local statistics, energy |
| PF and calibration | 40 | PF path, posterior, ESS, chain evidence, GR-scale correction |
| Known-section backtest | 125 | PF error, bias, drift, and DOI-specific reliability under pseudo-masking |
| Typewell correspondence | 96 | TVT offset bank, local correlation peaks, margins, response differences |
| DOI and directional response | 464 | Virtual DOI, boundary lag, apparent dip, causal/anti-causal responses |
| Beam and NCC hypotheses | 122 | Multiple TVT paths, shape correlations, between-candidate spread, GR residual bank |
| Spatial formation | 103 | Neighboring formation surfaces, dense KNN, interpolated TVT and uncertainty |
| **Total** | **1,135** | |

The following sections describe representative columns from each family.

### A.3 Well Trajectory and Position (45 columns)

- `md_from_anchor`, `md_prediction_fraction`: Distance from the prediction start and progress through the suffix.
- `x/y/z_from_anchor`, `horizontal_distance_from_anchor`: Three-dimensional and horizontal displacement from the anchor.
- `dx_dmd`, `dy_dmd`, `dz_dmd`, `d2x_dmd2`, `d2y_dmd2`, `d2z_dmd2`: First and second derivatives of the well trajectory.
- `horizontal_rate`, `trajectory_speed`, `inclination_proxy`: Summaries of drilling direction and inclination.
- `known_structural_rate_{16,32,64,128,256,all}`: `d(TVT+Z)/dMD` estimated over several windows near the end of the known section.
- `geometry_tvt_*`, `geometry_tvt_delta_*`: GR-free geometric baselines obtained by extrapolating those rates into the suffix.

Short windows respond to recent direction changes, while long windows are more robust to noise. All scales were given to TabM so it could choose among them by well and location.

### A.4 GR Time Series (140 columns)

- `gr_gradient`, `gr_curvature`, `gr_diff_{past,future}_{1...128}`: Local boundaries and forward/backward differences.
- `gr_gaussian_*`, `gr_highpass_*`, `gr_gaussian_gradient_*`: Frequency decomposition at scales `1,2,4,8,16,32,64`.
- `gr_{mean,std,range,local_z}_{5...321}`: Local statistics over windows `5,11,21,41,81,161,321`.
- `snippet_gr_lag/lead_*`, `snippet_gr_envelope_*`, `snippet_gr_energy_*`: Sample-domain shape, envelope, and energy.
- `gr_missing`, `pf_observation_available`: Masks that distinguish missing GR from numerical interpolation.

Absolute GR is sensitive to well-specific gain and bias, so it was combined with robust z-scores relative to the known GR, local differences, ranges, and percentiles.

### A.5 PF, Uncertainty, and Calibration (40 columns)

- `pf_tvt`, `pf_structural`, `pf_*_from_anchor`: Particle Filter level predictions.
- `pf_tvt_gradient`, `pf_tvt_curvature`, `pf_structural_gradient`: Local shape of the predicted path.
- `pf_posterior_std`, `pf_ess`: Spread of the particle distribution and effective sample size.
- `pf_effective_chains`, `pf_chain_entropy`, `pf_max_chain_weight`: Agreement among 48 chains.
- `pf_log_evidence_{std,range}`: Disagreement in observation likelihood across chains.
- `pf_calibrated_{scale,offset}`, `pf_observation_sigma`: Affine GR calibration and observation noise estimated from the known section.
- `pf_minus_geometry_*`: Disagreement between the GR-based PF and trajectory-only extrapolation.

More than the PF point prediction itself, features indicating whether **multiple plausible correspondences remained** were important.

#### AR(1) residual whitening

Here, the residual is the difference between the observed GR and the typewell reference GR at a candidate TVT.

```text
residual_t = observed_GR_t - reference_GR(candidate_TVT_t) - center
```

Gain differences and local geological discrepancies in GR persist across several rows. Treating adjacent residuals as independent would therefore count the same bias repeatedly as new evidence. I robustly estimated a per-well AR(1) coefficient `φ` from the known section and evaluated the following innovation instead.

```text
residual_t = φ × residual_(t-1) + innovation_t
innovation_t = residual_t - φ × residual_(t-1)
```

For example, if the previous residual is `+10` and `φ=0.9`, a next residual of `+9` is almost expected and is weak evidence for a new alignment. A sudden change to `-5`, however, produces a large innovation and gives the candidate TVT a low likelihood. Whitening therefore emphasizes **unexpected residual changes** rather than persistent bias.

The coefficient `φ` was fitted on consecutive finite-GR pairs in the known section using iteratively reweighted regression to reduce the influence of outliers. After a run of `gap` missing rows, the correlation was decayed to `φ^gap`. At inference time, the likelihood was a 50/50 mixture of the original pointwise Student-t likelihood and the Student-t likelihood of the AR(1) innovation.

For the PF alone, this improved CV from `9.2852 → 9.2205` and Private from `9.651 → 9.088`, but worsened Public from `9.579 → 10.073`. Because the result was unstable across splits, AR(1) was disabled when generating TabM features for the best v16 model, which used the standard PF with Public `9.579` as the shared baseline. AR(1) whitening was therefore a PF-only ablation, not part of the best ensemble.

### A.6 Known-Section Backtest (125 columns)

For up to the final 512 rows of known TVT, I temporarily replaced only `TVT_input` with `NaN` to create a pseudo-suffix and reran the same PF used in production. GR, MD, and XYZ remained available, just as they do in the real suffix. The predictions were then compared with the saved original TVT. This measured PF bias and fragility for that well without reading any target from the unknown suffix.

- `backtest_{rmse,mae}`: Basic PF accuracy for that well.
- `backtest_residual_{mean,median,std,q10,q90}`: Bias and error distribution.
- `backtest_last_residual`, `backtest_residual_rate_*`: Tendency of the error to grow toward the suffix.
- `backtest_posterior_std_*`, `backtest_ess_mean`: Whether uncertainty agreed with realized error.
- `backtest_doi_{rmse,bias,drift}_*`: Error and direction under different response widths.
- `backtest_doi_best_radius`, `backtest_doi_entropy`: Best virtual DOI and ambiguity of that choice.

This family acts as a per-well self-diagnostic available without the target. It is essential not to mix validation or test suffixes into the backtest.

### A.7 Typewell Correspondence, Beam, and NCC (218 columns)

#### Pointwise offset bank

`reference_gr_offset_*` reads the typewell GR after shifting the PF-indicated TVT by `{-12,-8,-6,-4,-3,-2,-1,0,1,2,3,4,6,8,12} ft`. The difference from observed GR is stored as `reference_residual_offset_*`, then summarized into the following columns describing the best offset, margin over the runner-up, and local curvature:

- `reference_best_point_offset`
- `reference_best_point_residual`
- `reference_point_margin`
- `reference_local_range`, `reference_local_std`

#### Sequence hypotheses

- `snippet_beam_{cons,loose,vcons,sm5,vloose,mid,stiff}`: Seven beam paths with different transition constraints.
- `snippet_beam_{mean,median,std,range}`: Center and disagreement of the beam candidates.
- `snippet_ncc_path_{8,15,25}`: Paths from normalized cross-correlation at three scales.
- `snippet_ncc_score_*`, `snippet_ncc_path_std`: Correlation-peak strength and disagreement across scales.
- `snippet_*_gr_residual_*`: GR residual surfaces at several offsets around the anchor, beam, NCC, and wide-PF paths.

These paths were not averaged directly into a prediction. Their differences from PF and their between-candidate spread were passed to TabM. A false peak can destroy a single hard path, but the candidate set can still be a useful feature because it exposes the failure pattern itself.

#### Beam-search computation

Beam search finds a path that maps suffix GR onto positions along the typewell GR one row at a time. It starts at the last known TVT. At each suffix row, every current candidate moves the typewell index by one of `-2,-1,0,+1,+2`. The candidate path cost is approximately:

```text
cumulative cost += (observed GR - typewell GR)² / error_scale
                   + movement_cost × |change in typewell index|
```

A path has lower cost when GR matches well and the path does not jump abruptly. Retaining every possibility would cause a combinatorial explosion, so only `beam_size` distinct low-cost TVT candidates are kept at each row. The final TVT path is recovered by tracing parent links backward from the best terminal candidate. The name “beam” comes from this narrow bundle of candidates searched in parallel.

The solution used seven configurations—`cons / loose / vcons / sm5 / vloose / mid / stiff`—with beam widths from `8–20` and different movement penalties, GR-error scales, and prior-smoothing widths. For example, `vcons` and `stiff` have large movement penalties and prefer smooth paths, whereas `loose` and `vloose` move more readily in response to GR matches. No single path was declared correct; mean/median/std/range and differences from PF were used as features.

#### NCC (Normalized Cross-Correlation)

NCC standardizes each of two GR windows to mean zero and standard deviation one, then takes their inner product. Conceptually, for windows `a` and `b` of width `W`:

```text
NCC(a, b) = mean(((a - mean(a)) / std(a))
                 * ((b - mean(b)) / std(b)))
```

Consequently, NCC is high when the sequence of peaks and valleys is similar, even if GR gain and offset differ. Every candidate window in the known prefix was compared with the window at each suffix location, and the known-side TVT with maximum NCC was used as the correspondence.

The half-window sizes were `8 / 15 / 25`, giving actual widths of `17 / 31 / 51` rows. The three paths were weighted by a softmax of their NCC scores to form `snippet_ncc_ensemble`; path standard deviation across scales and score mean/std/range were also provided. A high NCC can still select a different but similar geological layer, so disagreement with PF and beam was important in addition to the score itself.

### A.8 GR Cost Volume: Correspondence Candidates for Image Models

The GR cost volume is a tensor that represents, for every suffix row, whether a candidate near the PF-indicated TVT matches observed GR more closely. For row `i` and candidate TVT offset `δ`, it reads reference GR near `PF_TVT[i] + δ` from the typewell and computes its mismatch with observed GR.

```text
                    candidate TVT offset δ
                 -12  -8  ...   0  ...  +8  +12 ft
suffix row i=1    cost cost ... cost ... cost cost
           i=2    cost cost ... cost ... cost cost
           ...     ...  ...     ...     ...  ...
```

The implementation used 15 offsets, `{-12,-8,-6,-4,-3,-2,-1,0,1,2,3,4,6,8,12} ft`, and a tensor shape of `[rows, 4 channels, 15 offsets]`. The four channels were:

- `signed_gr_residual`: Observed GR minus reference GR, preserving the sign of the mismatch.
- `absolute_gr_residual`: Absolute value of the above; smaller means a closer GR match.
- `depth_gradient_residual`: Mismatch between adjacent-row GR changes, measuring whether the rise or fall of a peak/valley aligns.
- `candidate_tvt_offset`: The offset coordinate normalized to `-1–1`.

GR was standardized with a robust scale derived from the within-well median and MAD, and extreme values were clipped. The result is therefore a matching cost that partly absorbs well-specific amplitude differences, rather than raw GR alone.

`cost volume` is a term from image correspondence. It means that the method retains every combination of **position × displacement candidate** rather than committing immediately to one candidate per position. Here, `volume` means a three-dimensional array of stacked channels, not a physical body of rock. If a correct TVT path exists, a valley of low absolute residuals should extend along the row axis. I tried to follow such valleys with CNNs, EfficientNet, Axial Attention, and Viterbi. Similar GR patterns created many false valleys, however, and these image/path models ultimately failed to beat PF/TabM. The tensor itself was not an input to the best v16 TabM; it was used mainly in a separate line of image-model experiments.

The ambiguity was quantified on the 155 wells and 752,564 rows in fold 0. The correlation between the per-row offset with minimum GR mismatch and the true correction was `-0.003`, so simple local GR agreement provided almost no selection signal. In addition, 13.08% of true corrections lay outside the then-current `±12 ft` cost-volume range. The GR-image Axial model had RMSE `3.84` inside the range and `23.72` outside it. After widening the search range to `±80 ft`, an MTP model output seven full trajectories; its selected result had RMSE `9.4725`, while the candidate oracle—choosing the best path with access to the truth—had RMSE `6.2688`. Thus candidate generation did suffer from insufficient range, but after widening the range, candidate **selection**, not merely candidate absence, remained a major problem.

The direct inspiration for the Axial Transformer experiments was the Kaggle video [*Kaggle Winners Walkthroughs: Jane Street Real-Time Market Data Forecasting with Team Patrick Yam*](https://www.youtube.com/watch?v=lfzzPZZyzjE). The video presented a two-dimensional architecture that processed the cross-sectional axis with self-attention and the time axis with a GRU. I mapped those axes to `depth × trajectory candidates`: at each depth, self-attention compared 49 candidate TVT trajectories, while a bidirectional GRU processed each trajectory along depth. Later experiments extended this to `depth × TVT offset` and also tried hard-path recovery with Viterbi.

### A.9 DOI (Depth of Investigation) and Directional Response (464 columns)

This family was designed by having Codex read Philippe P. Theys’s *Log Data Acquisition and Quality Control* through a CDP-connected browser and adapting its discussions of depth mismatch, tool response, vertical resolution, DOI, and apparent dip to this competition.

In general, DOI describes how far or how deeply a measurement device observes into the region surrounding the borehole. The competition did not provide multiple sensors with different DOI values, so I applied Gaussian responses of varying widths to the typewell GR and treated the smoothing width as a **virtual DOI**. This does not estimate a real tool DOI; it is a proxy for describing how a boundary would appear under shallower or deeper observation. The radii were `0, 0.25, 0.5, 1, 2, 4, 8 ft`.

- `doi_response_*`, `doi_gradient_*`, `doi_curvature_*`: Reference curves at each response width.
- `doi_boundary_{position,strength,margin,polarity,width,uncertainty}_*`: Position and quality of formation boundaries.
- `doi_corr_{lag,height,margin,sharpness,entropy}_*`: Local correlation surface against observed GR.
- `doi_pair_*_boundary_lag`, `*_apparent_dip`: Apparent dip inferred from boundary displacement between adjacent DOI values.
- `doi_zero_boundary`, `doi_boundary_slope`, `doi_boundary_regression_r2`: Result and goodness of fit when extrapolating the DOI-to-boundary-position relationship to zero DOI.
- `directional_*_{causal,anti,centered}_*`: One-sided responses that account for drilling direction.
- `directional_induction_lag_score_*`: Phase difference between shallow and deep responses.

The features represented not only the boundary position at a single DOI, but also stability across radii, lag sign, and regression uncertainty.

For example, if boundary positions detected at virtual radii `r1, r2` are `z1, z2`, then `(z2-z1)/(r2-r1)` is used as a proxy for apparent dip. A boundary that barely moves as the width changes is interpreted as a stable correspondence, while a large displacement or split correlation peak indicates uncertainty.

### A.10 Spatial Formation Features (103 columns)

Six formation surfaces from the training wells—ANCC, ASTNU, ASTNL, EGFDU, EGFDL, and BUDA—were interpolated as local planes over XY.

- `spatial_*_formation`, `spatial_*_tvt`: Formation/TVT estimates from neighboring wells.
- `spatial_*_offset_{early,mid,late,weighted}`: Position-specific offsets within a well.
- `spatial_*_known_rmse`: Consistency of the spatial hypothesis over the known section.
- `spatial_formation_neighbor_distance`: Distance to the reference well.
- `spatial_formation_tvt_{std,range}`: Variation across neighbors.
- `spatial_dense_*`: An independent spatial hypothesis and uncertainty from dense ANCC KNN.

In CV, validation wells were removed from the spatial dictionary itself. When generating training features, the target training well was also excluded from its own neighbor set, so there was no route to retrieve the true formation of the same well.

### A.11 GR MACD (Moving Average Convergence Divergence, 48 columns)

MACD is normally a trend indicator for financial time series. Here, GR replaced price and physical MD replaced time. Let the short- and long-scale exponential moving averages along depth be `EMA_fast` and `EMA_slow`. The basic quantities were:

```text
MACD      = EMA_fast(GR) - EMA_slow(GR)
signal    = EMA_signal(MACD)
histogram = MACD - signal
```

The purpose was to separate GR changes visible only at short scales from longer geological trends. Using MD increments instead of row indices preserved a physical half-life even when sampling intervals differed.

The four `(fast, slow, signal)` half-life triplets were `(0.5,2,1) / (1,4,2) / (2,8,4) / (4,16,8) ft`. Since suffix GR is observable for every row, I computed both a forward version along the drilling direction and a reverse version in the opposite direction. The resulting 12 views × 4 scales produced 48 columns:

- Forward/reverse MACD, signal, and histogram
- `symmetric_*`, the average of forward and reverse
- `directional_*`, the difference between forward and reverse
- `normalized_macd`, `normalized_histogram`, divided by local MACD amplitude

On fold 0, adding MACD improved generic TabM from `8.1463` to `8.1105`, but only 69 of 155 wells improved while 86 worsened, and the 95% well-bootstrap interval crossed zero. v15 submitted a risk gate with the MACD model, but its Private score was `8.381`, so it was not included in the best v16 configuration. The 48 MACD columns are therefore not part of the v16 base schema of 1,135 columns described above.

### A.12 Additional Azimuth Features (12 columns)

The Azimuth TabM added the following features to the base schema:

```text
azimuth_sin / azimuth_cos
azimuth_axis_alignment / azimuth_axis_cross_alignment
azimuth_axis_angular_distance
azimuth_axis_parallel_rate / azimuth_axis_cross_rate
suffix_azimuth_sin / suffix_azimuth_cos
suffix_azimuth_axis_alignment
suffix_azimuth_axis_angular_distance
suffix_azimuth_axis_side
```

Angles were converted to sine/cosine rather than used directly. The features also represented components parallel and perpendicular to the main well axis and the side relative to that axis. Although only 12 columns were added, they improved 5-fold OOF from `7.9508` for the non-Azimuth generic TabM to `7.9258`. In v16, the Azimuth TabM served as an independent ensemble member that performed well on different wells.

### A.13 Relative Features and Feature Selection

Absolute values can act as well-ID fingerprints, so `minmax` and tie-aware `percentile` transforms were also generated. v16 did not include every relative feature indiscriminately. It first excluded all `*_minmax` and `*_percentile` features, then restored suffix percentiles only for the following confidence-related groups:

- PF: Posterior standard deviation and ESS
- Typewell match: Best residual, margin, and local range/std
- Beam/NCC: Path spread, score, and GR energy
- Hypothesis: Between-candidate std/range

Features that directly extrapolated known TVT—`snippet_zrate_*`, `snippet_known_tvt_*`, and `snippet_tvt_trend_*`—were excluded. Columns that were constant or nearly constant within a fold’s training split were also removed automatically.

### A.14 Well-Level Router Features for the Direction-Specific Models

The router did not produce a separate weight for each row. It produced one pair of soft weights per well for the TVT-decreasing and TVT-increasing models. It aggregated 139 inference-time row-level sources, each model’s correction and ensemble standard deviation, and differences between models over the entire well using `mean / std / min / max / last`.

Each TVT hypothesis was also converted into an offset from a horizontal-line baseline, then summarized with `mean / std / last / slope / positive fraction / signed fraction / absolute mean`. This produced 963 columns; after constant columns were removed, 898 were passed to the router. The objective was not direction classification alone: it optimized row-weighted MSE of the final TVT, with Focal Loss added as an auxiliary term and lower weights assigned to ambiguous direction labels.

### A.15 Reduced v17/v18 Features and UNet1D

This was a later experiment separate from the best v16 submission. From 1,561 hand-crafted columns, I computed within-training-well correlations with the target residual, removed 188 columns that did not vary within wells, and selected the top 100. Their sequences were passed through a UNet1D trained with DDPM without TVT supervision, adding a 64-dimensional bottleneck embedding.

```text
Top 100 hand-crafted features
  + 64 UNet1D embedding columns from a 64-point window / stride 32
  = 164 TabM input columns
```

The embedding was centered by subtracting its per-well column means to weaken well-specific offsets. Gaussian noise with standard deviation `0.05` was added to standardized inputs only during TabM training. Fold-0 RMSE was `8.0427`, but the Leaderboard scores were worse than v16, so this experiment is not part of the final feature-engineering conclusions.

## B. Independent Baseline Derived from Public Patents

Separately from the main PF × TabM solution, I read four public patents and translated them into an independent approach using only columns observable in the competition. Of the four, [US20190106974A1](https://patents.google.com/patent/US20190106974A1/en) lists Rogii Inc as the assignee and Igor Kuvaev and Igor Uvarov as the inventors. The other three list RNA Capital Inc as the assignee, but all also include both inventors. I therefore treated the collection as having a documented connection to ROGII rather than merely sharing the same field. This investigation does not establish any corporate relationship between RNA Capital Inc and ROGII.

The first patent in particular projects horizontal-well logs onto TVT, compares them with vertical typewell logs, and updates a structural model using formation dip, thickness, and nearby wells. This closely matches the competition task of predicting unknown-suffix TVT from horizontal GR and typewell GR. I implemented the following components from the four patents:

- `tail_short/long`: Robust short- and long-term extrapolation from the end of known TVT.
- `geometry_short/long`: Extrapolation along the trajectory using the formation surface `U = Z + TVT` and apparent dip.
- `spatial`: Estimation of a local 2D structural gradient from directional derivatives observed in nearby wells.
- `log_big_segment`: Receding-window beam search using typewell GR and known horizontal GR as references, with multi-scale correlation, absolute differences, and dip smoothness.
- Well-level OOF calibration of each candidate’s regression covariance or beam posterior variance, followed by uncertainty-aware blending.

The saved 5-fold well-level OOF results covered 773 wells and 3,783,989 rows. Among the individual candidates, `flat`, which holds the TVT at the prediction start, was best; none of the patent-derived candidates beat it alone. Their errors were partly complementary, however, so the OOF-calibrated blend did improve over `flat`.

| Configuration | OOF RMSE | Interpretation |
|---|---:|---|
| `flat` | 15.9099 | Lower-bound model that holds the prediction-start TVT over the entire suffix. |
| `spatial` | 23.2899 | Local structural gradient inferred from nearby wells. |
| `geometry_short` | 42.2560 | Short-window formation-surface extrapolation. |
| `log_big_segment` | 43.1579 | Long-segment GR beam adapted from the patent’s big-segment comparison. |
| `geometry_long` | 48.6079 | Long-window formation-surface extrapolation. |
| `tail_short` | 80.9263 | Short-term trend extrapolation of known TVT. |
| `tail_long` | 123.2281 | Long-term trend extrapolation of known TVT. |
| Calibrated ensemble of seven candidates | **14.3901** | Improved over `flat` by 1.5198, but remained far behind the main solution. |
| Above + UNet1D embedding for GR | **14.3495** | Added only 0.0406 improvement. |

This was not a full reproduction of the patents. Formation tops, seismic data, structural maps, and geomodels were not provided to the test set under the same conditions. Survey covariance was also unavailable, making it impossible to construct a physical Ellipsoid of Uncertainty. I omitted unconstrained formation-thickness stretch/squeeze and the human-in-the-loop process of comparing candidates and updating the interpretation. This ablation therefore shows only that my automated translation of the public descriptions into the competition columns was not competitive; it is not a general evaluation of the patented methods.

## C. Top-30 Feature-Importance Proxy

TabM does not provide a standard feature importance analogous to split gain in tree models. I therefore used only the 618 training wells and 3,031,425 rows from fold 0 and, within each well, subtracted the means of both each feature and the target `TVT - PF_TVT`. Pearson correlation `r` was then used as an importance proxy, ranked by descending `|r|`.

This method weakens shortcuts from absolute offsets between wells, but it is still **univariate association, not contribution inside TabM or a causal effect**. Correlated derived columns can occupy several top ranks and should not be counted as independent effects. This is the ranking used to select the Top-100 features for v17/v18, not permutation importance specific to the full-feature v16 model.

| Rank | Feature | Family | Correlation `r` | Meaning |
|---:|---|---|---:|---|
| 1 | `pf_tvt` | PF | -0.3298 | TVT baseline produced by the Particle Filter. |
| 2 | `pf_tvt_from_anchor` | PF | -0.3298 | Difference between PF TVT and the last known TVT. |
| 3 | `snippet_beam_stiff_minus_pf` | Beam | +0.3243 | Difference between the stiff beam path and PF path. |
| 4 | `snippet_beam_vcons_minus_pf` | Beam | +0.3212 | Difference between the very-conservative beam path and PF. |
| 5 | `snippet_beam_cons_minus_pf` | Beam | +0.3192 | Difference between the conservative beam path and PF. |
| 6 | `snippet_beam_sm5_minus_pf` | Beam | +0.3178 | Difference between the strongly smoothed beam path and PF. |
| 7 | `snippet_beam_mid_minus_pf` | Beam | +0.3174 | Difference between the medium-setting beam path and PF. |
| 8 | `spatial_dense_minus_pf` | Spatial | +0.3167 | Difference between dense spatially interpolated TVT and PF. |
| 9 | `doi_boundary_position_1p0` | DOI | -0.3159 | Boundary TVT detected with virtual DOI 1.0 ft. |
| 10 | `doi_zero_boundary` | DOI | -0.3131 | TVT obtained by extrapolating boundaries from multiple DOI values to zero DOI. |
| 11 | `snippet_beam_loose_minus_pf` | Beam | +0.3112 | Difference between the loose beam path and PF. |
| 12 | `doi_boundary_position_2p0` | DOI | -0.3038 | Boundary TVT detected with virtual DOI 2.0 ft. |
| 13 | `doi_boundary_position_0p5` | DOI | -0.3035 | Boundary TVT detected with virtual DOI 0.5 ft. |
| 14 | `doi_boundary_position_0p25` | DOI | -0.3011 | Boundary TVT detected with virtual DOI 0.25 ft. |
| 15 | `doi_boundary_position_0p0` | DOI | -0.2990 | Boundary TVT detected from unsmoothed reference GR. |
| 16 | `doi_boundary_position_4p0` | DOI | -0.2958 | Boundary TVT detected with virtual DOI 4.0 ft. |
| 17 | `snippet_beam_vloose_minus_pf` | Beam | +0.2930 | Difference between the very-loose beam path and PF. |
| 18 | `doi_boundary_position_8p0` | DOI | -0.2808 | Boundary TVT detected with virtual DOI 8.0 ft. |
| 19 | `doi_zero_boundary_minus_geometryall` | DOI/Geometry | -0.1779 | Difference between the zero-DOI boundary and geometric extrapolation over the full known section. |
| 20 | `pf_minus_geometry_all` | PF/Geometry | -0.1717 | Difference between the PF path and GR-free geometric extrapolation. |
| 21 | `spatial_astnl_minus_pf` | Spatial | +0.1433 | Difference between the spatial TVT hypothesis from the ASTNL surface and PF. |
| 22 | `spatial_ancc_minus_pf` | Spatial | +0.1420 | Difference between the spatial TVT hypothesis from the ANCC surface and PF. |
| 23 | `spatial_egfdu_minus_pf` | Spatial | +0.1416 | Difference between the spatial TVT hypothesis from the EGFDU surface and PF. |
| 24 | `spatial_astnu_minus_pf` | Spatial | +0.1404 | Difference between the spatial TVT hypothesis from the ASTNU surface and PF. |
| 25 | `spatial_egfdl_minus_pf` | Spatial | +0.1393 | Difference between the spatial TVT hypothesis from the EGFDL surface and PF. |
| 26 | `spatial_buda_minus_pf` | Spatial | +0.1393 | Difference between the spatial TVT hypothesis from the BUDA surface and PF. |
| 27 | `spatial_dense_tvt` | Spatial | +0.1262 | Spatial TVT path produced by dense ANCC KNN. |
| 28 | `spatial_dense_tvt_weighted` | Spatial | +0.1262 | Dense spatial TVT that weights more recent known-section offsets more strongly. |
| 29 | `spatial_dense_tvt_late` | Spatial | +0.1262 | Dense spatial TVT using offsets from the final 50 known rows. |
| 30 | `pf_posterior_std` | PF uncertainty | -0.1240 | Posterior TVT standard deviation indicated by the particle distribution. |

The Top 30 contains many more **differences between PF and alternative paths** than direct PF quantities. Beam, virtual DOI, and spatial formation features solve the same TVT correspondence problem in different ways, and their disagreement indicates the direction in which PF may need correction.

Among the virtual DOI features inspired by the book, eight are pure DOI features and **nine of the Top 30** include `doi_zero_boundary_minus_geometryall`. Beginning with `doi_boundary_position_1p0` at rank 9 and `doi_zero_boundary` at rank 10, boundary positions from all seven virtual DOI values appear by rank 18. This suggests that domain knowledge about “boundary position under different observation widths” was associated with the target. Because correlated derived features occupy multiple positions, however, the nine entries cannot be interpreted as nine independent effects.

## D. Implementation and Compute Environment

Most of the implementation was completed with assistance from OpenAI Codex, primarily **GPT-5.5 (reasoning effort: extra high)** and **GPT-5.6-SOL (reasoning effort: extra high)**. The main compute environment was:

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 (32 GB) |
| CPU | AMD Ryzen 7 9800X3D |
| Memory | 192 GB |

## E. References and Related Work

The following are the original or representative sources corresponding to the implementation and discussion in this writeup. I borrowed Theys’s technical book from Internet Archive and used it for feature design by having Codex read it through a CDP-connected browser. The other entries are original or representative papers for the algorithms and models I implemented; they do not imply that I reproduced the paper settings exactly.

### Final solution and feature design

| Reference | Relationship to this writeup |
|---|---|
| Philippe P. Theys. [*Log Data Acquisition and Quality Control*](https://books.google.com/books?id=5ZWZCgAAQBAJ). Editions TECHNIP, 1999. [Internet Archive lending page](https://archive.org/details/logdataacquisiti0000phil) | Inspired virtual DOI, boundary, and directional-response features from depth mismatch, tool response, vertical resolution, DOI, and apparent dip. |
| N. J. Gordon, D. J. Salmond, A. F. M. Smith. [“Novel Approach to Nonlinear/Non-Gaussian Bayesian State Estimation”](https://doi.org/10.1049/ip-f-2.1993.0015). *IEE Proceedings F*, 1993. | Foundation of the bootstrap Particle Filter / Sequential Monte Carlo used for the TVT baseline and posterior uncertainty. |
| Adrien Corenflos, James Thornton, George Deligiannidis, Arnaud Doucet. [“Differentiable Particle Filtering via Entropy-Regularized Optimal Transport”](https://proceedings.mlr.press/v139/corenflos21a.html). ICML 2021. | Reference for the `JTT94/filterflow` classical SMC implementation ported to PyTorch. The proposed OT/Sinkhorn resampling and end-to-end differentiable learning were not used. |
| Yury Gorishniy, Akim Kotelnikov, Artem Babenko. [“TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling”](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html). ICLR 2025. | Main tabular model used to regress PF residuals, with multiple members in a parameter-efficient ensemble. |
| Yury Gorishniy, Ivan Rubachev, Artem Babenko. [“On Embeddings for Numerical Features in Tabular Deep Learning”](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html). NeurIPS 2022. | Background for the Piecewise Linear Embeddings used in the TabM inputs. |
| Tsung-Yi Lin et al. [“Focal Loss for Dense Object Detection”](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.html). ICCV 2017. | Auxiliary loss for the TVT-direction router. The original paper concerns object detection; here it was adapted to classify ambiguous direction labels. |
| J. P. Lewis. [“Fast Normalized Cross-Correlation”](https://www.cs.swarthmore.edu/~turnbull/cs97/f08/paper/Lewis95.pdf). Extended version of “Fast Template Matching,” Vision Interface 1995. | Representative reference for NCC used in GR-window shape matching. This implementation constructed multi-window paths and peak-quality features. |

### Independent patent-derived experiments

| Public patent | Relationship to this writeup |
|---|---|
| Igor Kuvaev, Igor Uvarov. [US20190106974A1, “Systems and methods for horizontal well geosteering”](https://patents.google.com/patent/US20190106974A1/en). Assignee: Rogii Inc. | Variable formation thickness/dip, TVT projection of horizontal logs, typewell-log comparison, and constraints from nearby wells, seismic data, maps, and geomodels. The source most directly aligned with this competition. |
| Igor Uvarov, Igor Kuvaev. [US20250277438A1, “Well Anti-Collision Using A Stratigraphic Factor Model”](https://patents.google.com/patent/US20250277438A1/en). Assignee: RNA Capital Inc. | Used TVT/TST stratigraphic separation between wells to design the neighboring-well structural-gradient candidate. |
| Igor Uvarov, Igor Kuvaev. [US20260103973A1, “Drilling Optimization Method”](https://patents.google.com/patent/US20260103973A1/en). Assignee: RNA Capital Inc. | Inspired the short/long geometry candidates from TVT scaling and apparent dip across vertical and horizontal wells. |
| Ivan Denisenko, Oleg Kushmantsev, Igor Uvarov, Igor Kuvaev. [US12607110B2, “Methods for assisted and automated horizontal well geosteering”](https://patents.google.com/patent/US12607110B2/en). Assignee: RNA Capital Inc. | Inspired the `log_big_segment` beam from big segments, sliding intervals, GR correlation/RMSE/absolute difference, multiple candidates, and confidence. Its triplet-embedding embodiment also motivated the later UNet experiments. |

### Path search and later/unused experiments

| Reference | Relationship to this writeup |
|---|---|
| Andrew J. Viterbi. [“Error Bounds for Convolutional Codes and an Asymptotically Optimum Decoding Algorithm”](https://doi.org/10.1109/TIT.1967.1054010). *IEEE Transactions on Information Theory*, 1967. | Used to recover the minimum-cost path over the GR cost volume with transition penalties between rows. |
| Mingxing Tan, Quoc V. Le. [“EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks”](https://proceedings.mlr.press/v97/tan19a.html). ICML 2019. | EfficientNet-B0 experiment that treated the four-channel GR cost volume as an image. |
| Henggang Cui et al. [“Multimodal Trajectory Predictions for Autonomous Driving using Deep Convolutional Networks”](https://doi.org/10.1109/ICRA.2019.8793868). ICRA 2019. | Inspiration for the MTP/WTA loss that output several complete TVT trajectories with probabilities and regressed only the candidate closest to the target. |
| Gianluca Bontempi. [“Long Term Time Series Prediction with Multi-Input Multi-Output Local Learning”](https://research.cs.aalto.fi/aml/Publications/Publication118.pdf). *Proceedings of the 2nd European Symposium on Time Series Prediction*, pp. 145–154, 2008. | Original MIMO strategy that jointly predicts the next `H` values from one input. This is the closest conceptual match to TabM multi-step with `output_horizon=16`. The implementation did not reproduce local learning, and no record remains showing that this paper was directly consulted at the time. |
| Souhaib Ben Taieb, Gianluca Bontempi, Amir F. Atiya, Antti Sorjamaa. [“A Review and Comparison of Strategies for Multi-step Ahead Time Series Forecasting Based on the NN5 Forecasting Competition”](https://doi.org/10.1016/j.eswa.2012.01.039). *Expert Systems with Applications* 39(8), pp. 7067–7083, 2012. [arXiv](https://arxiv.org/abs/1108.3259) | Review comparing recursive, direct, and multiple-output multi-step forecasting strategies. It supports describing the 16-output TabM as a non-recursive MIMO-style model. Averaging overlapping anchors was specific to this implementation. |
| Kaggle. [*Kaggle Winners Walkthroughs: Jane Street Real-Time Market Data Forecasting with Team Patrick Yam*](https://www.youtube.com/watch?v=lfzzPZZyzjE). YouTube. | Direct inspiration for the Axial Transformer experiments. The video’s “cross-sectional-axis attention + time-axis GRU” was mapped to “trajectory-candidate-axis attention + depth-axis BiGRU.” |
| Jonathan Ho et al. [“Axial Attention in Multidimensional Transformers”](https://arxiv.org/abs/1912.12180). 2019. | Original method and terminology behind Axial Attention. The direct implementation idea came from the Jane Street solution video above. |
| Hugging Face. [`UNet1DModel` source code (Diffusers v0.39.0)](https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/models/unets/unet_1d.py). | The 1D U-Net implementation actually used in the later experiments. It took sequences of the top 100 hand-crafted features and added the 64-dimensional mid-block (bottleneck) representation to TabM. |
| Jonathan Ho, Ajay Jain, Pieter Abbeel. [“Denoising Diffusion Probabilistic Models”](https://proceedings.neurips.cc/paper_files/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html). NeurIPS 2020. | DDPM experiment that learned a UNet1D embedding from hand-crafted feature sequences without TVT supervision. |
