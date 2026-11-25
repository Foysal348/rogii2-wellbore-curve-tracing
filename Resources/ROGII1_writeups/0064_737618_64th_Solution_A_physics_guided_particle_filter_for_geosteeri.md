# 64th Solution - A physics-guided particle filter for geosteering TVT prediction

Authors: Ahmad Abdou Malick Diop, Makhou Metzo | votes 1 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/737618

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F34067179%2Fb16a5b02131c10d3cefeb502a69ed3f9%2Frogii_chart_ablation_en.png?generation=1787745029832091&alt=media)

# Rogii — Wellbore Geology Prediction: 64th / 6125 (top ~1%)

## TL;DR

A physics-based particle filter guided by gamma-ray (GR) correlation against a type-well log, whose output is aggregated not particle-by-particle but at the level of **72 groups** (validated out-of-fold as the only granularity that generalizes), weighted by a hybrid score combining likelihood, trajectory smoothness, and GR cross-correlation.

On top of that sit two independent, decorrelated correction levers: a geometric transfer from the nearest training-well neighbor and an amplitude-dilation correction for a systematic under-shoot.

OOF RMSE ≈ 7.39 ft, closely matching the final private score (7.338) — a sign of well-calibrated validation.

---

## 1. The problem

For each horizontal test well, the known trajectory (MD, X, Y, Z, GR, TVT) stops at a given point ("PS"), beyond which only the GR log continues to be observed.

The task is to reconstruct the hidden true vertical thickness (TVT) from:

* the well's own GR signal before PS,
* a reference "type well" GR log indexed by TVT,
* the XY geometry of the other wells.

---

## 2. Solution overview

| Component                               | Role                                                                          | Measured OOF gain           |
| --------------------------------------- | ----------------------------------------------------------------------------- | --------------------------- |
| Raw PF (softmax, T=0.007)               | Baseline                                                                      | RMSE ≈ 8.75 ft              |
| + hybrid scoring (LL + roughness + NCC) | Corrects trajectories that fit the GR noise but are geometrically implausible | → ≈ 8.16 ft                 |
| + neighbor-offset lever ("H3" config)   | Decorrelated, purely geometric ensemble member                                | → ≈ 7.46 ft                 |
| + gamma amplitude-dilation lever        | Corrects a systematic under-shoot in excursion amplitude                      | → ≈ 7.39 ft                 |
| **Final private score**                 |                                                                               | **7.338 ft (rank 64/6125)** |





---

## 3. The state-space model behind the particle filter

Along the VS coordinate (distance projected onto the well's azimuth — not MD, to correctly handle lateral curvature), the hidden state is a pair:

$$
x_k = \left(S_k, \delta_k\right)
$$

where

$$
S_k = TVT_k + Z_k
$$

is the structural surface elevation, and

$$
\delta_k = \frac{dS}{dVS}
$$

is the local dip.

### Transition equation

The transition equation is a discretized Ornstein–Uhlenbeck process, not a plain random walk:

$$
\delta_k
=
\delta_{\infty}
+
e^{-\kappa \Delta s_k}
\left(
\delta_{k-1} - \delta_{\infty}
\right)
+
\sigma_{\delta}
\sqrt{\Delta s_k}
\eta_k,
\qquad
\eta_k \sim \mathcal{N}(0,1)
$$

and

$$
S_k
=
S_{k-1}
+
\delta_k \Delta s_k
$$

Here, δ∞ is the mean-reversion attractor — is the per-well dip prior, itself the average of a local Theil–Sen slope estimate and an azimuth-to-dip regression calibrated on the training wells.

Setting

$$
\kappa \rightarrow 0
$$

collapses the model to a plain driftless random walk on dip — one of the six regimes tested, corresponding to the **"no structural attractor" null hypothesis**.

### Observation equation

$$
GR_k
=
f\left(S_k - Z_k\right)
+
\varepsilon_k,
\qquad
\varepsilon_k
\sim
\mathcal{N}\left(0,\sigma_{GR}^{2}\right)
$$

f is a nonparametric empirical GR(TVT) curve — piecewise-linear interpolation on a grid, built by splicing the well's own known-segment GR log with the type-well GR log.

**This is the crux of why a particle filter is the right tool and not a Kalman filter (or even an EKF):** a real GR curve is non-monotonic, with multiple local peaks from shale/sand interbedding, so f is nonlinear and the induced likelihood surface over S_k is genuinely **multimodal**.

A Kalman-family filter assumes — or linearizes into — a unimodal Gaussian belief, which is the wrong shape here.

This is not simply an engineering preference; it is dictated by the physics of the observation model.

---

## 4. The filter itself — a bootstrap particle filter (Gordon–Salmond–Smith, 1993)

### 1. Propagate

Every particle is propagated through the transition equation.

The proposal density is the transition prior itself — no look-ahead.

### 2. Reweight

Weights are updated in log-space for numerical stability.

The implementation uses `exp(ll - max_ll)` to avoid numerical underflow.

For particle j:

$$
w_j^{(k)}
\propto
w_j^{(k-1)}
\exp\left(\ell_j\right)
$$

where

$$
\ell_j
=
-\frac{1}{2}
\frac{
\left[
GR_k
-
f\left(S_k^{(j)} - Z_k\right)
\right]^2
}{
\sigma_{GR}^{2}
}
$$

For numerical stability, exponentiation is performed after subtracting the maximum log-likelihood:

$$
\exp\left(
\ell_j - \max_i \ell_i
\right)
$$

### 3. Resample

Systematic (Kitagawa) resampling is triggered when the Kong–Liu effective sample size collapses.

The effective sample size is:

$$
ESS
=
\frac{1}{
\sum_{j=1}^{N} w_j^2
}
$$

Resampling is triggered when:

$$
ESS < \frac{N}{2}
$$

A single uniform draw

$$
u_0
\sim
\mathcal{U}
\left(
0,\frac{1}{N}
\right)
$$

plus deterministic offsets

$$
\frac{m}{N}
$$

gives lower resampling variance than naive multinomial resampling.

### 4. Preserve the entire path history

The entire stored path history is re-indexed by the same ancestry at every resampling step, not just the terminal state.

Because the quantity of interest is the whole hidden path, this effectively approximates the *smoothing* distribution through particle genealogy, with the classic path-degeneracy failure mode: ancestral lineages collapse near the start of the window after repeated resampling.

That trade-off was accepted explicitly rather than adding a backward smoothing pass, such as FFBS, because of computational cost.

**Diagram — how one hypothesis explores the hidden path (schematic):**

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F34067179%2Fde7c7b7f4afa5e956febd94228d70713%2Frogii_diagram_pf_mechanism_en.png?generation=1787746828160446&alt=media)

---

## 5. Why 72 separate filters instead of one with inferred parameters

Treating

$$
\left(
\sigma_{\delta},
\sigma_{GR},
\kappa,
\delta_{\infty}
\right)
$$

as latent parameters to infer *online* inside a particle filter runs into the classical **static-parameter problem** in Sequential Monte Carlo.

Because these parameters never move, repeated resampling collapses particle diversity along those dimensions, producing sample impoverishment.

Properly handling this would require a Liu–West filter, particle MCMC, or another dedicated parameter-learning mechanism.

The pipeline sidesteps this entirely by running **72 independent bootstrap filters** over a discrete hypothesis grid:

$$
3\ \text{noise configurations}
\times
6\ \text{dip-regime hypotheses}
\times
4\ \text{seeds}
=
72\ \text{groups}
$$

Their predictions are then combined post hoc.

This is a pragmatic simplification, less statistically pure than a joint approach, but empirically validated by the OOF audit.

---

## 6. The core insight: score at the group level, never the particle level

Within one hypothesis — one of the 72 filters — a single particle's terminal score is one Monte Carlo draw from a high-variance estimator.

Because the GR curve is locally oscillatory, the particle that happens to land on a local peak match is not necessarily the one closest to the truth on average.

Taking the arg-max over particles is an extreme-value statistic, **biased upward**: it rewards particles that fit noise in a handful of GR points rather than those that are actually correct on average.

**Averaging the particles first** — both the trajectories and, separately, their log-likelihoods — integrates out that within-hypothesis Monte Carlo noise through the law of large numbers.

The Monte Carlo error decreases approximately as:

$$
\text{MC error}
\propto
N^{-1/2}
$$

This leaves a much lower-variance summary of what each hypothesis actually predicts.

This is exactly why increasing the number of particles from

$$
N_{\text{PARTICLES}} = 150
$$

to

$$
N_{\text{PARTICLES}} = 800
$$

while keeping group-level scoring unchanged produced a further **13% reduction in pooled RMSE** on the 773-well OOF audit.

More particles make the **group mean** a better estimate of the hypothesis's implied path — a gain that particle-level arg-max scoring would not capture, since it does not benefit from averaging by construction.

---

## 7. The hybrid score: why likelihood alone isn't enough

The observation likelihood is a strictly **local, pointwise** criterion.

Nothing in the state equation prevents a sequence of individually plausible local innovations from accumulating into a geologically implausible trajectory shape at the macro scale.

Two additional terms each correct a specific weakness.

### Roughness

Roughness is defined as:

$$
\mathrm{roughness}
=
-\operatorname{mean}
\left(
\left|\Delta^2 S\right|
\right)
$$

It acts as an explicit smoothness prior, standing in for the curvature prior that is absent from the base state equation.

### Windowed NCC

Windowed NCC is computed over non-overlapping 30-point windows.

Unlike the pointwise likelihood — a sum of squared residuals that can be dominated by a single badly fitted point — windowed correlation is more robust to an isolated GR outlier and rewards overall shape agreement rather than strict point-by-point proximity.

### Hybrid score

The three components are z-scored before being combined:

$$
\mathrm{score}
=
z\left(\log \mathcal{L}\right)
+
1.0\,z\left(\mathrm{roughness}\right)
+
0.5\,z\left(\mathrm{windowed\ NCC}\right)
$$

The pure-likelihood prediction is:

$$
\mathrm{raw\_pred}
=
\operatorname{softmax}
\left(
LL,\ T=0.007
\right)
$$

The hybrid prediction is:

$$
\mathrm{hybrid\_pred}
=
\operatorname{softmax}
\left(
\mathrm{score},\ T=0.5
\right)
$$

The final particle-filter prediction is:

$$
\mathrm{pred}
=
\mathrm{raw\_pred}
+
0.75
\left(
\mathrm{hybrid\_pred}
-
\mathrm{raw\_pred}
\right)
$$

Equivalently:

$$
\mathrm{pred}
=
0.25\,\mathrm{raw\_pred}
+
0.75\,\mathrm{hybrid\_pred}
$$

The three terms are z-scored before summing because their raw units are incommensurable: log-likelihood values, curvature-like roughness values, and correlation values in approximately $[-1,1]$.

The weights — 1.0 for roughness and 0.5 for NCC — as well as both softmax temperatures were tuned against held-out folds rather than derived analytically.

The final shrinkage coefficient is:

$$
\alpha = 0.75
$$

This interpolation between the pure-LL ranking and the hybrid ranking is a bias–variance trade-off.

Pure likelihood is, asymptotically, the statistically correct posterior weighting under the stated model.

However, the model itself is a simplification and contains no explicit curvature or trajectory-shape prior.

Shrinking part-way toward the hybrid ranking therefore measurably reduces OOF error compared with using either ranking alone.

---

## 8. The "offset neighbor" lever — a purely geometric ensemble member

The idea is simple: the nearest training well knows its full TVT.

Its structural surface can therefore be recalibrated using an offset computed at the known anchor point and transferred to the test well.

Individually, this predictor is weak:

$$
RMSE \approx 22\ \text{ft}
$$

However, it is strongly decorrelated from the particle-filter model, with an error correlation of approximately:

$$
\rho \approx 0.10
$$

This makes it useful as an ensemble component even though it performs poorly on its own.

**Diagram — the offset-neighbor lever geometry (schematic):**

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F34067179%2Fecc78f92622787e3507a2f799641ad3b%2Frogii_diagram_offset_neighbor_en.png?generation=1787746870727892&alt=media)

Notable engineering points:

* **Anti-leak guard:** some test wells are *physically the same well* as a training well, with TVT simply masked on the test side.

  A double filter is therefore applied: identifier match + centroid distance below 50 ft, **plus** point-by-point trajectory distance below 100 ft.

  The centroid-only filter let through 13/773 near-duplicates whose centroid distance exceeded 1500 ft.

* **Adaptive weight:** exponential decay on neighbor distance × sigmoid on PF uncertainty (intra-group dispersion) × sigmoid on disagreement among the three nearest neighbors, with a hard cutoff at 2500 ft.

  Beyond that distance, the measured gain remained negative even after applying distance decay.

* **Coverage-gated selection:** the nearest neighbor by centroid is used only if its trajectory sufficiently covers the target interval.

  Otherwise, cKDTree matching can "flatten" onto the neighbor's final known point, so candidate neighbors are re-selected using a coverage penalty.

* **Blending in increments:** cumulative differences from the anchor are blended instead of absolute structural levels.

  This avoids injecting an artificial dip when the neighbor weight varies over the segment.

The "H3" configuration was selected after a robustness audit across **40 independent splits**, spatial-block splits, and per-well worst-case analysis.

The average gain was approximately:

$$
+0.71\ \text{ft}
$$

with no negative split.

---

## 9. Amplitude-dilation lever (gamma)

A systematic pattern remained after the PF + neighbor ensemble: predictions tended to under-estimate the real excursion relative to the known anchor.

The predicted-to-actual RMS excursion ratio was approximately:

$$
0.69 \text{ to } 0.86
$$

A simple final correction was therefore applied:

$$
\mathrm{pred}_{\mathrm{final}}
=
\mathrm{anchor}
+
1.05
\left(
\mathrm{pred}
-
\mathrm{anchor}
\right)
$$

The correction was positive on **6/6 validation seeds**.

---

## 10. Validation methodology

* An "honest" OOF evaluation was reconstructed over the 773 training wells by simulating the same known/hidden split used at test time.

* Each lever was validated independently across **40 splits**, **spatial-block robustness tests**, **hyperparameter sensitivity tests**, and **per-well worst-case analysis** — not just on the average score.

* The gap between OOF and the final private score was very small:

$$
RMSE_{\mathrm{OOF}}
\approx
7.39
$$

versus

$$
RMSE_{\mathrm{Private}}
=
7.338
$$

This is a sign of well-calibrated validation, with no apparent overfitting to the public leaderboard.

### Why trusting OOF mattered

Our best public-score submission achieved:

$$
RMSE_{\mathrm{Public}}
=
6.310
$$

but it was **not** our best submission privately.

Its private score was:

$$
RMSE_{\mathrm{Private}}
=
8.396
$$

The submission we actually relied on — selected through the honest OOF protocol above — achieved:

$$
RMSE_{\mathrm{Public}}
=
6.315
$$

which was only:

$$
0.005\ \text{ft}
$$

worse publicly.

However, its private score was:

$$
RMSE_{\mathrm{Private}}
=
7.338
$$

approximately one full foot better.

Selecting it as one of our two final submissions moved us from:

$$
\text{Public rank} = 240/6125
$$

to:

$$
\text{Final private rank} = 64/6125
$$

That is a **176-place improvement obtained purely by trusting cross-validation over the public leaderboard**.

---

## 11. What was tried and dropped

| Approach                             | Private score | Verdict                         |
| ------------------------------------ | ------------: | ------------------------------- |
| TCN (temporal convolutional network) |         8.564 | Worse than the physics-based PF |
| PF + LightGBM meta-blend             |         9.693 | Worse                           |
| CatBoost on $\Delta TVT$             |     12.0–14.5 | Far worse                       |

---

## 12. Engineering discipline

* **Safety net:** `submission.csv` is written and saved **before** each correction lever. If a later lever raises an exception, the last valid version is preserved instead of losing the result of a multi-hour PF run.

* Systematic NaN and length guards are applied before the final write.

* An explicit assertion guarantees that the selected neighbor is never the test well itself:

`self_hit == 0`

---

## 13. Result

OOF performance:

$$
RMSE_{\mathrm{OOF}}
\approx
7.39\ \text{ft}
$$

Public leaderboard:

$$
RMSE_{\mathrm{Public}}
=
6.315\ \text{ft}
$$

Private leaderboard:

$$
RMSE_{\mathrm{Private}}
=
7.338\ \text{ft}
$$

Final leaderboard position:

$$
64/6125
$$

or approximately:

$$
\text{Top } 1\%
$$

**OOF ≈ 7.39 ft · Public LB 6.315 · Private LB 7.338 · Rank 64/6125 (top ~1%)**

---



