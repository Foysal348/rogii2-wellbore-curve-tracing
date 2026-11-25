# 19th Place Solution

Authors: ln, Nikita Churkin, kss, shuba, Jacoby Jaeger | votes 6 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733969

Hello everyone!

I’d like to thank my teammates @churkinnikita, @l0glikelihood, and @nazarov for taking part in this competition. Each of them made a significant contribution to our final solution, and it was a unique opportunity to work with such a team.

I was especially impressed by @churkinnikita. His intuition and sense of responsibility for the team’s overall result are truly inspiring.

I'll be honest-this competition was one of the most challenging I've participated in. The level of competition was extremely high, compute resources provided almost no real advantage, and building a reliable validation setup required a great deal of careful tuning. The public leaderboard score constantly made us question whether we were moving in the right direction.

I’d also like to thank Kaggle and the competition organizers. Despite the dataset appearing relatively simple at first glance, the problem turned out to be remarkably broad, with many different viable solution approaches.

Below, I’ll describe the main ideas behind our team’s solution.

Written by @evgenshuben

# Intro

Our final solution is 5 independent models. Their outputs are combined with convex weights into an anchor trajectory \\(b\\). On top of it, the OT (optimal transport) stack treats the predictions as path hypotheses, checks them against the horizontal and typewell GR, and builds a local consensus \\(s\\). The submission is the anchor plus a smoothed correction to it:

$$\hat y_t = b_t + \left[G_{\sigma=500} \ast (s - b)\right]_t$$

| model | OOF CV |
|---|---|
| KNN-guided pf | 6.7 |
| d2m | 6.7 |
| CNN + dp | 6.9 |
| pure nn | 8.3 |
| unet + pf | 7.4 |

Final ensemble CV — 5.6.

# KNN-guided pf

The geometry of neighbouring wells gives an anchor trajectory, and a particle
filter works around it.

**Anchor.** Point clouds from all wells are collected for six formations. At each point a local surface is fitted over the nearest neighbours, with an anisotropic metric — different along dip and along strike. The result decays towards the heel extrapolation the further away the nearest cloud point is.

**Confidence estimate.** The last N known points of a well are hidden, the same anchor is run over them, and the error is measured against ground truth we actually know. This gives an honest per-well quality estimate without a validation split, and it is computed the same way on test.

**Filters.** A zoo of particle filters runs around the anchor: with attraction to the anchor, with a prior around it, with look-ahead, with switching behaviour regimes. Plus decoders — Viterbi, semi-Markov DP, K-best.

**Assembly.** Everything is combined by a cascade of gates, and each gate picks its weights from the retro-truncation confidence estimate.

# d2m

Two stages: the same network as in pure nn gives a coarse trajectory, and a CNN matcher refines it locally.

**Base.** The same gated-conv encoder with cross-attention to the typewell, but with a bidirectional head.

**Matcher.** For every window of the lateral an image is built — "GR window × candidate shifts", with shifts from -40 to +40 ft in steps of 1, each of them matching the horizontal GR against the typewell. A CNN predicts which shift is the right one from that image. The loss is cross-entropy over shifts plus huber and a penalty on non-smoothness between neighbouring windows.

# CNN + dp

The network predicts formation slope, and DP assembles a trajectory from it.

**CNN.** Dilated Conv1D with residual BiLSTM on top of GR. The output is not a number but a Gaussian — the mean slope and its spread.

**DP.** A grid over TVT, transitions penalized for deviating from the predicted slope, emission is the match between GR and the typewell. The spread from the network sets how strictly the slope is enforced: where the network is confident the trajectory follows it, where it is not — it follows GR.

| | CV |
|---|---|
| cnn | 10.4441 |
| dp0 | 8.0807 |
| dp | 7.1965 |
| blend | 6.9049 |

# pure nn

The network predicts not TVT itself but its increment per step, and integrates
it from an anchor.

**Architecture.** A 1D gated-conv encoder along the lateral, cross-attention to the typewell — that is, the emission is not given by a formula but learned — and a causal GRU head. The head outputs dTVT per step, and the trajectory is the cumulative sum from the last known TVT.

**Training.** On train wells the ground truth is known along the whole length, so the Prediction Start is placed at a random position, roughly 40 cuts per well per epoch. The loss is MSE over the TVT of the tail, i.e. directly the metric, plus attention supervision by the known prefix.

# unet + pf

## Particle filter

To get a filter scoring 8.15 on CV we used the following enablers:

1. physical model
2. the future part of the signal (practical smoother)
3. pseudo-typewell
4. scaling

**1. Physical model.**

Two equations per step:
$$
\begin{cases}
TVT_k = TVT_{k-1} - \Delta Z_k + v_k\,\Delta MD \cr
v_k = \mu + \varphi\,(v_{k-1} - \mu) + \sigma_v\,\eta
\end{cases}
$$

A particle compares the horizontal GR against the pseudo-typewell \\(\gamma\\) at its current \\(\mathrm{TVT}\\) — this is the likelihood of a single measurement:

$$
L_k = \exp\left(-\frac{\bigl(g_k - \gamma(TVT_k)\bigr)^2}{2\sigma_{\mathrm{obs}}^2}\right)
$$

The particle weight is the likelihood of all of its measurements together:

$$\log w_k = \alpha \sum_{j \le k} \log \mathcal{L}_j$$

The factor \\(\alpha\\) is needed because neighbouring GR measurements are not
independent of each other.

**2. The future part of the signal.**

On test only the TVT after the Prediction Start is hidden.

The answer for a point is taken with a lag of 2000 ft — with weights that have already seen the future. There is a single pass along the well, and the filter itself does not change.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1753349%2F3752c086d11388ee1aad00ded3a5d181%2Fpf_smoother.png?generation=1786822616983736&alt=media)

**3. Pseudo-typewell.**

We mix the known part of the horizontal into the typewell with a coefficient \\(w\\):

$$
\gamma = w\,\overline{GR}\_{hor} + (1-w)\,GR\_{tw}, \qquad w = 0.5
$$

On the known part TVT is given to us, so every GR measurement from there falls into its own typewell node by TVT. In each node we average everything that fell into it. Where nothing fell, the pure typewell remains.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1753349%2F15ca9f4b6aa84909b37175c88a54b19f%2Fpf_pseudo_typewell.png?generation=1786822706635488&alt=media)


**4. Scaling.**

Many cheap runs beat one expensive run. Moving from 10 seeds with a large
particle cloud to 128 seeds with 250 particles each gave about -0.5 on CV.

Seeds are aggregated by the log-likelihood \\(LL\_s\\) accumulated over the run:

$$p_s = \mathrm{softmax}\bigl(LL_s / 6\bigr)$$

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1753349%2F960181810660624edcb05e0b0a55992f%2Fpf_particle_filter.png?generation=1786822813008930&alt=media)

## UNet on top of the filter

The filter trajectory is the base, and a 2D UNet predicts a correction to it.

**Features.** A cost volume: stations along the well against a grid of residuals. Some channels are built from the bank of filter trajectories — density weighted by likelihood, best seeds, a corridor of quantiles. Some are the match between GR and the typewell over different windows. The rest: particle spread, entropy of the seed weights, base slope, dZ, typewell and horizontal GR. Plus the known window before the Prediction Start, where the PF channels are zeroed and the known residual is fed instead.

**Loss.** Soft cross-entropy over the residual grid, with the target being a normalized Gaussian \\(\sigma = 3\\) around the truth. Plus huber on the expectation with weight 0.05:

$$\mathcal{L} = \mathrm{CE} + 0.05\,\mathrm{huber}$$


![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1753349%2F6e0f13ba78385a6d31004d68700b4cfd%2Funet_cost_volume.png?generation=1786822966585326&alt=media)

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1753349%2Feb863d06e6eb2148bbf55dae772209f7%2Funet_unet.png?generation=1786822976377239&alt=media)

# OT Regularized Stacker: geology-aware trajectory ensembling

## 1. Motivation

We had five independent TVT trajectories for the hidden part of each horizontal well. A convex blend was strong, but its weights are global: it cannot use different models in different MD intervals. OT Regularized treats the predictions as path hypotheses, evaluates them against horizontal and typewell GR, and builds a local consensus.

## 2. Convex anchor and trajectory states

For model prediction \\(p\_{m,t}\\), the safe starting point is a non-negative convex anchor:

$$b_t=\sum_{m=1}^{M}w_m p_{m,t}, \qquad w_m\geq0,\qquad\sum_m w_m=1.$$

The state bank contains original paths, small vertical offsets, and pairwise averages. OT learns only a structured correction to this anchor.

## 3. GR-aware dynamic transport

For candidate path \\(s\_k(t)\\), horizontal GR \\(g\_h(t)\\) is compared with typewell GR at the proposed TVT, \\(g\_v(s\_k(t))\\). The emission combines a robust Cauchy mismatch with multi-scale normalized cross-correlation:

$$
e\_{k,t}=\log\\left(1+\left[\frac{g\_h(t)-g\_v(s\_k(t))}{\sigma\_g}\right]^2\right)
+\sum\_{\ell}\eta\_\ell\left(1-\mathrm{NCC}\_{W\_\ell}\right)
$$

MD is processed in blocks. Transition cost \\(q\_{ij,r}\\) penalizes model switches, implausible TVT jumps, and slope discontinuities. Together with GR cost it defines a soft distribution over complete paths:

$$P(k_{1:R})\propto \exp\\left[-\frac{1}{\varepsilon} \left(\sum_r E_{k_r,r}+\sum_{r=2}^{R}q_{k_{r-1},k_r,r}\right)\right].$$

Forward-backward inference gives state posteriors, whose weighted trajectory average is the local OT prediction. Several resolutions and decoders become correction features; a small ridge head combines them with confidence, model disagreement, and channel reliability.

## 4. Safe consensus and regularization

Viterbi, minimum-dwell, and soft unbalanced decoders provide complementary paths. Viterbi selects the single lowest-cost state sequence. Minimum-dwell adds a constraint that a selected state must remain active for several blocks, preventing rapid switching. Soft unbalanced decoding keeps a posterior mixture and uses capped transition penalties, allowing probability to move more freely when the available hypotheses are imperfect. Their mean gives the correction direction and their spread measures uncertainty. A \\(\tanh\\) cap prevents large updates; decoder disagreement and inconsistency with the last known open-zone TVT reduce the correction.

The final step smooths only the correction relative to the convex anchor:

$$\boxed{\widehat y_t=b_t+ \left[G_{\sigma=500} \ast (s-b)\right]_t}.$$

Here \\(s\_t\\) is the bounded OT consensus. The Gaussian kernel is applied separately per well, preserving long coherent corrections while pulling short unstable deviations toward the convex anchor.

The image below illustrates a situation where OT-stacking is significantly better than (convex) blending.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F578229%2F941aa0653edd79e5ffffc2eaa0c2999e%2F2026-08-21%20%2010.13.13.png?generation=1787300140208877&alt=media)

## 5. OOF result

OT Regularized consistently improved on convex blending in well-level OOF validation. The gain persisted across held-out folds and well-level bootstrap samples rather than coming from only a few favorable wells.
