# 207th Place Solution

Authors: dragoshh1984 | votes 1 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733420

# 207th Place Solution

Thanks to ROGII and Kaggle for hosting, and to everyone who shared what they were working on in the
discussions and in code. Special thanks to @tuckerarrants , @hengck23 and @tom99763. It was thanks to their interesting discussions and comments that I kept on trying this hard and as such was able to get my first silver medal!

I competed solo and finished at 8.189 private (207th) / 7.177 public, CV 7.7647.

The name of the team is a pun: in Pokemon when trying to catch the pokemon Abra he would most of the cases Teleport away. That's exactly how I felt in this competition: whenever I thought I had an Eureka moment - it got away and all I got was another ~9 RMSE OOF solution!

This was for me an opportunity to play around with different topics that I wanted to learn more about. I spent the three months experimenting with Claude on a lot of concepts I had not used before: flow matching, MMDiT, hidden Markov models, simulation-based inference, particle filters to name a few. The main goal was understanding those topics while trying my best to climb the board, and most of what I tried did not work.

The write-up below is the part that did, plus a list of (a portion of)what I played around with along the way.

---

## Overview

```
 data ─► features ─► 18 members ─► GATE ─► CORRECTOR 1 ─► CORRECTOR 2 ─► submission
                         │           │   (patch transf.)  (drift HMM)
                     8.94-9.86     7.965      7.944          7.765         8.189 private
```

- Formation columns treated as spatial surfaces, imputed from neighbouring wells. `TVT = −Z + S(X,Y) + b_well`.
- 18 members of deliberately different kinds(for decorrelation): GBDTs, tabular NNs, whole-well sequence nets, particle filters, plain kriging.
- A per-well gate that predicts each member's error and reweights, but only a quarter of the way.
- Two correctors stacked on top, each taking the previous stage's out-of-fold output as its base.

Everything is 5-fold GroupKFold by well, seed 42, pooled OOF RMSE.

---

## The members

| member | what it is | CV | what it added |
|---|---|---:|---|
| GBDT stack | lgb + xgb + 2×MLP, ridge-blended, 195 features | ~9.09 | the base everything else corrects |
| TabM | 16 shared-weight MLP heads, periodic numeric embeddings | 9.387 | 4-way blend 9.1980 → 9.1175 |
| widePF | likelihood-weighted particle filter, init spread widened ×6.7 | 12.559 | hp3 blend 9.4269 → 9.3495 |
| physics inverse | transformer with GR↔typewell cross-attention, trained on simulated wells then finetuned | 9.376 | 3-way 9.2897 → 9.2435 |
| recon selector | 18 kriging reconstructions per well (neighbour count × anisotropy × shrinkage); a LightGBM predicts each one's error from neighbourhood geometry and disagreement, then picks. Choosing by fit to the well's own heel *anti-correlates* | 13.136 | 4-way nest 9.016 → 8.776, hard wells 20.98 → 19.73 |
| tube - plain | dilated TCN + biGRU over the whole well, one value per grid point | 9.32 | router 8.4214 → 8.3560 |
| tube - tv02 | same, with an L1 penalty on slope *change* | 9.0436 | → 8.2794 |
| tube - jump | same, with explicit fault steps | 8.9444 | → 8.2159 |
| tube - spline | same, 32 learned breakpoints | 9.858 | → 8.0612, best hard-well score of any member |
| donor tubes ×3 | the same nets reading a **neighbouring** well's logs instead of the well's own | **8.742 / 8.757 / 8.766** | → 8.0047; the best single members in the pool |
| spatial recons ×6 | anisotropic kriging at 6 anisotropy ratios, no learning at all | 13.4–14.3 | → 7.9649 |

**Why "tube".** These read a whole well at once: input is the well resampled onto a uniform 512-point
measured-depth grid with 139 features per point, output is 512 TVT values mapped back onto the well's
real rows. The name comes from two structural priors, not the architecture - the trajectory should be
piecewise straight (constant-dip runs), and the dip should revert toward the well's own mean dip. In
other words the well is expected to stay inside a narrow tube rather than wander freely.

They all share one trunk and differ only in what curve shape the head can express, and that mattered
more than width or depth, which I also tried when grid searching. The jump head builds the curve as
`smooth + Σ σ(gate)·size` - three outputs per position instead of one: a smooth value, a 0-to-1 gate for
"is there a fault here", and a step size in feet. Because the gated steps are accumulated, a fault shifts
everything downstream of it permanently, which is what a fault does; a smoothness penalty can only
approximate that with a steep ramp. I first tried applying the same step correction *after* a model, four
different ways, and every one failed.

The donor tubes are the same nets fed a *neighbouring* well's logs rather than the target's own, and they
turned out to be the strongest single members I had - 8.742 against 8.944 for the best own-log tube.

---

## The gate

This was my try at facilitating the fact that some solutions could predict better some type of wells, while
worse some other types of wells.

18 models, and which one is best changes from well to well. A single global blend leaves value behind.
Picking the best model per well overfits immediately at 773 wells.

So: predict how badly each model will do on a well, using only things visible at test time, then mostly
ignore that prediction.

```
  w*   = NNLS over all training rows, weights ≥ 0        ← one global recipe
  Ê    = 18 small LightGBMs, one per member,             ← predicted error of each
         318 label-free descriptors → log-error            member on this well
  G_w  = softmax(−β · Ê),   β = 2.0                      ← per-well recipe

  W_w  = 0.75 · w*   +   0.25 · G_w                      ← λ = 0.25
```

At λ=0 this is ordinary stacking; at λ=1 it fully trusts its own
error predictions and overfits badly. A quarter of the way across was the way to go.

The descriptor carrying most of the signal is simply **how much the 18 models disagree on this well** -
the spread across members at each row, averaged and maxed down the well - plus, per member, whether it
sits above or below the consensus and how steadily. Disagreement turned out to be the best label-free
proxy for error I found.

One thing I got wrong first time: fit those error regressors on **log** error. Per-well errors run from
5 ft to 42 ft, and on the raw scale the worst 10% of wells own the regressor completely.

7 members 8.4465 → 12 members 8.4214 → 18 members **7.9649**.

---

## Corrector 1 — a patch transformer on raw rows

This should've been a single model to add to the stack but found its purpose in another other way.

Every sequence model up to here resamples a well onto a fixed 384-point grid. That is convenient and it
quietly costs you: wells vary enough in length that one grid point covers anywhere from 5 to 32 raw feet,
a 6× resolution spread, and the prediction has to be interpolated back onto real rows afterwards.

This one doesn't resample. It takes the raw 1-ft rows, groups them into non-overlapping patches of 16,
and linearly projects each patch to one token. Wells keep their native length — 129 to 759 tokens — with
padding-masked attention. The head emits 16 deltas per token, so the output is already at 1-ft resolution
and nothing is interpolated on the way out.

Inputs per row: the raw well (GR, missing-flag, geometry, local dip, the known heel), channels from a
donor well, a kriged-surface column, and **the gate's prediction as two channels — its level and its
per-step change**. The net's output is a residual added straight back onto that gate prediction, which is
what makes this a corrector rather than another member: it starts from what the gate said and only has to
decide where to disagree.

Direct regression head, 6 blocks, width 192, 6 heads, rotary positions. Three seeds × five folds,
averaged.

7.9649 → **7.9435**.

---

## Corrector 2 - the drift corrector

In here I tried to facilitate the fact that most of my wells predictions were actually good if given
some extra drift +-. And this is how I tried to handle that.

This was also the biggest single gain of the three correction stages, and the simplest thing in the pipeline. 
It came after a lot of *learned* attempts at the same signal, all of which failed.

By this point the prediction is off by a slowly-varying amount along each well and nothing in the feature
set sees it - this has been a recurring issue I've encountered and I concluded that I simply could not 
get a good enough signal for this. But every well ships a **typewell** - a vertical reference log 
saying what GR you should see at each TVT. If the predicted TVT were right, reading the typewell at
those depths would reproduce the measured GR. It doesn't. So slide the lookup up and down and find
the shift that makes the two GR patterns agree.

The unknown is one number: δ, the shift in feet, over 49 candidates from −12 to +12 in half-foot steps - 
this is how I tried to tackle that - at 64 positions along the well. Score each candidate by windowed 
correlation between the measured GR and the typewell read along the prediction displaced by δ. Two priors
- the shift drifts slowly, and stays small - then resolve along the well with forward–backward.

```
  shift δ (ft)
   +12 │ ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·
    +8 │ ·  ·  ░  ░  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·
    +4 │ ·  ░  ▓  ▓  ░  ·  ·  ░  ░  ·  ·  ·  ·  ·  ·  ·
     0 │ ▓  ▓  ▒  ·  ·  ░  ▓  ▓  ▓  ▓  ░  ·  ·  ·  ·  ·
    −4 │ ░  ·  ·  ·  ·  ·  ·  ·  ·  ░  ▓  ▓  ▓  ░  ·  ·
    −8 │ ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ░  ▓  ▓  ░
   −12 │ ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·
       └────────────────────────────────────────────────►
        heel                                          toe

   ░▒▓  how well that shift explains the measured GR there
```

What worked here:

Averaging the 49 candidates by plausibility instead of
decoding the single most likely path is worth 0.28 ft on its own. If two shifts are equally plausible the best guess is between them.

Run the chain in one direction only, twice - heel→toe and
toe→heel - and compare. If both sweeps agree, the shift is well determined; if they disagree, the GR is
ambiguous and the estimate is noise. With `d` the mean gap, apply `ω · c` where `ω = 1/(1 + d/2)`. Clear
wells get the full correction, ambiguous ones get almost none.

Four fitted constants in total, chosen on training folds.

7.9435 → **7.7647**, hard wells 17.68 → 17.51. Isolated on an otherwise identical kernel, the leaderboard
agreed: 7.944 → 7.890. One example - well `3417285d`, 45.7 ft of drift across its lateral: base 6.042,
corrected 3.700.

Why this worked when the learned versions didn't, as best I understand it: it doesn't try to *learn* the
offset from features. It measures it against a physical reference that exists for every test well, and
declines to act when the measurement is ambiguous - that or skill issue from my side.

---

## CV and LB

| stage | CV | private |
|---|---:|---:|
| predict the last known TVT | 15.910 | - |
| formation columns as spatial surfaces | 10.53 | - |
| + particle filter, tuning, projection | 9.885 | 9.454 |
| member blends | 9.118 | - |
| convex stack, 7 members | 8.634 | - |
| shrinkage gate, 18 members | 7.965 | 8.328 |
| + patch transformer | 7.944 | 8.329 |
| + drift corrector (final) | **7.765** | **8.189** |


---

## What else I played around with

Nearly all of this went nowhere, but it is most of what I actually spent the three months on.
CV is pooled OOF RMSE; **hard-78** is a frozen cohort of the 78 most difficult to predict wells,
which carry a lot of the total squared error.

| input representation | model | task formulation | prediction formulation | CV | hard-78 |
|---|---|---|---|---:|---:|
| - | predict last known TVT | - | constant per well | 15.910 | 30.18 |
| raw 12 columns, no FE | LightGBM / CatBoost / XGBoost | single-task | per-row residual | 15.49 | 29.05 |
| typewell type-log + AR(1) dip | particle filter, paper-faithful | Bayesian filtering | per-well track | 17.853 | |
| GR↔typewell DTW alignment | XGBoost | single-task | per-row residual | 14.447 | |
| GR↔typewell DTW | AR-X MLP ensemble | single-task | per-row residual | 14.264 | |
| GR cost surface | 1D U-Net inversion, 4 seeds | dense inversion | per-row residual | 14.50 | |
| DTW era, 8 members | ridge blend | - | per-row residual | 13.579 | |
| **formation columns as spatial surfaces** | LightGBM | single-task | per-row residual | **10.53** | |
| + robust IRLS trajectory projection | LightGBM, Optuna-tuned | single-task | per-row residual | 10.236 | |
| + likelihood-weighted seeded PF | LightGBM | single-task | per-row residual | **9.885** | |
| same | + 36 dense formation features | single-task | per-row residual | 10.55 | |
| same | GBDT prediction reuse, 2-pass | recursive | per-row residual | 10.95 | |
| same | AR-GRU | autoregressive | sequential per-row | 11.0 | |
| pf8 + neighbour-TVT surface | 5-member blend | - | per-row residual | 9.628 | |
| + spatial-neighbour & interaction FE | 6-member blend | - | per-row residual | 9.5615 | |
| + GR-noise jitter augmentation | 3-member blend | single-task + aug | per-row residual | 9.4976 | |
| **handpicked_v3 + dip lattice** | 3-member blend | single-task + aug | per-row residual | 9.4269 | |
| + conditional VAE latent member | 6-member blend | generative latent | per-well track on md-grid | 9.3821 | |
| + seq2seq member, MtFCNN L=512 | 7-member blend | multi-task, 6 aux surfaces | masked sequence | 9.3763 | |
| + wide-spread PF | blend + PF track | Bayesian filtering | per-well track, blended in | **9.2897** | |
| + amortised physics inverse | transformer, GR↔typewell cross-attention | simulation-based inference | per-well dip field | 9.2435 | |
| + enhanced-PF posteriors | 3-way blend | - | per-row residual | 9.2376 | |
| + dip-PF & jump-PF posteriors | 3-way blend | switching-state filtering | per-row residual | **9.1980** | |
| hp3epfdj | TabM, 16 heads | single-task | per-row residual | 9.387 | 20.35 |
| hp3epfdj | 4-way blend + TabM | - | per-row residual | **9.1175** | |
| plain pf8 | GrowNet, boosted MLPs | single-task | per-row residual | 11.413 | |
| plain pf8 | DeepInsight, PCA layout → 2D CNN | single-task | per-row residual | 10.391 | |
| 138 FE, whole well | SCINet, 3 seeds | single-task | delta sequence | 10.084 | 21.36 |
| raw GR + trajectory only | the corrector net alone, no FE, no members, no gate | single-task | whole-well trajectory | 10.672 | |
| 47-arm NN formulation sweep | various | donor prior + spectral loss | whole-well | 9.4963 | 19.70 |
| 139 FE, whole well | dilated TCN | single-task | whole-well trajectory | 10.02 | 20.64 |
| whole well | gru tube, TV-of-slope L1 | single-task | piecewise-linear trajectory | 9.0436 | 19.45 |
| whole well | gru tube + jump head | single-task | piecewise-linear + steps | **8.9444** | 19.25 |
| whole well | 32-knot learned spline tube | single-task | spline trajectory | 9.858 | 18.95 |
| 5 members | convex NNLS stack | - | per-row residual | 8.7244 | |
| 7 members | convex NNLS stack | - | per-row residual | 8.6342 | |
| GR-anchored decode + DDIM polish | product-of-experts, Student-t | decode + refine | per-well track | 8.6352 | 19.71 |
| + parameter-free affine channels | GR-shape / traj-shape kNN transfer | per-well affine correction | constant + slope | **8.5971** | 19.54 |
| 7 members + 139 metafeatures | shrinkage-gate router | per-well routing | convex weights per well | 8.4465 | |
| 12-member pool | shrinkage-gate router | per-well routing | convex weights per well | 8.4214 | |
| + GRU tube | shrinkage-gate router | per-well routing | convex weights per well | 8.3560 | 19.24 |
| + TV-of-slope tube | shrinkage-gate router | per-well routing | convex weights per well | 8.2794 | 18.86 |
| + jump-head tube | shrinkage-gate router | per-well routing | convex weights per well | 8.2159 | 18.78 |
| + 32-knot spline tube | shrinkage-gate router | per-well routing | convex weights per well | **8.0612** | 18.33 |
| 12 members, donor tubes | shrinkage-gate router, nested | per-well routing | convex weights per well | 8.0047 | 17.91 |
| + 6 anisotropy recons | shrinkage-gate router, 18 members | per-well routing | convex weights per well | **7.9649** | 17.88 |
| 18-member gate + raw rows | patch transformer, 3 seeds | residual on the gate | native-resolution deltas | **7.9435** | 17.68 |
| + GR-vs-typewell trellis | drift corrector | posterior mean + label-free shrinkage | per-well offset, additive | **7.7647** | **17.51** |

Other things that went nowhere and are not in the table: symbolic feature search over 800 generated
features · transductive and contrastive SSL pretraining, four variants · GR-changepoint and neighbour
channels · well-pad clustering, which separates the pads cleanly and lifts nothing · model trees and
fuzzy-TSK local experts · privileged distillation · synthetic-VAE augmentation and observable-conditioned
generators · a separate dip predictor · per-well test-time training, which I had to retract after finding
the prefix I was finetuning on was hidden-tail rows rather than the visible heel.

Thank you for reading my write-up!

---

A bit longer write-up with some diagrams: https://dragoshh1984.github.io/rogii-wellbore-geology-2026/
Code: https://github.com/dragoshh1984/rogii-wellbore-geology-2026