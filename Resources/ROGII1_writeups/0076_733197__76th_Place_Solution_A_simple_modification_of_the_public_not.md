# [76th Place Solution]  A simple modification of the public notebook

Authors: Coffeethefifth | votes 7 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733197

First of all, a big thank you to Rogii for sponsoring and to the Kaggle organizers for running the competition. 

# Overview
1.  My solution is a single public notebook with the particle filter rebuilt. Getting the PF dynamics right took a lot of experiments — that's how I ended up here.
2. The public kernel blends model + LIK-PF (LP) + SP45, so the PF actually shows up in three places: as a model feature, as the LIK-PF, and as the SP45 leg. 
3. The original PF was ~11 RMSE over the full 773 wells; my rebuilt PF reaches ~7. So the whole pipeline is: swap the improved PF into the LIK-PF slot and re-tune the blend weights. 

# What I actually did
**1. Fixed the noise scale** 

Replaced the per-well gs estimate with a constant gs = 21 for every well — removing a whole layer of estimation noise. Biggest single gain.

**2. Added progressive particle elimination** 

***Original***: resampling fires only when n_eff drops below a threshold, not every step. 

***Mine***: each step, kill the lowest-weight particles and regenerate from the highest-weight with jitter — the cloud never starves. This was my first real breakthrough.

**3. Ensembled multiple MD steps**  

***Original***: the PF updated at every MD point.

 ***Mine***: setting the step to 4 made it cheaper to run and knocked 1–2 ft off the RMSE at the same time. Going further, I ensembled several PFs at different step sizes — they observe the GR curve at different resolutions, so each contributes information the others don't have.


**4. GR-enrichment**

***Original***: built the likelihood reference directly from the TW GR on a 0.2 ft grid.

***Mine:*** first merge the horizontal well's known-segment GR into the type-well GR, then build the grid. Depending on how points are kept during the merge, I get either a TW-GR-dominant likelihood reference or an HZ-GR-dominant one — and those two are exactly what I use as the ensemble.


**5. Hardened the likelihood**: 

***Original:*** the likelihood was Gaussian (lk = exp(−½·dd), dd capped at 600).

***Mine:*** Student-t ν=4 likelihood with a dd cap (64 ≈ 4σ) — GR residuals are heavy-tailed, and the Gaussian got killed by outliers.

**6. Switched the estimator from weighted mean to weighted median.**

**7. Inverted the final blend:**  the public notebook used the LP as a 40%-weight feature; I raised it to 70% and turned the SP45 leg off.

# Tried, but they didn't work 

The final PF is deliberately minimal. I implemented ~30 extra mechanisms in my kernel — acceleration dynamics, bias augmentation, AR(1) whitening, spatial priors, gradient-guided proposals, adaptive gs, soft resampling, a dZ constraint, in-PF GR correlation, GR calibration, denoising/smoothing, TW errors-in-variables, and alternative particle-noise distributions — and tested each one. 

I tried them all, but they didn't work: none helped globally, and several actively hurt. That's why the final filter has so few moving parts — every feature had to beat the simple version and lose.

#Closing Thoughts 

I've learned so much from this. Thank you for the competition — it made me grow, even through the struggle.