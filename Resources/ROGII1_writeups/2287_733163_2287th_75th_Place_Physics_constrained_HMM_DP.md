# 2287th -> 75th Place: Physics-constrained HMM/DP

Authors: AyoGG | votes 11 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733163

# ROGII Wellbore Geology Prediction — Solution Writeup

**Private 7.444 · Public 7.188 · CV 5.976 (773 wells, pooled RMSE)**

Pure HMM/DP GR-matching plus a 5-member equal-weight ensemble. No neural network in the final model.

---

# English

## 1. Results

| Model                          | CV (773)  | Public (52) | Private (148) |
|--------------------------------|-----------|-------------|---------------|
| persistence baseline           | 15.910    | —           | —             |
| single model (`base`)          | 6.205     | 8.115       | 7.752         |
| best single (`mbt60`)          | 6.166     | 7.838       | 7.703         |
| **TEAM5 ensemble (submitted)** | **5.976** | **7.188**   | **7.444**     |

TEAM5 ranked 3rd out of my 24 scored submissions on private. The best I ever uploaded was 7.383.

## 2. Physical framing

Everything follows from one geometric identity:

```
TVT = FE − Z          (formation elevation minus borehole depth)
```

`Z` is surveyed and available in test. So the unknown is a single smooth curve
`FE(MD)`, not 5000 independent TVT values. The problem collapses from "predict a trajectory" to "estimate one
slowly-varying rate `a = dFE/dMD`; geometry supplies the shape."

Two consequences that shaped everything:

- The **shape** of the prediction is largely given by `Z` already. GR's only job is calibrating the rate.

## 3. Method

State `(delta, rate)` where `delta = TVT − ps_tvt`; one block per 15 ft MD; exact forward–backward over a discretised
441 × 33 grid.

**Emission has exactly two terms.**

1. **Level term** — `median_rows[(gr − mu)²] · n / (gs²·TAU)`
   A block spans only ~0.26 ft of TVT, so the typewell lookup is near-constant inside it. This asks "which delta
   explains this block's GR level".

2. **Difference term** — `((ḡ_b − μ̄_b) − ρ·(ḡ_{b−1} − μ̄_{b−1}))² · W_DIFF`
   Residual bias is correlated 0.50–0.85 between adjacent blocks; AR (1)
   whitening removes 29–61% of it while preserving the displacement signal. **Single biggest contributor: −0.43 ft.**

**Dynamics**: rate random walk, direct delta diffusion (applied in batches so the per-step sigma stays representable on
the grid), Gaussian rate prior.

**Multi-basin hedging (MB)**: run the DP K times with delta restricted to bands centred at `mean_delta + c`, then
average the solutions weighted by tempered marginal evidence. `MB_TEMP = 30` is required — blocks are correlated, so the
effective sample size is far below the block count and raw log-evidence is roughly 30× overconfident.

**Residual template**: `(GR − typewell)` binned by TVT from the known prefix. Only 3–6% of the 0.5 ft bins have
observations (~1.3 rows each) — the template is isolated spikes, not a curve. Applied with `shrink = 0.30`.

**Output shrinkage**: per-row blend toward persistence; distance ramp with a James–Stein floor.

## 4. Three first principles

Derived empirically; each killed a whole family of ideas.

**P1 — Equal SNR across frequency and space.** Any mechanism that *re-weights existing evidence* fails: filtering,
multi-scale, band selection, despiking, adaptive `gs`, heteroscedastic weighting. All tested, all worse.

**P2 — Over-constraint is regularisation (the "1/3 law").** Optimal hyperparameters are systematically ~1/3 of the
measured statistic: `shrink`
0.79 → 0.30, `SIG_RATE` 0.0078 → 0.002, `SIG_DELTA` 2.1 → 0.75 ft. **Eleven independent relaxation attempts all made
things worse.**

**P3 — Sparse blanks are a third layer of regularisation.** Densifying the template (interpolation, lower thresholds,
coarser grid, kernel smoothing) makes it *statistically* better (β 0.79 → 0.83) and the DP *worse* (6.21 → 6.53).
Lowering shrink does not compensate.

## 5. Ceiling measurements — how much is each piece worth?

Before building anything, I ran **cheat experiments**: hand the model the true answer for exactly one component, keep
everything else honest, and see how good the score gets. If handing over the truth for component X only improves the
score a little, then X is not where the remaining error lives — and no amount of clever engineering on X will help.

| Cheat given to the model                                          | Score | What it tells you                                   |
|-------------------------------------------------------------------|-------|-----------------------------------------------------|
| GR replaced by clean synthetic signal                             | 3.188 | The noise floor. Nobody can beat this.              |
| Perfect typewell correction, everywhere                           | 3.994 | If the reference curve were perfect, we'd score ~4. |
| Perfect correction, **but only where we can actually measure it** | 6.041 | …                                                   |
| Perfect average dip angle                                         | 6.569 | *Worse* than not cheating at all                    |
| my actual model                                                   | 6.205 |                                                     |

Read rows 2 and 3 together — this is the whole story of the competition.

The reference curve (the "typewell") is a vertical well's GR log used as a template for matching. It doesn't perfectly
describe the rock at the horizontal well's location, so we build a **correction** from the part of the well where we
already know the answer. Row 2 says: if that correction were perfect everywhere, we'd score 3.99. Row 3 says: if it's
perfect **only in the depth range the known part of the well actually passed through**, we score 6.04 — barely better
than my real 6.205.

In other words: **the correction we can actually estimate is already estimated about as well as it can be. The missing
2.2 ft lives entirely in depths the well never visited before going blind.** A frequency decomposition showed that
missing information sits below 16 ft wavelength — fine detail that simply is not present in the vertical well's log at
all.

That is an information wall, not an engineering problem. After measuring this I should have stopped trying to improve
the single model.

Row 4 is the other surprise: giving the model the *true* average dip angle makes it **worse**. The model's hand-tuned
constraints are calibrated around its own imperfect estimate; handing it a better number breaks that calibration. This
is the first sign of a theme that runs through everything below — being more faithful to reality does not mean
predicting better.

## 6. The core impasse — why the model sometimes locks onto the wrong layer

**The failure mode.** Sedimentary rock is layered and cyclic: sand-shale-sand, repeating. So the GR log looks *similar*
at depths roughly 12 ft apart. When the model matches the horizontal well's GR against the reference curve, it can lock
onto the wrong repeat — off by one "floor" of the building. Once locked, it stays locked and follows that wrong layer
for thousands of feet.

The evidence for this diagnosis:

- Errors are **staircase-shaped**: a 4-step piecewise-constant fit covers 95.5% of the well within 3 ft. Errors don't
  drift, they jump.
- The typical jump is **7.48 ft**, and the typewell's own repeat spacing (measured by autocorrelation) has a median of
  **12.5 ft**, with 54% of wells in the 8–15 ft range. Same scale. The jumps go to the neighbouring repeat. **Why it
  cannot be fixed by searching harder.** The algorithm I use (forward–backward) is *exact* — it computes the
  mathematically correct answer given the model. So the model isn't failing to find the best explanation; the best
  explanation is genuinely wrong. Measured at the jump points:

```
cost of taking the correct path (from the smoothness assumption):   30–89 units
how much better the GR data fits the correct path:                  −1.14 units
```

That second number is **negative**. The GR data itself very slightly prefers the wrong layer. No search improvement can
fix that — it's a statement about the data.

**Why I couldn't detect it either.** If I can't prevent the mistake, maybe I can at least flag it and fall back to
something safe. So I built **13 different detectors** — posterior uncertainty, disagreement between forward and backward
passes, evidence scores, disagreement across model variants, gradient-boosted trees on geometry, a CNN on the sequence,
and several more. **Every one performed at chance level.**

The most damning measurement: I looked at *how concentrated* the errors are along each well. In wells that went badly
wrong, the worst 10% of segments account for **34.7%** of the total error. In wells that went fine, that number is
**34.6%**. Identical. Catastrophic wells are not a different kind of failure — they are the same process, just with
bigger amplitude. There is no boundary to detect.

## 7. What failed

This is the part I'd most want to read in someone else's writeup, so here it is in full. The short version: **I tried
about twenty distinct mechanisms; exactly one (the ensemble) worked.** Everything below has a number attached, and most
entries close off a whole family of ideas rather than one experiment.

A recurring lesson worth stating up front: **several of these failed precisely because they made the model more
physically realistic.** The model is deliberately too rigid, and that rigidity is what stops it from bending its
trajectory to fit the wrong rock layer.

### 7a. The dip angle ("rate") — four ways to attack it, four dead ends

"Rate" here means how fast the well is moving up or down through the rock layers. It's the one number GR is supposed to
calibrate.

- **Give it the true average value** → 6.569, *worse* than estimating it (above).
- **Take away its freedom to vary** → 11.083. Catastrophic; the well must be allowed to deviate.
- **Tune how much it's allowed to wander** → sharp optimum at 0.002. Interesting detail: 0.001 (8.445) is *worse* than
  0.003 (6.987). **Being too rigid hurts more than being too loose** — the only place in this project where that's true.
- **Change the shape of the wandering.** I measured the real distribution of rate changes: it has kurtosis **1226** and
  `sd/MAD = 49.9` — wildly heavy-tailed, meaning most steps are tiny but occasionally there's a huge jump (faults,
  structural breaks). This is real, present in 40% of wells. So I replaced the bell-curve assumption with heavy-tailed
  alternatives that match reality: Laplace (7.008), a two-Gaussian mixture (6.74 / 6.97 / 7.14), rare full resets, and
  jumps triggered by wellbore curvature (6.21 / 6.34). **Every single one made the score worse.** Modelling reality
  faithfully made prediction worse, because heavy tails give the trajectory permission to jump — and it jumps to the
  wrong layer.

### 7b. Using the well's XY position

Formation surfaces tilt in 2D, so in principle the well's horizontal heading matters. In practice: only 5.8% of wells
turn more than 15°, fitting a tilted plane and extrapolating is catastrophic (126 ft error vs 26 ft on the turning
wells), and the correlation between "how sharply the well curves" and "how much the rock dip changes" is **0.044**. The
wells are nearly straight; there's no information in the heading.

### 7c. Improving the reference curve

- **Stretching the depth axis** (layers thicken/thin laterally, so the vertical well's depth scale may not match the
  horizontal well's). This is real — spread of about ±2%, and estimable from the known part of the well. But correcting
  it improves the GR match by only 1.8%, far too little to matter.
- **Finer depth resolution.** The typewell is sampled every 0.5 ft. Coarsening it to 1.0 ft costs 0.70 ft of score, so
  the model is genuinely sensitive here — but there is no finer data available, and finer *model* grid (0.25 ft) made
  things worse, not better.
- **Coverage, not accuracy, is the constraint** — see §5.

### 7d. Small stuff, measured and struck off

- **Grid discretisation**: the error floor from representing the trajectory on a 15 ft block grid is 0.056 ft.
  Contribution to the total: 0.0003 ft. Irrelevant.
- **Missing GR readings**: 30% of the blind-section rows have interpolated rather than measured GR. Correlation between
  a well's missing-data rate and its error:
  **−0.049**. The well with the longest continuous gap (240 ft) scores 1.64 ft — one of the best. The system is
  completely immune to this.

### 7e. Landmark anchors — the one that nearly worked

- Mean value: `ORACLE_IR` 6.569 — perfect mean rate is worse than the estimate.
- Degrees of freedom: `SIG_RATE = 0` → 11.083.
- Diffusion magnitude: sharp optimum at 0.002. Notably 0.001 (8.445) is worse than 0.003 (6.987) — **under-constraining
  hurts more than over-constraining.**
- **Kernel shape**: measured `Δrate` has kurtosis **1226**, `sd/MAD = 49.9` — extreme heavy tails, present in 40% of
  wells (genuine, not a data artefact). Yet Laplace (7.008), two-Gaussian mixture (6.74 / 6.97 / 7.14), uniform escape,
  and curvature-conditioned modulation (6.21 / 6.34) **all made it worse**. Faithfulness to the generating process ≠
  better prediction. **Geometry**: XY azimuth projection — only 5.8% of wells turn >15°; plane extrapolation is
  catastrophic on the turning subset (126 vs 26 ft);
  `corr(|Δrate|, |Δz-slope|) = 0.044`.

**Template**: transverse stretch of the typewell TVT axis is real (SD ~2%, estimable from the prefix) but worth only
1.8% residual improvement; coverage — not value estimation — is the binding constraint; 0.5 ft resolution is already
past diminishing returns (coarsening to 1.0 ft costs 0.70 ft pooled, but no finer data exists).

**Representation**: block/grid discretisation floor measured at 0.056 ft (quadrature cost 0.0003 ft) — struck off.

**GR gaps**: `corr(missing rate, log r_dp) = −0.049`; the well with the longest gap (240 ft) scores `r_dp = 1.64`. 30%
of blind rows are interpolated GR and the system is immune to it.

Instead of matching GR values, match **shapes**: find peak–trough–peak patterns in the horizontal well's GR and look for
the same pattern in the reference curve. This gives a sparse set of hard pins — "at this point in the well, the depth is
*here*, ±1 ft."

It works remarkably well where it fires: matching reaches **97.1% top-1 at 2.9% false rate** when the query curve is
built on truth TVT. Crucially, replacing truth with the DP prediction barely degrades it (88.9% vs 89.1%) — shape
matching is invariant to a constant delta offset — **and wrong wells score identically to correct wells (0.959 vs
0.960)**, the only signal in 13 attempts that survived where it was needed. But only 24% of horizontal-well GR events
have any counterpart in the typewell; the best usable rule reaches 61.6% precision at ±2 ft; soft-masking it into the DP
hurt monotonically as the mask hardened (6.167 / 6.171 / 6.196 / 6.207). Geometric consistency voting failed to filter
false anchors because typewell self-similarity makes same-well errors *correlated* — multiple anchors drift into the
same secondary basin together.

### 7f. Fitting a smooth curve instead of a step-by-step path

The trajectory is extremely compressible (cheat measurement:
deg1 6.699, deg3 4.425, deg4 3.820 — **a straight line already matches the DP**). But CMA-ES reaches only 17.6, and
**100% of wells have a global optimum with lower cost than the truth coefficients** (0.849 vs 1.685; two independent
runs converge identically). A smooth trajectory can slice diagonally across multiple horizontal low-cost bands, placing
every step in some local minimum; the truth is confined to one basin and must pass through high-cost regions.
Parameterisation blocks per-block jumps but grants a worse freedom: **continuous traversal of multiple basins.** This is
precisely why the DP's per-block Markov structure plus rate prior wins — it forces local coherence.

## 8. Ensemble — the only thing that worked

The mechanism is **geometric midpoint interpolation on basin disagreement**, not selection. Members that individually
score *worse* than the baseline are the useful ones, because they fail in different directions.

| Member                | config delta                                     | solo CV   |
|-----------------------|--------------------------------------------------|-----------|
| `base`                | MB 3/10/6/30                                     | 6.205     |
| `mbt100`              | MB 5/15/8/**100**                                | 6.315     |
| `k2`                  | `RESIDUAL_K0=2, shrink=1.0`                      | 6.465     |
| `sr0125`              | `SIG_RATE=0.00125`                               | 7.251     |
| `mbacf`               | MB step = per-well typewell autocorrelation peak | 6.166     |
| **equal-weight mean** |                                                  | **5.976** |

Selection discipline (four config-management incidents taught this the hard way):

1. Every member is declared as `BASE_ENV + its own deltas`, never inheriting file defaults; `meta_{tag}.json` records
   the full env and triggers a re-run on mismatch.
2. Divergence pre-screen: drop members with RMS deviation from base < 0.10 ft, or deviation correlation > 0.995 with a
   better member.
3. Swap-greedy (forward + swap + drop) instead of pure forward.
4. Null pruning: each member's marginal contribution against a sign-flipped null.
5. **The final team was fixed by 5-fold membership stability, not by the full-set score** (`k2` 5/5, `mbt100` 5/5,
   `sr0125` 4/5, `mbacf` 4/5). Bootstrap on that pre-registered team: improvement +0.212, P (>0) = 96.8%, no selection
   bias.

Higher-order attempts failed: per-well member selection via GR self-consistency (Spearman 0.043; argmin was *worse* than
random choice), and a PCA of member response across wells (PC1 explains 32% but is a *difficulty* axis, correlating ≤
0.09 with every truth-free well feature).

## 9. CV vs LB — the part worth reading

24 submissions with all three numbers:

```
corr(CV, private)      +0.930      Spearman +0.893
corr(public, private)  +0.404      Spearman +0.511
corr(CV, public)       +0.558
```

**CV predicts private more than twice as well as the public leaderboard does.**
Regression slopes: `private ~ CV` is 0.620; `private ~ public` only 0.275.

Simulation before the reveal (drawing disjoint 52/148 from the 773 CV wells, 20k reps):

- pooled SD on 52 wells: **1.133 ft**, p5–p95 spanning **3.65 ft**
- pooled SD on 148 wells: 0.654 ft
- shake (public − private) SD: 1.385 ft; **73% chance of exceeding 0.5 ft**
- for two models 0.19 ft apart in CV: 24.0% flip on 52 wells, 10.8% on 148, and **30.9% chance the public and private
  orderings disagree**

Observed shake SD came out at 0.985 — same order of magnitude.

There is also a systematic offset: `private − CV = +1.084` (sd 0.475),
`public − CV = +1.296`. 24 of 25 submissions scored worse on LB than on CV, so the test wells are genuinely harder than
the training distribution **and** the small public split adds ±1.1 ft of noise on top. Before the reveal I framed this
as a two-way question — "is the offset a harder test set, or just an unlucky 52 wells?" — with predictions of ~7.26
and ~5.84 respectively. The observed 7.444 settles it: the test set is genuinely harder.

**The rule this supports**: trust CV; use LB only as a tie-breaker when CV differences are under ~0.1 ft; never re-tune
on LB feedback.

## 10. What I would do differently

**Neighbour-well bedding-plane priors.** I closed this axis because only 21 of 773 wells share a typewell file — but
that measures *shared typewell*, not *spatial proximity*. Another competitor independently reached CV≈LB 8.0 using
XY-neighbour bedding planes to estimate `g' = dFE/dMD` and reported it works well. My `xyz_diag` tested something
different ("does XY azimuth help the DP's rate?", corr 0.044) and I over-generalised the negative result. **This is the
one axis I believe was closed in error.**

**Accept the ceiling earlier.** `TPL_COV_ONLY = 6.041` — perfect template values in observable bins are worth only 0.16
ft — was measurable early. It should have redirected effort to cross-well information immediately, instead of the ~10
further single-model mechanisms I tested afterwards.

**Measure before building.** The habits that paid off: every new parameter's off-value must reproduce the baseline
bit-for-bit before sweeping; pass/fail criteria declared before running; oracle probes to bound the ceiling before
implementing; null controls whenever taking a minimum over estimators. These caught at least four wrong conclusions and
three patches that had silently never taken effect.

---