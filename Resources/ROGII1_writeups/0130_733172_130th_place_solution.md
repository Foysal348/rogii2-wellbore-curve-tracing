# 130th place solution

Authors: Michael Timbs | votes 4 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733172

# Geosteering with one channel: our full record from the ROGII competition

*This is what we tried, what worked, what did not, and why. We write in plain language on purpose. The goal is to be useful to the next person who works on this problem, or on any problem where a model must follow a hidden path.*

---

## TL;DR

- **The task.** Predict the position of a drill bit inside a thin rock layer, along about 4,800 ft of horizontal well, from a gamma-ray (GR) log. The metric is row-weighted RMSE in feet.
- **The scores.** The baseline ("the rock does not move") is **16.02 ft**. Our best five-fold cross-validation is **7.57 ft**. Our final hidden-set score is **7.855 ft private and 7.841 public**. The public-to-private gap is **+0.014 ft**, the second smallest of the 420 teams on the final board. We finished **2,997th of 6,191 on the public leaderboard and 130th on the private one**.
- **Three results carry almost all of the distance from 16 to 7.6.** All three are about information rather than model class:
  1. Only one input channel carries signal: the horizontal GR log, matched against a reference log. We measured every other channel as dead, and we have a mechanism for each one.
  2. The best reference log is the well's own landing section, not a nearby vertical well. Same sensor, same hole, same calibration. Worth −0.47 ft.
  3. The remaining error is a random walk. Error falls as $\sqrt{\text{window length}}$ with no floor, and the true dip-rate increments are white. This fact explains 15 of our failed experiments. It also shows that no selector, confidence head or arbitration layer can help.
- **The largest single modelling win was not a model.** It was the grid cell size of a smoother, a discretization parameter. Worth −0.42 ft.
- **The largest lesson was about measurement.** Our cross-validation was honest for eight consecutive submissions. It then stopped being honest, by about 0.6 ft, at the point where we started to fit stacking layers on top of it. A 77-well holdout caught one such failure before we shipped it. Read section 6 first if you read only one section.

---

## 0. The outcome

The public leaderboard scored 26% of the hidden test wells. The private leaderboard scored the rest. Here is what happened between them for the top of the public board:

| Public rank | Public RMSE | Private RMSE | Change |
|---:|---:|---:|---:|
| 1 | 4.608 | 6.653 | **+2.045** |
| 2 | 4.901 | 6.543 | +1.642 |
| 3 | 4.902 | 6.500 | +1.598 |
| 4 | 5.017 | 6.804 | +1.787 |
| 5 | 5.078 | 6.600 | +1.522 |
| 6 | 5.078 | 6.251 | +1.173 |
| 7 | 5.080 | 8.025 | +2.945 |
| 8 | 5.081 | 7.549 | +2.468 |
| 9 | 5.204 | 7.504 | +2.300 |
| 10 | 5.205 | 6.411 | +1.206 |
| … | | | |
| **2,997 (us)** | **7.841** | **7.855** | **+0.014** |

Three teams broke 5.0 on the public board. Nobody broke 5.6 on the private board. The winning private score was 5.639, from a team that sat 31st publicly at 5.648, a gap of −0.009 ft.

Across the top 420 teams on the final leaderboard, the median public-to-private change was **+1.36 ft**. Only six teams moved by less than 0.05 ft. The two smallest movements belonged to the private winner and to us. Private ranks 2 and 3 are also in that group of six.

A team could gain two feet of apparent skill by fitting the public sample, then lose all of it in one step. Most of what we learned in eight days of work follows from taking that seriously.

---

## 1. The problem

Companies drill horizontal wells about two miles long through a rock layer only a few tens of feet thick. The driller must keep the bit inside the pay zone, which is the rock that holds oil or gas. To do this, the driller must know where the bit sits relative to the rock layers. That position is **TVT** (True Vertical Thickness), the height of the bit measured perpendicular to the layering.

The difficulty is that the layers tilt, bend and shift while the well goes sideways. Neither the well path nor the regional maps show these small shifts. Today a human expert reads the logs by hand, for each well. The industry drills about 10,000 horizontal wells each year.

**What we get for each well** (sampled every 1 ft):

- the position of the well in space (`MD`, `X`, `Y`, `Z`) and its GR log (rock radioactivity; different layers read different values);
- a labelled start section (the landing section) where TVT is known, called `TVT_input`;
- a **typewell**: one nearby vertical well with its own GR log, indexed by TVT.

**What we must predict:** TVT for every foot after the labelled section ends, which is about 4,800 ft.

| Quantity | Value |
|---|---|
| Wells | 773 (696 for modelling, 77 held out) |
| Rows total / rows scored | 5,092,255 / 3,407,696 |
| Median labelled prefix / length to predict | 1,703 ft / 4,840 ft (range 407–10,052) |
| Missing horizontal GR | 29.6% of rows (23.5% prefix, 31.7% suffix) |
| Median distance to nearest neighbour well | 470 ft |
| Wells with ≥1 direction reversal | 764 (98.8%), median 5 |
| Baseline: assume the rock does not move | **16.0244 ft** RMSE |

**How we scored everything.** All CV numbers below are pooled RMSE over the 696 modelling wells and all 3,407,696 scored rows, with five frozen well-level folds:

$$
\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \big(\widehat{\mathrm{TVT}}_i - \mathrm{TVT}_i\big)^2}
$$

Each row has equal weight, and we pool across all scored wells. We regenerated cross-well features inside each outer fold. We fitted every blend weight, temperature and shrinkage on four folds, then evaluated on the fifth. We kept 77 wells fully aside, with no training, no tuning, no neighbour pool and no fitted constant. We scored those wells twice in the whole project.

### 1.1 A useful identity: the datum cancels exactly

The training wells carry geological surface picks that we do not get at test time. One of them, the surface depth `ANCC`, relates to the target exactly:

$$
K \;=\; \mathrm{TVT} + Z - \mathrm{ANCC}
$$

$K$ is constant within a well. In 766 of 773 wells its standard deviation is **0.0065 ft** or less, across only 59 distinct field-wide values. So if we measure relative to the end of the labelled section ($t_0$):

$$
y(m) \;\equiv\; \mathrm{TVT}(m) - \mathrm{TVT}(t_0) \;=\; \Delta\mathrm{ANCC}(m) - \Delta Z(m)
$$

The unknown constant $K$ cancels, and $\Delta Z$ is a known input.

The task is therefore exactly this: how much did the rock surface move since the labelled section? Recovery of the datum, of the $K$ value, or of the stratigraphic group of a well is worth zero. We learned this the expensive way. A nearest-neighbour classifier recovers $K$-group membership from surface coordinates at 89.9% accuracy, and that changes nothing. The identity then retired a whole family of proposals without further measurement.

---

## 2. The score ladder

| Stage | What we added | Pooled CV (ft) | Private LB |
|---|---|---:|---:|
| Baseline | carry the last known TVT forward | 16.0244 | — |
| Tabular | gradient boosting, 21 well-local features | 14.5799 | 13.041 |
| Tabular | + structural-datum (neighbour) features | 13.0931 | 11.599 |
| Alignment | GR dynamic-programming decoder | 10.6997 | 10.110 |
| Tracking | blend with a particle-filter tracker | 9.3835 | 8.976 |
| Smoothing | use future evidence (backward pass) | 9.2029 | 8.944 |
| Reference | use the well's own landing GR as the reference | 8.7380 | 8.329 |
| Dynamics | preserve the measured dip instead of decaying it | 8.6018 | 8.310 |
| Sequence | five transformer models, fused | 8.0839 | 8.007 |
| Grid | exact grid smoother, finer cells, multi-resolution | **7.5748** | **7.855** |

The two columns are not measured on the same wells, and §6.3 is about that gap. The private column shows the nearest submitted bundle at each stage. Two rows shipped at a slightly different CV than the best-at-stage figure in the ladder: the tabular stage shipped at 13.3569, and the final stage at 7.5779. §6.3 gives the exact CV-to-submission pairing.

The sections below describe each step, including the wrong turns, which carry most of the lessons.

---

## 3. What worked

### 3.1 The height of the rock is smooth; the position in it is not

Our first models were gradient-boosted trees on per-row features. Features taken from nearby wells did not help. They made the model worse (14.9955 against 14.8290). The reason became clear when we looked at well pairs closer than 500 ft:

- median difference in raw TVT between the two wells: **37.7 ft**;
- median difference in $\mathrm{TVT} + Z$, which is the height of the rock surface in space: **9.21 ft** (p90 29.7).

Raw TVT is not a spatial field. The driller steers up and down inside the layer, so two close wells sit at very different positions in it. But the surface of the layer moves slowly in space. When we rewrote the neighbour features in the $\mathrm{TVT} + Z$ coordinate, we got the largest tabular gain of the project: **−1.49 ft**. Its `datum_residual` term carried 3.6 times the importance of any other feature.

This phase gave a second lesson: model size was never the constraint. The same 21 features at 6 times the tree capacity scored 14.8290, against 14.5799 for the small model. One feature block produced the entire gain. This pattern repeated at every later stage, and we stopped treating model size as a lever.

A ceiling study then forced a change of direction. Interpolation of the rock surface from neighbour wells cannot work. A local plane fit, which can represent dip and strike, scores **96.77**. Inverse-distance weighting scores **95.69**. Both are far worse than 16.02 for the assumption of no movement at all. At 470 ft well spacing, the surface cannot be resolved to the roughly 2 ft that the task needs. But an oracle test showed that knowledge of the two-parameter linear drift trend of each well would give a score of **6.05**. The error is a smooth per-well object, and space cannot supply it. So we turned to the only channel that sees the rock directly: the GR log.

### 3.2 Matching the GR log, and three defects that almost killed it

The idea is to compare the horizontal GR log against a reference log whose TVT is known. The best match tells us where the bit is. We built a decoder that searches TVT paths over a ±40 ft lattice with a dynamic program and a smoothness prior.

Our first build gave a median position error of **13.66 ft** against a prior of 5.61. We wrote the whole direction up as closed, and we gave a mechanism for it: match discriminability tracks how much stratigraphy a window crosses; it needs at least 16 ft of span; and windows long enough to get that span have 7.05 ft of prior shape error against a tolerance of about 1 ft. The requirements do not overlap at any window length.

That verdict was wrong. The build had three defects.

| Defect | What it did wrong | Effect of the fix |
|---|---|---|
| **Scoring by correlation** | Correlation sees only the shape of the GR curve and is invariant to level. The code fitted a GR amplitude and offset map on the prefix, then threw it away. But the driller steers to hold the well flat, so there is often no shape to see. The level ("this rock reads 80 API; the reference reads 80 only at these depths") is evidence at a single row and needs no traverse. | median position error 19.5 → **15.5 ft**; truth in the top 5% of candidates 12.1% → **20.7%**; at span < 1 ft, 22.1% within 5 ft against 12.7% |
| **Flat start** | At the end of the labelled section we know the position exactly. The lattice was initialised uniformly over the full ±40 ft grid, so the first window picked an arbitrary branch. The smoothness prior then held that branch coherently, and the result was confidently wrong. | 13.66 → **7.30 ft** (un-anchored ablation 8.85 against 4.78 anchored) |
| **A validity floor that counted rows, not feet** | We required 300 valid rows per window. 114 of 696 wells log GR every **2 ft**, so a 600 ft window holds about 233 rows. Every window of those wells was rejected. | usable wells 582 → **695 of 696**, and the score improved rather than diluting |

After the corrections, the position error of the decoder was **4.78 ft** against the 5.53 ft prior it started from. It now beats its own input. Deployed with per-fold temperature and shrinkage, it scored **10.6997** pooled.

Here is the difference between level and correlation, in code. It is nine lines, and it was worth more than any architecture we built:

```python
# Scoring every candidate offset for one window of horizontal GR `gw`.
# `valid_ref` is the reference log sampled at each candidate TVT; `gn` is `gw` z-scored.
if mode == "level":
    # (a, b) are the amplitude/offset map fitted on the labelled prefix — and KEPT.
    # Absolute level is evidence at every single row.
    mse = np.nanmean((gw[None, :] - (a_amp * valid_ref + b_amp)) ** 2, axis=1)
    score = 1.0 - mse / (gw.var() + 1e-9)
else:                                   # the reflexive choice, and the wrong one
    mu = np.nanmean(valid_ref, axis=1, keepdims=True)
    sd = np.nanstd(valid_ref, axis=1, keepdims=True)
    refn = (valid_ref - mu) / (sd + 1e-9)   # <- discards (a, b) entirely
    score = np.nanmean(refn * gn[None, :], axis=1)
```

A score that is invariant to gain and offset is the reflex choice for log matching, and it throws away about half of the localisation. Measured later on identical windows, correlation ranks the true path at percentile 0.335, where the level-aware loss reads 0.19. The other two defects were an invariance and a guard. Both looked like good hygiene, and both did quiet damage. Test your guards. They are code too.

We also learned that an average of many versions of this decoder does not help. We built twelve realisations across two scoring functions, five window scales and four temperatures. Individual correlation with truth was 0.095 to 0.283, but pairwise error correlation was **+0.629**, and it held at +0.562 across scoring families. The realised ensemble plateaus at 0.359 against an independent-averaging ideal of 0.688. The effective ensemble size is $1/0.629 \approx 1.6$, which matches the observed plateau. Where one GR match is ambiguous, all of them are ambiguous in the same way. The limit is informational, not algorithmic.

### 3.3 A tracker, and the value of a backward pass

The next component is a sequential Monte-Carlo tracker. Particles carry a state of position and dip rate. Each particle is weighted by how well it explains the observed GR, and 32 seeds are combined by log-likelihood weighting. The filter core here is not ours. We ported it from the public notebook lineage on this competition; see §11. Standalone it scored **11.32**, which is worse than our decoder. Blended with the decoder through one per-fold scalar, it scored **9.3835**, a gain of −1.32.

Why it pays is measurable. The two error streams correlate at **0.415**, while errors within our own decoder family correlate at +0.645. The blend collects exactly what the correlation predicts. This became our screening rule, and we confirmed it in both directions:

| Track | Standalone score | Value added to the pool |
|---|---:|---:|
| The best standalone track we ever measured: the strongest public tabular engine, ported faithfully (163 features, 5 boosters, spatial priors, beam search, multi-scale correlation) | **10.18** | **−0.01** (error correlation 0.64 / 0.83) |
| The worst track we ever measured: an exact grid smoother | **12.58** | **−0.088**, later **−0.51** |

Do not screen a component by its standalone score. Screen it by how little its errors correlate with the pool you already have. For two estimates with equal error variance $\sigma^2$ and error correlation $\rho$, the mean has variance

$$
\sigma^2_{\text{mean}} = \frac{\sigma^2}{2}\,(1 + \rho)
$$

A weak but independent estimate therefore helps, and a strong but correlated one barely moves the answer.

Then came the cheapest gain of the project. A causal filter estimates row $m$ from rows $\le m$ only. A **smoother** re-estimates each row from the whole lateral, forward and backward. It runs forward filtering and backward sampling over the particle cloud that the filter already computed. It adds no parameters and uses no labels.

| | Standalone | In chain |
|---|---:|---:|
| Causal filter | 11.3231 | 9.3835 |
| Forward-backward smoother | **10.9218** | **9.2029** |

We replicated the gain at −0.314 ± 0.053 over three independent seed bases. The gain concentrates far from the labelled end: −0.42 at 2 to 4 kft, and −0.48 beyond 4 kft. There is a small cost near the labelled end. This is exactly where the error lives, and no tail detector is required. Backward evidence stayed, to the end, the only mechanism we measured that moves the structural channel of the residual: +0.040 of local-rate correlation, flat across suffix-length terciles.

### 3.4 Use the past of the well itself as the reference

The briefing deck from the data providers contained one observation that we never saw used in any pipeline:

> the lateral's GR correlates better with the well's own pre-Prediction-Start GR, projected onto TVT, than with the typewell GR.

In hindsight it is obvious. The landing section logged the same rock with the same tool in the same hole, at higher resolution, over exactly the TVT band that the lateral oscillates in. The typewell is a different hole. It may use a different tool, it was drilled at a different time, and it sits hundreds to thousands of feet away.

The construction is 20 lines, and it is target-free. It reads the visible prefix and the typewell, and nothing else:

```python
def hybrid_ref(prefix_tvt, prefix_gr, tw_tvt, tw_gr, step=0.5, min_rows=50):
    """(grid, gr) on a `step`-ft TVT grid: prefix bin means where visited, typewell else."""
    grid = np.arange(tw_tvt.min(), tw_tvt.max() + step, step)
    out = np.interp(grid, tw_tvt, tw_gr)              # typewell fills everything first
    m = np.isfinite(prefix_tvt) & np.isfinite(prefix_gr)
    if m.sum() >= min_rows:
        b = np.round(prefix_tvt[m] / step).astype(int)
        s = pd.DataFrame({"b": b, "g": prefix_gr[m]}).groupby("b")["g"].mean()
        lut = dict(zip(s.index.to_numpy(), s.to_numpy()))
        gi = np.round(grid / step).astype(int)
        for i, q in enumerate(gi):
            if q in lut:
                out[i] = lut[q]                        # own-prefix wins where it exists
    return grid, out
```

Use full replacement, not a blend. A 50/50 blend is much weaker. Apply no amplitude correction. The two logs share a calibration, and every correction map we tried made the match worse (paired over 150 wells, zero seed noise: offset $t = 6.53$, affine $t = 2.77$, scale-ratio $t = 5.26$).

| | Typewell reference | Own-prefix hybrid |
|---|---:|---:|
| Raw tracker, 300 wells, paired seeds | 12.303 | **10.820** |
| 32-seed track, 696 wells | 11.3231 | **10.6780** |
| Forward-backward smoother on that emission | 10.9218 | **10.2490** |
| Fold-honest chain | 9.2029 | **8.7380** |

That is −0.47 ft from one target-free change and one scalar. The gains compose: the smoother is worth −0.43 on the new reference, against −0.31 on the old one.

One correction to the briefing. It predicted that the gain would be strongest for wells that climb back into rock they already logged. The geometry is real: up-going wells have 0.885 prefix coverage of their scored interval, and down-going wells have 0.425. But the measured advantage is **+0.6738 up against +0.6750 down**, which is identical to three digits. The apparent gradient across coverage quartiles is a pure difficulty confound. Normalised by the baseline of each well, Spearman(coverage, skill) = −0.009. A gate on coverage loses money (10.36 against 10.25). The mechanism is same-instrument fidelity, which applies everywhere, including in the gaps. The sense a practitioner has of "where I am confident" is not the same as "where the observation model is better specified".

### 3.5 Keep the dip you measured; do not decay it to zero

The momentum term of the tracker (0.998 per row) decayed the observed dip rate toward zero as the well went on. The correct geological assumption is the opposite: the rock you just measured is the best guess for the rock ahead. So we pulled the rate toward the dip observed at the end of the landing section, $r_0$, instead:

$$
r_m \;\leftarrow\; r_0 + \beta\,(r_{m-1} - r_0) + \varepsilon_m, \qquad \beta = 0.998
$$

```python
expected_rate = MOM * rate_t                              # before: decay toward 0
expected_rate = ir + MOM * (rate_t - ir)                  # after:  decay toward the
                                                          # observed prefix dip `ir`
```

That is one line of physics. The filter went from 10.678 to **10.103**, the smoother from 10.249 to **9.884**, and the chain from 8.7372 to **8.6018**. We also tried a richer fold-fitted mean, $b_0 + b_1 r_0 + b_2 u$. It was **1.56 ft worse**. The simpler physical assumption was the one that paid.

### 3.6 A deep sequence model: useful, but not the main lever

We trained a pointer transformer over the full lateral: 17.6 M parameters, d320, 10 layers, ALiBi, 2 ft tokens, and a 4,096-token context. It cross-attends a 449-bin TVT-offset grid that carries the typewell GR, the own-prefix raster and multi-scale smooths. It consumes the classical chain and the tracker paths as dropout-guarded prior channels. It trains a pointer cross-entropy ($\sigma$ annealed 2.5 → 1.0) plus a cumulative-increment head. Five fold-specific models, fused convexly per distance bin, scored **8.0839**.

It taught us three things beyond its score:

1. The classical path is a load-bearing input, not a fusion candidate. If we mask it at inference, which is in-distribution because the model trains with 20% chain dropout, the cost is **+0.656 ft** (8.0839 → 8.7402). This holds even though the path earns approximately zero fusion weight. Prior channels and fusion candidates are different roles. We nearly deleted the wrong one to save compute.
2. Checkpoint selection matters. Late training keeps improving the pooled loss while it degrades the per-well tail.
3. The model wants the prior distribution it was trained with. If we feed a newer and better classical track into the input channel at inference, the result is worse than a fusion of that track afterwards (7.7148 against 7.6996).

A five-fold coordinate-MSE continuation read 8.0892 against 8.0839. It won only on the single fold we screened it on, which is a single-fold selection artefact.

### 3.7 The last large win was a grid size

The one track that adds information the pool lacks is an exact grid forward-backward smoother over the joint state

$$
\big(\mathrm{TVT},\;\; d(\mathrm{TVT}+Z)/d\mathrm{MD}\big)
$$

This is the deterministic sibling of the particle filter. A public notebook prompted the mechanism; see §11. Alone it is our worst track, at 12.58 with its guard. But its window-rate error correlation with the pool is **+0.602**, where every other pair reads 0.90 to 0.96. It also raises the multiple $R$ for local rate from 0.816 to 0.840, where any other track moves it by 0.004 or less.

Then came a mundane observation. Its 0.5 ft position cells are coarse relative to how far TVT moves per row. So we halved the cell and changed nothing else:

| Position cell | Guarded standalone | Full candidate |
|---|---:|---:|
| 0.5 ft | 12.58 | 7.9769 |
| 0.25 ft | 11.21 | 7.7704 |
| 0.125 ft | 10.19 | 7.6128 |
| **0.0625 ft** | 9.99 | **7.5779** |
| 0.03125 ft | regresses | not run |
| 0.125 + 0.0625 fused | — | **7.5748** |

That is −0.42 ft from a discretization parameter, which is more than any model we built. It is monotone, and we confirmed it on the full cohort at every step. Note the 1/16 ft row: its standalone score got worse (8.64 against 8.19 on the screen) while its value in the blend improved. Screening on added information rather than standalone accuracy mattered one final time. The 0.25 and 0.5 ft grids receive exactly zero weight in the multi-resolution fusion.

Two footnotes:

- **We checked the attribution.** The implementation sets the transition spread to `max(σ, 0.35·step)`, so a finer cell sharpens quantisation and narrows the transition kernel at the same time. Decoupling controls show that neither alone explains the win. If we hold the spread fixed and refine the cells, the blend gets worse (6.9133 → 7.0163). If we narrow the spread at fixed cells, it also gets worse (7.2092 and 7.0599 against 6.9133). The optimum is genuinely the pair, at `(step = 0.0625, spread = 0.021875)`. We measured that neither factor alone explains the win. We did not measure that the pair is globally optimal.
- **The track needs a hard guard.** Raw pooled RMSE for this track is 169 to 548 ft, because four of 696 wells pin numerically to the edge of the ±100 ft position grid and carry **99.5%** of the squared error. Any prediction that leaves ±150 ft has pinned, by construction. That test uses no labels, fires on 4 wells, and falls back to the chain. Without the guard the track is unusable. With it, the track is the best lever in the project.

### 3.8 One scalar of calibration

The diagnostics said that our tracks are under-dispersed in their within-well rate variation only. The window-level true-on-predicted slope is 1.04 to 1.14, against a per-well slope of 1.013. So we expand each path about its own secant. This preserves both endpoints and the whole-well average rate exactly:

$$
p_{\text{new}} \;=\; p + (k-1)\,(p - s), \qquad s = \text{the secant joining the first and last predicted rows}
$$

```python
def redisperse(md, pred, k):
    """Expand `pred`'s departures from its own secant by `k`. Endpoints preserved."""
    lo, hi = int(np.argmin(md)), int(np.argmax(md))       # keyed off MD, not row order
    span = md[hi] - md[lo]
    secant = pred[lo] + (pred[hi] - pred[lo]) * (md - md[lo]) / span
    return pred + (k - 1.0) * (pred - secant)
```

This is one scalar, fitted outside each scored fold. No labels enter the transform. It is worth **−0.070 at $k = 1.15$**, and the fitted optimum matched the independently measured slope of 1.14. The diagnostic predicted the optimum, which is what separates a real lever from a fit artefact.

---

## 4. The main finding: the remaining error is a random walk

At 8.08 ft, every architectural lever returned tenths. So we stopped building models and ran diagnostics for three days. The results reorganised our plan.

### 4.1 The error lives in slow drift, at every scale

Take our best model and, with the answers in hand, remove the best constant offset per well, then per quarter-well, and so on:

| Oracle removed | Remaining RMSE |
|---|---:|
| constant per well | 5.2493 |
| constant + linear drift per well | 3.7242 |
| constant + drift + curvature per well | 2.9547 |
| **constant per quarter-well** | **2.8708** |
| constant + drift per quarter-well | 1.6121 |

A per-window constant beats a per-well constant plus drift plus curvature. The error is drift, and it drifts at every scale. A small improvement in local dip rate integrates along the well, so the value curve is steep:

| local-rate correlation | 0.839 | 0.874 | 0.904 | 0.930 | 0.951 | 0.968 |
|---|---:|---:|---:|---:|---:|---:|
| pooled RMSE | 8.084 | 7.297 | 6.552 | 5.866 | 5.262 | 4.771 |

$$
+0.035 \text{ of local-rate correlation} \;\approx\; -0.79 \text{ ft of RMSE}
$$

Earlier we had priced this channel as one number per well, and closed it. The per-well rate of the tracker already correlates 0.807 with truth and is conditionally unbiased, with a true-on-predicted slope of 1.013, and a 101-feature fold-honest search for the residual returned a correlation of +0.098. All of that is correct and all of it is irrelevant, because dip is not one number per well. The true price was about 20 times higher. We under-priced the remaining prize by an order of magnitude, for two weeks.

### 4.2 There is no noise floor

Refine the window further:

| Windows per well | ft per window | Residual after removing per-window constant |
|---:|---:|---:|
| 1 | 4,840 | 5.2493 |
| 4 | 1,210 | 2.8711 |
| 16 | 303 | 1.1974 |
| 64 | 76 | 0.4813 |
| 256 | 19 | **0.2446** |

The residual falls smoothly with no floor, and it scales as

$$
\mathrm{RMSE}(L) \;\propto\; \sqrt{L}
$$

The ratio per halving averages 1.47, against $\sqrt{2} = 1.414$. Independently, the true local dip rate is white across windows: lag-1 autocorrelation is −0.154 at 2.4 kft and −0.001 at 0.6 kft.

Together these say that the true dip-rate increments are white noise, and that their integral, the position error, is a Brownian motion. The remaining error is not measurement noise and not reference-log error. It is entirely low-frequency path error, which is the accumulated sum of small unpredictable dip changes.

This fact explains 15 of our earlier negative results, because a random walk carries no information about itself:

- no selector can choose the right realisation per well;
- no confidence gate can find the bad wells;
- no residual head can correct the path from its own features.

All of those returned approximately zero when we tested them. Now we know they had to.

The table above is also a design table for instrumentation. One perfect absolute position fix per well would give 5.25 ft. One every 2,420 ft would give 4.02 ft. One every 1,210 ft would give 2.87 ft. We operate at 8.08 with none.

There is a further consequence for a pool of models. Window-rate error correlation between tracks is **+0.90 to +0.96**, which is tighter even than their per-well bias correlations of 0.51 to 0.92. The error is common-mode. No amount of ensembling across a correlated pool addresses it. This is why the one decorrelated track (§3.7) mattered much more than its accuracy suggested.

### 4.3 We tried to build a position fix, and the geology defeated it

The natural idea is to hold the shape of the tracker inside a window, where local-rate correlation is about 0.84, and to estimate the single vertical shift $\delta$ that best matches the GR of that window against the reference sampled at `tvt_pred + δ`. This is target-free, and we used truth only to score it. Our pre-registered gate was an offset sd below 3 ft on a confident subset, and below the offset error of the tracker itself.

It failed at every window length (150 to 1,200 ft), every search span (±6 to ±40 ft), on both references, and on the confident subset as well as the full set. The mechanism is this: the match surface carries real structure, and in one example well the peak correlation is 0.502 with a surface sd of 0.299, but its argmax lands on a rival stratigraphic alignment. A different part of the reference looks the same. The true $\delta$ was +1.11 ft, and the estimator chose +29.75. At ±40 ft the estimator is effectively uniform over its search range, with an sd of 23 against 23.1 for uniform.

The obvious repair is to estimate $\delta$ at 300, 600 and 1,200 ft about the same centre, then keep only the centres where the scales agree. This also failed at every agreement threshold. At a spread of 0.5 ft or less, where all three scales agree to within half a foot, the fix reads 9.07 against 5.89 for doing nothing.

The aliases are scale-consistent. A wrong alignment that reproduces itself at three window scales is a genuinely repeating stratigraphic pattern, not estimator variance, and no consistency or confidence filter removes real geology. Filtering buys precision in the estimator and none in the answer.

### 4.4 The last prize is identified and unreadable

An oracle that knows the one true rigid vertical shift of each well is worth **3.32 ft** on the tracker, 3.01 ft on the classical blend, and **2.62 ft on the sequence track itself** (8.5523 → 5.9307), and it wins on 91.8% of wells. It is the single largest identified quantity left in the problem. We tested three ways to read it from GR:

| Read-out | Correlation with the oracle shift |
|---|---:|
| Hand-built GR misfit, argmin over ±20 ft | **−0.076** (p = 0.046), which is *anti*-correlated |
| Hedged posterior over two GR misfit modes | −0.065 to −0.033 |
| The transformer's own 449-bin learned emission, scored on its own path | **+0.055** (p = 0.15), worth −0.008 ft |

The hedged posterior deserves a note. It is the only candidate in this family that is not a selector. A posterior mean over two modes never needs to know which mode is right, which is why it survived the closure of every selector before it. A sweep of the temperature spans the whole space: $T \to 0$ gives mode-picking, and $T \to \infty$ gives no shift. There is no interior optimum. The estimator improves monotonically as it converges on doing nothing. You cannot hedge your way out of a misfit surface that points the wrong way. Hedging only halves the size of a correction that has the wrong sign.

The learned-emission row required a control that we nearly missed. If we shift a weaker track under the emission of the transformer, the result looks like a breakthrough, at $r = +0.397$ to $+0.565$. But that is blending, not read-out. A control that shifts by the mean gap to the sequence path, and consults no likelihood at all, correlates 0.88 with it and outperforms it (−0.483 against −0.415). The partial $r$ given that control is **+0.020 (p = 0.59)**. Only the row where the sequence emission scores its own path is a clean measurement, because there the confound is zero by construction, and it reads +0.055.

Our verdict is that the level channel is empty, not broken. Two architecturally independent read-outs rank the largest remaining quantity at $|r| \le 0.06$. We stopped building read-outs over GR. Anyone who tries should budget accordingly.

---

## 5. What did not work

The negative space holds most of the information. Each entry states the scope it bounds.

### 5.1 Empty channels

| Channel | Measurement |
|---|---|
| Cross-well surface **value** interpolation | 73.2 anchored and 123.6 un-anchored, against a 15.03 flat reference; 15.68 even within an exactly matched stratigraphic group. At 470 ft spacing the surface cannot be resolved to the roughly 2 ft the target needs, and the driller actively steers to hold it flat |
| Cross-well surface **gradient** (dip field) | interpolated dip error 0.0776 ft/ft, which is **1.28 times the standard deviation of the signal itself**, so it is worse than an assumption of zero dip; 194 times coarser than a 2 ft budget over 5,000 ft requires; integrates to 388 ft of drift |
| The well path as a geology signal (driller-reaction lag) | dip-vs-trajectory correlation is about 0.03 at every lag from −400 to +600 ft. It decreases in positive lag and is maximal at negative lag. Drillers do not track the formation at this scale |
| Own-well GR self-similarity (multi-scale correlation) | never beats the flat baseline at any search band; the sweep is monotone toward "do nothing" |
| Typewell formation labels | 678 of 773 wells traverse exactly one formation in the scored interval (formations median 89.5 ft thick; median scored TVT spread 26.4 ft). With oracle labels and oracle maps, a centroid anchor scores 22.5 against a 15.9 flat baseline. The ceiling of the whole channel is **8.509** |
| A same-sensor reference built from neighbouring laterals | indistinguishable from the supplied typewell, at a median of 17 candidate levels per row |

### 5.2 Selection, arbitration and confidence: fourteen instruments, all near zero

Per-well realisation selection through a held-out slice of the prefix gave a rank transfer of −0.024. Selection scored 0.105 against 0.309 for the plain ensemble, and it improved monotonically as it ignored the prefix evidence. Likelihood weighting across heterogeneous realisations moved 0.371 to 0.375. Perturb-and-MAP path sampling collapsed monotonically with noise scale, and its score had the wrong sign. Transition-noise sampling explored 0.1 to 2.2 ft against an 8 ft error sd, because the dynamic program re-optimises globally under every draw and snaps back to its ridge. A per-row arbitration model gave +0.124 against a two-track per-row oracle of 6.481, which collects 3.5%. We also tested distance-dependent blend weights; per-well weights from 23 confidence features (Spearman 0.182, +0.009); posterior-sd gates; multi-cut prefix backtests with soft blending; autocorrelation-adaptive temperature (+0.32 ft worse, p = 0.0007); affine GR recalibration at the heel (+0.62 ft worse); pseudo-start self-calibration on the one model explicitly trained for it ($|r| \le 0.11$ against every target, including its own error magnitude); hedged bimodal posteriors; and per-well GR channel quality, which is genuinely predictable at +0.335 fold-honest, but correlates +0.091 with the quantity we wanted to route on even as an oracle.

Every per-well read-out we built on GR lands at $|\rho| \le 0.18$. We measured this independently on the level shift, on six prefix channels, on the emission-sharpening advantage, and on channel quality. That is the binding constraint, not the information content of GR. Pooled, the true path ranks at median percentile **0.0047** of 129,591 candidate paths. GR has plenty of pooled information and almost no per-well routing information.

### 5.3 Model-side failures

- Student-t observation likelihood: falsified under replication.
- Amplitude and offset correction maps: every variant degraded the ranking of the true level.
- Supervised structured registration with a CRF: killed at its own local-ranking gate. A raw six-channel dilated ConvNet reads 0.1957 against 0.1858 for the Gaussian ($t = 3.10$), which is significantly worse.
- Coarse-block correlation as a proposal distribution: rank 0.335 against 0.19, and the rank combination is +0.024 worse than the level loss alone ($t = 11.40$).
- Counterfactual path verification: killed before any training, because 158 of 696 wells are unrepresentable by the candidate path family at any shortlist size.
- Global whole-sequence fitting: 32.13 and 76.95 ft.
- Multi-token prediction: it does not survive its own rollout. Per-step error compounds from 5.67 to 27.4 by step 12, against a 15.94 flat-hold.
- Per-well linear fits of the path: the path already estimates its own trend at $r = 0.78$ to $0.86$, and a projection onto that trend is 0.72 to 1.39 ft worse. The path carries real information beyond its own trend.
- Well-level residual heads: ridge selects exactly zero correction, and tree models make it worse.

### 5.4 Two late negatives that close popular escape routes

**"Just scale the model."** Two top-10 competitors publicly attributed their gains to more training compute, so we tested it directly. We trained one 52.3 M-parameter model (d512/L12) on all 696 modelling wells, at about 3.3 times the compute of the entire prior three-model ensemble. It ties. It scored 7.5148 on the 77 held-out wells against 7.5912 for the old ensemble, through the identical code path. It was better on 36 of 77 wells, with a sign test p = 0.65 and a bootstrap CI of [−0.42, +0.29]. The eval curve went flat at 37% of the schedule. A capacity probe explains why: one checkpoint scored on wells it trained on reads a median of 3.86, against 5.94 on wells it never saw. At 52 M parameters it already memorises 696 wells. We were data-limited, not capacity-limited. One caveat: we killed the run before the cosine LR decay tail, so we measured a plateau at near-peak LR, not a completed schedule.

**"Then augment the data."** We built a generator that re-times each well through a monotone MD index map, $\text{tvt}'[u] = \text{interp}(\phi(u), u, \text{tvt})$, and carried GR through the same $\phi$. Every (GR, TVT) pair is therefore one the well actually produced. This gives unlimited synthetic geologies, with no rock model and no sim-to-real gap. We ran four arms at 0, 0.5, 1 and 2 times warp strength:

| | standalone | corr with control | incremental rate-$R$ |
|---|---:|---:|---:|
| control | **9.55** | — | — |
| warped, 0.5×–2× | 10.95–11.10 | **0.967–0.972** | **+0.021 to +0.034** |
| rate-grid smoother (reference) | 11.09 | — | **+0.215** |

The apparent decorrelation is noise dilution, not information. The warped arms are 97% correlated with the control while 1.5 ft worse, with no dose-response across a 4-fold range. A reparameterization only re-times rate that the well already contains, so it cannot inject rate information the pool lacks.

### 5.5 One negative that is a warning about diagnosis itself

We found a genuine defect. The tracker estimates its per-well GR noise scale from prefix GR, with missing values filled by zeros. Every well has missing prefix GR, at a median of 20% of rows, so the scale is partly measuring the gaps. It is 2.75 times too wide, the error varies per well (Spearman +0.80 with missing fraction), and three independent derivations agreed on the factor.

Fixing it makes the filter 2.5 ft worse ($t = 19.5$, replicated over three seed bases).

The reason is that the observation noise of a particle filter must absorb the sensor noise and the state error of the filter itself. Set it to sensor noise alone, and particles that drift briefly off the true path are annihilated. That is depletion, and the filter diverges. The inflated scale was doing legitimate work. A diagnosis of a misspecification does not entitle you to the gain from fixing it. Measure the fix.

The same effect reappeared in the grid smoother three days later. When we switched its noise rule from gap-filled to finite-only, edge-pinned wells went from 4 to 106.

That screen also produced the one live unexploited result in the project. Sharpening the emission is worth −4.62 ft on the worst 50 wells, at a 0.75 win rate. It survives a winner's-curse control, where we re-select the tail on one seed base and measure it on the other two. The per-well preference transfers across seed bases at −1.068 ft, against a −2.83 in-sample oracle. It has no admissible read-out: a fold-honest regression from 25 target-free features to the advantage reads +0.155, and routing loses money at every threshold. The effect is real, stable and transferable, but we cannot route to it.

---

## 6. Where the score actually came from: three holdouts

Read this section first if you read only one section.

### 6.1 The five folds: what we optimised, and what that cost

We chose checkpoints, fusion forms, context lengths, temperatures, grid resolutions and blend structures by inspecting five-fold CV scores. That is normal practice. It is also, cumulatively, a fitting procedure with an unknown number of effective degrees of freedom, and it always points the flattering way. We knew this and wrote it in our limitations. We did not know the magnitude.

### 6.2 The 77-well vault: it fired, and we listened

We reserved 77 wells at the very start of the project. They appear in no fold, no neighbour pool, no fitted constant and no training run. We spent our one decision-making look on a candidate that our CV loved. (We read the vault once more later, as the evaluation set for the scaling experiment in §5.4. That was after the decision below, and not in response to it.)

The candidate was a 300 ft window Ridge head over local disagreement among eight tracks. It took our CV from 7.4831 to **7.2029**, a gain of 0.28 ft, with a paired-well bootstrap 95% interval of [−0.502, −0.068] and P(improves) = 0.996. By every internal test it was the best object we had.

On the 77 vault wells:

| Track | Vault RMSE |
|---|---:|
| classical chain | 6.9207 |
| **base (no window head)** | **6.9358** |
| rate grid | 7.0010 |
| sequence fusion | 7.0798 |
| **the frozen 696-well window head** | **7.2323** |

A CV gain of 0.28 ft became a holdout loss of 0.2965 ft, a sign flip of 0.58 ft.

Read the sign test, not the pooled delta. The −0.2965 alone is only $z = 1.57$ (paired bootstrap sd 0.1894, 95% CI [−0.064, +0.670]), and three wells carry 70.5% of the increase. On that evidence alone, we would have been rejecting on noise. What was decisive is that the head helped only 25 of 77 wells (binomial p = 0.0028, Wilcoxon p = 0.0003) and moved the median well from 4.314 to 4.823. Pooled RMSE on about 77 wells is tail-dominated, so always run the per-well sign test alongside it.

The mechanism is exactly the exposure described in §6.1. We selected the architecture of the head by repeated inspection of the same CV number: width nesting, then pruning, then re-nesting, and we kept each step because it lowered 7.2. Fold-honest cross-validation does not protect you against choosing the architecture by cross-validation.

So we did not ship it. We shipped the CV-worse 7.5779 object instead. That decision is the highest-value thing the holdout bought us, and §6.3 says why.

### 6.3 The hidden set: our CV was honest for eight submissions, then it was not

Now that the competition has closed, we can line up every submission against the CV number that produced it:

| # | What was in it | 696-well CV | Public (26%) | Private (74%) | **Private − CV** |
|---:|---|---:|---:|---:|---:|
| 1 | GBM, 21 well-local features | 14.5799 | 13.860 | 13.041 | −1.54 |
| 2 | + structural-datum / donor block | 13.3569 | 11.674 | 11.599 | −1.76 |
| 3 | GR decoder stack | 10.6997 | 11.002 | 10.110 | −0.59 |
| 4 | + particle-filter blend | 9.3835 | 8.746 | 8.976 | −0.41 |
| 5 | + backward smoothing | 9.2029 | 8.505 | 8.944 | −0.26 |
| 6 | + own-prefix emission | 8.7380 | 8.212 | 8.329 | −0.41 |
| 7 | + prefix-centred transition | 8.6018 | 8.100 | 8.310 | −0.29 |
| 8 | + sequence transformer layer | 8.3831 | 8.218 | 8.007 | −0.38 |
| 9 | **+ multi-resolution rate grid, re-dispersion (final)** | **7.5779** | **7.841** | **7.855** | **+0.28** |

For five consecutive bundles the hidden wells read 0.35 ft better than our CV, which is a stable cohort offset. The final bundle read 0.28 ft worse. Nothing about the wells changed. What changed is that bundle 9 was the first whose top three layers were all fitted by looking at the CV folds: the multi-resolution fusion weights, the two-scale re-dispersion coefficients and the rate-grid weight.

Read the shift against the established offset, and about 0.6 ft of our final CV score was selection, not skill. A second measurement agrees: the last −0.81 ft of CV gain (8.3831 → 7.5779) delivered −0.15 ft on the hidden set, which is about 19%, and inside the noise of a comparison over about 150 wells.

Two things follow, and we believe both generalise:

1. A cross-validation number degrades in proportion to how much of your object was fitted by looking at it. It does not degrade with the number of wells it covers, nor with whether each individual weight was fold-honest — ours all were. It degrades with the total number of decisions taken by reading it.
2. The holdout paid for itself. Bundle 9 already gave back 0.6 ft to selection. The object the vault killed carried one more layer of CV-fitted stacking on top of bundle 9. We cannot prove what it would have scored on the hidden set. But the vault and the private board are two independent instruments that point the same way, and thanks to the first one we never had to find out on the second.

### 6.4 The public board against the private board

Finally, the number from §0. The median public-to-private change across the 420 teams on the final board was **+1.36 ft**. Ours was **+0.014 ft**, the second smallest in the field, behind the winner at −0.009.

The public leaderboard scored about 52 wells. We bootstrapped our own CV at that sample size, with 3,000 resamples and exact pooled RMSE from per-well sums of squares:

| comparison | full-696 delta | sd(delta) at n = 52 | sd at n = 200 |
|---|---:|---:|---:|
| prefix-centred vs chain | −0.135 | **0.346** | 0.172 |
| sequence vs chain | −0.653 | **0.549** | 0.283 |

| track | full-696 | 90% range at n = 52 |
|---|---:|---|
| flat baseline | 16.02 | [12.81, 19.86] |
| classical chain | 8.74 | [6.26, 12.20] |
| sequence fusion | 8.08 | **[5.84, 11.22]** |

Our own 8.08 model has a 90% public-board range that reaches 5.84. A leaderboard is a maximum order statistic over thousands of teams, so sub-5 public scores were expected from sampling luck alone. That is exactly what the final board showed. Never price a candidate off a public-board delta smaller than about 0.7 ft, and never design an experiment whose readout needs board precision better than about 1 ft.

We got this wrong once in the other direction, and it is worth recording. A top-5 public competitor reported a cross-validation of about 5 ft. CV close to LB is exactly the credential that a sampling-luck explanation cannot produce, so we concluded that the sub-5 band was real and that we were about 2.2 ft behind. On the final board that team scored 6.600. We now think the honest reading is that their number was real and ours was real, and that both were measured on samples that could not support the comparison we were making.

---

## 7. Lessons on measurement

Four classes of error nearly cost us more than any modelling decision.

**1. Small-sample screens reverse, in both directions.**

| Screen | Small-sample reading | Full 696 wells |
|---|---|---|
| Rate-grid decorrelation | +0.403 error correlation (60 wells) | +0.602 |
| Rate-grid blend value | −0.23 (in-sample) | −0.088 |
| Stronger GR emission scale | large gain (60 wells) | worse; edge pinning 4 → 13 wells |
| Hedged posterior at $T = 30$ | 8.39 against 8.99 base (24 wells) | reverses completely |
| Learned-emission read-out | partial $r = +0.403$, p = 0.027 (30 wells) | +0.020, p = 0.59 |
| Shortlist coverage | top-1% oracle 4.80 (60 wells) | 5.35; the loss generalised, the coverage did not |

Two 60-well screens reversed completely at 696 wells on a single day. If a decision needs a number, pay for the full cohort.

**2. Stochastic screens need a replication budget from day one.** One 80-well, 8-seed screen moved 0.54 ft when we changed only the random seed base. That is larger than every effect we were chasing, and the tail metric moved the other way. We re-ran it as 696 wells by 3 seed bases, paired, with the baseline re-run inside the same loop rather than quoted from memory. The spread fell to 0.093 ft, and 0.2 ft effects became resolvable. Budgeting replication in is cheaper than believing a 0.2 ft result and building on it.

**3. Oracles are not headroom.** An oracle that picks the best of $K$ noisy candidates per well is biased low by construction. Our per-well selection oracle over 9 realisations reads 0.846, where the best achievable estimator reads 0.309. Separately, we used a "required correlation" ladder for two rounds to retire live routes as ineligible. It turned out to be a monotone reparameterisation of RMSE. "Correlation 0.993" and "RMSE 4.68" are the same sentence, and a predictor accurate to 4.7 ft has that correlation automatically, without identifying anything. Use oracles to size an effect you measured. Never use them as evidence of what is achievable.

**4. Only an error measurement closes a direction.** Early on, a heavy pre-registration and review process closed 20 research directions. An audit found that 17 of the 20 closures were void. They closed directions at cheap identifiability gates, and they had spent zero RMSE on them. Two of the three closures on GR alignment, which is the family that eventually carried the entire solution, were of that kind. The repair was one rule, enforced in code: a preliminary gate may lower the priority of a direction, but only a measured error may terminate it, and every negative result must state the scope it bounds ("this estimator", not "this family").

---

## 8. Limitations, stated plainly

- **The headline CV number is not a generalisation estimate.** 7.5748 is a five-fold number with selection pressure on it, and §6.3 measures that pressure at roughly 0.6 ft on a comparable object. Quote 7.855 (private) for what we actually achieved.
- **One field, one cohort.** All 773 wells come from a single area of about 409 mi², with one stratigraphic column. Nothing here establishes transfer to another basin, tool suite or logging convention. The dip-field and formation-label closures in particular are properties of this well spacing and these formation thicknesses.
- **The tail is under-modelled.** 50 of 696 wells carry about 53% of the squared error, and on those wells we are worse than the flat baseline. Every detector we built ranks them at $|\rho| \le 0.18$. They are a difficulty tail, not a confidence tail.
- **An implementation detail bounds the rate-grid result.** We reached the coupled optimum at (0.0625 ft, 0.021875 ft) by refining a grid whose transition spread is tied to its cell size. A process model that decouples them may have a different optimum.
- **Compute.** The chain is about 99% sequential Monte-Carlo, at roughly 1.4 ms per row per 32 seeds. That is fine for offline interpretation and too slow for real-time steering. The exact grid smoother is deterministic and parallel, and it is the better basis for a live system.
- **The gap to the winner is an estimation gap, not a channel gap**, as far as we can tell. Our best model is 7.86 on the hidden set, the winner is 5.64, and the representational cap of our own candidate path family, with perfect per-well selection, is 4.22. For the median well the GR channel already ranks the true path in the top 0.5% of about 130,000 candidates. The distance between those numbers is still open, and we do not know what the winning teams did.

---

## 9. What we would tell you to do

Five things produced almost all of the movement. Four of them are not modelling.

1. **Fix the observation model, not the search.** Score by level, not by correlation. Use the landing section of the well as the reference. Keep the dip you measured instead of decaying it to zero. Each of these is a statement about physics, and each was worth more than any architecture change.
2. **Use all the evidence you already computed.** Backward smoothing over the particle cloud the filter had already produced was worth −0.31 to −0.43 ft, repeatedly, at zero additional parameters.
3. **Screen components by added information, never by standalone accuracy.** The best standalone track we ever measured added nothing. The worst added the most. When errors are common-mode this is the rule rather than a curiosity: for an ensemble of equal-variance estimators, the gain over one member is governed by $(1+\rho)/n$, and a high $\rho$ makes $n$ almost irrelevant.
4. **Measure the resolution of your own state space.** A grid cell size was worth −0.42 ft, more than any model we built.
5. **Diagnose before you model.** Three days of oracle ladders and correlation probes explained 15 previous failures, correctly predicted the sign and the magnitude of two later wins, and killed four proposals before we wrote them.

And two rules for the road:

> **State the scope a number bounds, and demand the control that separates it from its confound.** Every large gain in this project arrived immediately after we reopened a closure that was wrong.

> **Keep one holdout you are not allowed to look at.** Ours cost 77 wells of training data, which is about 10%, and it caught a 0.58 ft false positive that every fold-honest test we had said was real. On a leaderboard where the median team moved 1.36 ft between the public and private sets, that is the cheapest insurance available.

---

## 10. Appendix: the components, in enough detail to rebuild

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21287471%2F1a8527abe6ca4e9922518ab7f73f7492%2Fsolution.png?generation=1785983187424642&alt=media)

**The chain, end to end.** Per well: (a) a GR dynamic-programming decoder over a ±40 ft TVT lattice, level-scored, anchored at the Prediction Start; (b) a particle filter with a state of (TVT, dip rate), 32 seeds, likelihood-weighted, run against the own-prefix hybrid reference with a prefix-centred rate process; (c) a forward-backward smoothing pass over the particle cloud of (b); (d) an exact grid forward-backward smoother over the same state at 1/8 and 1/16 ft position cells, edge-guarded; (e) five fold-specific pointer transformers that take (a) to (c) as prior channels; (f) a convex per-distance-bin fusion of (d) and (e); (g) one scalar of secant re-dispersion. Every fitted quantity in (f) and (g) is a scalar or a convex weight, fitted on four folds and evaluated on the fifth.

**Rate-grid smoother: the state and the transition.** The state is $(\mathrm{TVT}, r)$ with $r = d(\mathrm{TVT}+Z)/d\mathrm{MD}$. The rate transition is a discretised Ornstein–Uhlenbeck kernel, tri-diagonal, applied as three vector operations:

```python
variance_cells = (sigma * np.sqrt(elapsed) / cell) ** 2
mean_cells     = ((momentum ** elapsed - 1.0) * rates) / cell
p_up   = np.maximum(0.5 * (variance_cells + mean_cells), 1e-12)
p_down = np.maximum(0.5 * (variance_cells - mean_cells), 1e-12)
diag   = 1.0 - p_up - p_down
diag[-1] += p_up[-1]      # the top rate cannot step up
diag[0]  += p_down[0]     # the bottom rate cannot step down
```

The position transition is a shift, not a gather: `source = destination − offset`. Each rate has five taps, but they overlap heavily across rates, so the number of distinct offsets is 6 to 9 in practice, rather than `5 * n_rate`:

```python
spread     = max(sigma, 0.35 * step)          # <- the coupling discussed in §3.7
mean_shift = rates * dm - dz
centre     = np.floor(mean_shift / step + 0.5).astype(np.int64)
offsets    = centre[:, None] + np.arange(-2, 3)[None, :]
weight     = np.exp(-0.5 * ((offsets * step - mean_shift[:, None]) / spread) ** 2)
weight    /= weight.sum(axis=1, keepdims=True)
```

Recognising the shift structure was worth about 7 times in runtime, with no change to the model. The old version materialised an `(n_rate, 5, n_pos)` index array and ran `take_along_axis` plus `bincount`, and `bincount` alone was 36% of the runtime. On a competition with a 9-hour scoring limit, that difference decides whether the model ships.

**The edge guard** (mandatory, label-free):

```python
# the smoother models a +-100 ft band around the last known position, so any
# prediction leaving +-150 ft has by construction pinned to the grid edge
pinned = np.abs(pred).max() > 150.0
if pinned:
    pred = chain_prediction            # fires on 4 of 696 wells; they carry 99.5%
                                       # of this track's raw squared error
```

**Constants worth knowing.** Particle-filter momentum $\beta = 0.998$ per row. Process noise: position 0.005, rate 0.002. Resample jitter (0.1, 0.001) at a 0.5 threshold. 32 seeds, where the ensemble saturates. Reference grid step 0.5 ft. Decoder lattice ±40 ft at 1 ft, window 2,500 ft, stride 500 ft. Rate grid: 21 rate states, position cell 0.0625 ft, transition spread 0.021875 ft, ±100 ft position band. Re-dispersion $k = 1.15$.

---

## 11. Credit and provenance

Two components in the chain above are not original to us, and the post would be dishonest without saying so plainly:

- **The particle filter core.** We ported `run_particle_filter` and its likelihood-weighted seed ensemble from the public notebook lineage of this competition (Amged Alfaqih → `rogii-lb7295-public-rebuild` → Yusuke Togashi → hjyact; the clearest write-up is romanrozen's `rogii-geology-aware-ensembling`). Publicly shared competition notebooks carry an OSI-approved licence under the competition rules. Ours on top of it: the forward-backward smoothing pass, the own-prefix hybrid emission, the prefix-centred rate process, and the measurement that any of them help. We deliberately did not port the `tvt_from_contacts` path or the guarded-overlap override, because they read marker and geology columns that exist only in `train/`.
- **The exact grid smoother.** The public notebook `amerhu/rogii-wellbore-geology-exact-hmm-smoother` prompted the mechanism and its initial hyperparameter scale. Our implementation is independent (normalised probability tensors, vectorised gather and scatter recursions), and the resolution ladder in §3.7, which is the actual −0.42 ft, is ours.
- **The own-prefix reference idea** comes from the task briefing of the data providers (slide 9). We have not seen it used in a pipeline. It was the largest single lever we found.

The public frontier is worth reading and worth porting as a measurement. We ported the strongest public tabular engine faithfully. It scored 10.18 on our cohort, the best standalone track we ever held, and it added −0.01 to our blend. That number, not its accuracy, is what told us our own pool already spanned it.

---

*We share this record because negative results with mechanisms are rare and valuable. If you work on hidden-path estimation, on geosteering, or on any alignment problem with a common-mode residual, two of these cost almost nothing and will tell you a great deal: the random-walk test in §4.2, which will tell you which of your planned experiments are already dead; and the untouched holdout in §6.2, which will tell you whether your cross-validation still means what it says.*
