# 557th Place Solution Writeup

Authors: Naveen Venu Bagadi | votes 1 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733716


| | score | rank |
|---|---:|---:|
| **Final (private)** | **9.030** | **557 / 6125** |
| Public | 6.269 | 196 / 6125 |

Thanks to ROGII and Kaggle for a genuinely unusual problem — one where the target turns out
to be an exact algebraic identity, and where all the difficulty collapses onto predicting a
single geological surface.

---

## 1. Summary

I built two independent solutions and submitted from both.

**A. A from-scratch pipeline** — a particle filter over the ANCC formation surface, a
typewell-GR likelihood decoder, a spatial-neighbour surface projection, and a
gradient-boosted delta model, combined with a warm-up ramp. Best private **8.978**.

**B. A fork of the public frontier**, ablated one flag at a time to find out what actually
drove it, then extended with a public full-well residual ensemble. Best private **9.030**.

The most transferable technical piece is in section 6: the public residual ensemble ships
per-fold calibration metadata that is easy to misread, and I built a fold-safe instrument
that recovers its true joint optimum. The instrument reproduces the publisher's own
`GroupKFold` so every well is scored only by the checkpoint that held it out.

---

## 2. Problem framing: the target is an identity, not a regression target

Before modelling anything I tried to work out what `TVT` actually is. It is:

```
TVT = -Z + ANCC + b        (a = 1, b constant per well)
```

and because predictions are anchored at the last known row,

```
target = TVT - TVT_anchor = -(Z - Z_anchor) + (ANCC - ANCC_anchor) = -dZ + dANCC
```

Verified to **0.05 ft max error across all 773 training wells**. The per-well datum `b`
cancels identically, so it never needs estimating.

Two consequences that shaped everything after:

1. `ANCC` in the training files is the **true formation elevation sampled at every row**,
   not a modelled surface, and `Z` is known exactly along the lateral. So the task is
   precisely: *predict the ANCC surface along an unseen horizontal well.* All uncertainty
   lives in one geological surface, and any model that doesn't respect that is spending
   capacity on nothing.
2. The basin is identifiable — South Texas **Eagle Ford** (ANCC = Anacacho, ASTNU/L = Austin
   Chalk, EGFDU/L = Eagle Ford, BUDA = Buda), coordinates in Texas State Plane South Central
   (ft), field ≈ 887 sq mi at 0.9 wells/sq mi. This let me sanity-check candidate mechanisms
   against real structural geology — fault throw scales, dip rates — instead of guessing.

---

## 3. Validation setup

Deterministic SHA-1 well folds, so any script anywhere agrees on the split:

```python
fold_of(w) = int(hashlib.sha1(w.encode()).hexdigest(), 16) % 5
```

- **fold 0 = locked** (151 wells / 723,393 rows) — spent exactly once, on the final blend
  weights, then never touched.
- **folds 1–4 = development** (622 wells / 3,060,596 rows) — all nested CV.

Every promotion was gated on criteria written down *before* the run, including tail-risk
gates (max per-well worsening, p99 worsening), not just pooled RMSE. Measured LightGBM
nondeterminism noise floor: **0.040 pooled RMSE**; anything smaller was treated as noise.

---

## 4. Solution A — from-scratch pipeline

Four estimators of the ANCC surface, combined anchor-relative.

**`pf_ancc` / `pf_z` — particle filter over the surface.** Sequential Monte Carlo along MD,
propagating dip and dip-rate, resampling against the typewell.

**`likpf_scale_5` — typewell-GR likelihood decoder.** A 128-seed particle filter whose
observation model scores the horizontal GR against the typewell GR log resampled at
candidate TVT. This is the component that extracts the actual log-correlation signal.

**`sp45` — spatial-neighbour projection.** The ANCC surface projected from nearby laterals,
which is strong where well density is high.

**`model_delta` — gradient-boosted delta model.** LightGBM over ~196 engineered features
(geometry, GR at several smoothing scales, formation references, PF-derived features,
spatial context) predicting the per-row delta.

These are combined with a **warm-up ramp** so the model contribution fades in as evidence
accumulates past the anchor:

```python
warm = 1.0 - exp(-md_since / 120.0)
self_delta = 0.5615 * warm * model_delta  +  0.0296 * warm * pf_delta  +  0.40 * lik_delta
pred = last_known_tvt + self_delta
```

then blended with the spatial projection **anchor-relative**:

```python
pred = anchor + w1 * (sp45_projected - anchor) + w2 * (self - anchor)
```

**Anchor-relative is not optional.** Absolute-space and anchor-relative blends coincide only
when weights sum to 1. I nearly shipped an absolute blend whose weights summed to 1.10,
which rescales the whole ~12,000 ft TVT magnitude and would have scored ~1,200 RMSE. None of
my ID / shape / duplicate / finite audits caught it — only eyeballing the prediction *range*
did. There is now a `|tvt - anchor| > 400 ft → raise` guard.

Track A history (both scores):

| date | public | private | recipe |
|---|---:|---:|---|
| Jul 23 | 8.569 | 9.072 | pipeline v1 |
| **Jul 24** | 8.460 | **8.978** | pipeline v2 — **my best private score of the competition** |
| Jul 28 | 8.395 | 8.988 | promoted blend `0.55*sp45 + 0.45*self` |
| Jul 30 | 8.055 | 9.770 | `self` component alone |
| Jul 30 | 8.034 | 9.194 | reweighted `0.25*sp45 + 0.85*self` |

The last two rows are discussed in section 9 — they improved public and hurt private.

---

## 5. Solution B — ablating the public frontier

The public frontier was **6.213** (`leonidzaporozhets/new-strategy-score-6-213`), not the
~7.1–7.3 a casual search suggests.

> **Gotcha:** `kaggle kernels list --sort-by scoreDescending` does **not** return the top
> scorers. I had to enumerate all ~1,110 (later 1,513) kernels across several sort orders to
> find the real frontier. The sub-7 kernels are one lineage; several are byte-identical.

Rather than fork it blind, I changed one flag at a time and measured each on the hidden set:

| run | override | contact lookups | residual net | public | private |
|---|---|---|---|---:|---:|
| public `new-strategy-score-6-213` | ON | ON | — | 6.213 | — |
| my fork, override OFF | OFF | ON | — | 6.564 | 9.525 |
| + contact candidates removed | OFF | OFF | — | 6.506 | 9.468 |
| + full-well residual, shipped weights | OFF | OFF | 0.60/0.30 | 6.412 | **9.030** |
| + my recalibrated residual | OFF | OFF | 0.341/0.286 | **6.269** | 9.098 |

Findings:

- **"Gold" is not a leak.** `RUN_VISIBLE_PREFIX_CALIBRATION` (env `ROGII_GOLD_PREFIX_CAL`)
  means *visible-prefix calibration*: generate ~148 candidate trajectories per well (PF over
  seeds × cut-fractions, surface variants, dense-ANCC variants) and select among them using
  the test well's **own provided `TVT_input` prefix**. That is legitimate input data.
- **The train-copy contact lookups contributed nothing.** Removing them *improved* the score
  by 0.058 public and 0.057 private. With them enabled they won the prefix competition
  outright at prefix RMSE ~0.006 — the signature of a lookup reproducing its own input — but
  the profile's gates rejected them anyway.
- **The guarded overlap override was worth ~0.351 public**, not the ~3 ft a naive leak model
  predicts. The public frontier is mostly honest method.
- So ~**1.5 ft of purely honest method** separated my clean pipeline from the public base,
  and it is visible-prefix calibration. Solution A only ever did a weak form of this —
  fitting a *datum* on prefix windows — and never generated a candidate population to select
  whole trajectories from. That is the single biggest thing I'd build next.

---

## 6. Recalibrating the public full-well residual ensemble

`lifuqing123/rogii-fullwell-residual-models-v1` ships a two-head residual model applied on
top of any base path:

- a **heatmap head** — a 2-D conv U-Net with a dilated context stack over a
  (97 residual states × 576 MD columns) volume, `RESIDUAL_RADIUS = 48`, decoded as a
  softmax-weighted expectation at temperature 2.0;
- a **coefficient head** — same encoder, emitting 2 coefficients over a fixed basis
  (linear + parabolic in normalised position);
- applied as `move = 0.60 * heatmap + 0.30 * coefficient`.

The checkpoints also ship their own grouped-CV metadata. Per-fold **solo** optima:

| fold | heatmap selector | heatmap α | coeff α |
|---:|---|---:|---:|
| 0 | soft_1.50_raw | 0.650 | 0.566 |
| 1 | soft_2.00_raw | 0.875 | 0.801 |
| 2 | soft_2.00_raw | 0.925 | 1.000 |
| 3 | hard_poly2 | 0.850 | 1.000 |
| 4 | soft_2.00_raw | 0.550 | 1.000 |

Read naively this says the shipped 0.90 total badly **under**-applies the correction — three
coefficient folds are pinned at the search cap. I nearly shipped a scaled-up version on that
basis. Instead I measured it.

**The instrument.** The publisher trained with
`GroupKFold(5).split(well_ids, groups=well_ids)` over `sorted(well_ids)`, no shuffle — fully
reproducible (155/155/155/154/154 over 773 wells). So each training well can be scored
**only** by the checkpoint of the fold that held it out. Base paths came from my own
pipeline's OOF (base RMSE 9.677), assembled exactly as inference assembles them: visible
prefix from `TVT_input`, evaluation zone from the model path. The model and sample-building
code were `exec`'d straight out of the submission generator, so the instrument measures
byte-identically what the submission computes. Ran on Modal, 5 containers × 16 CPU, 622
wells / 3,060,596 rows, a few minutes.

```
corr(heatmap, coeff)              +0.648    <- the two heads are NOT independent
corr(heatmap, -base_error)        +0.207
corr(coeff,   -base_error)        +0.193

base (no correction)               9.6768
shipped 0.60 / 0.30                9.4993     gain +0.178
nested joint optimum 0.341 / 0.286 9.4676     gain +0.209
nested + 5.5 ft magnitude clip     9.4592     gain +0.218
shipped direction scaled 1.2x      9.5876     WORSE, monotonically
```

**The solo α's do not add**, because both heads predict the same residual and correlate at
0.648. The shipped total of 0.90 sits *above* the joint optimum of 0.627 — the correction is
over-applied, the exact opposite of the naive read. Tail risk improved too: max per-well
worsening 12.183 → 9.372, p99 5.209 → 3.531. The magnitude clip was selected on **inner
folds only** (5.0 ft on three folds, 6.0 ft on two).

Worth **+0.143 public**. Worth **−0.068 private** — see section 9.

---

## 7. Final submissions

| | public | private |
|---|---:|---:|
| selected #1 — public base + shipped residual | 6.412 | **9.030** |
| selected #2 — public base + recalibrated residual | 6.269 | 9.098 |

Best achievable from my 11 scored submissions was 8.978. The two I selected differed in one
hyperparameter; two mechanistically different recipes would have been a real hedge.

---

## 8. What didn't work

All killed by measurement rather than intuition, which is the durable part of the log.

**Geological / structural**
- *Fault-aware transfer between laterals* — a `umean_8` control isolating robustness from
  distance weighting showed the entire "fault-aware" gain was just a robust mean.
- *Anisotropic along/cross-strike frame* with cross-strike linear fit — helped 41–49% of
  wells, i.e. a coin flip.
- *Slope / chase-gain transfer* — the per-well gain was unpredictable (corr −0.011 to +0.086
  against every candidate feature).
- *Coherent fault-mode manifolds, transductive graph smoothing, typewell atlas retrieval,
  steering inversion* — all null.

**Statistical**
- *Global gain recalibration* (k ≈ 1.13 on one model) — failed a stability gate: k is
  model-specific (0.67 vs 1.13 across models), so blind transfer loses 0.41.
- *Per-well adaptive residual weights* — **the most seductive trap I hit.** The oracle looked
  enormous (9.46 → 6.44), but twelve truth-free well-level features correlate with the
  per-well optimum at |r| ≤ 0.108, and a fold-safe ridge meta-model scored **worse** (9.609)
  than a single global fit. The per-well spread is noise the model cannot see.
- *Agreement gating and depth-dependent correction weights* — both worse than a global fit.

**Sequence models**
- *Exact second-order HMM* (TVT × dip-rate banded forward–backward). Signal real and
  repeatable — 4/4 folds, bootstrap p10 +0.238 — passing 11 of 12 preregistered gates, failing
  only the absolute RMSE ceiling (9.332 vs 9.25 against a 9.7085 anchor). Its preregistered
  fix — a nested risk-controlled blend jointly constraining correction weight and magnitude —
  also failed: clipping trades pooled RMSE for tail monotonically with no knee, and the only
  configuration clearing the ceiling was unclipped at a 16.6 ft single-well worsening.
- *Masked-suffix pretraining, CNN-MTP, TCN, teacher distillation* — none beat the PF+GBM stack.

**Is GR under-used?** A local-gradient bound suggests GR should locate TVT to ~4.4 ft/row,
which sounds like headroom. It's illusory: GR is **non-injective** over the visited range —
82.8% of the range sits within 1 noise-sd of a given GR value. A decisive residual test
(sweep a TVT offset, score by typewell-GR match over a local MD window, correlate the best
offset against the actual residual) found no recoverable signal. GR is exhausted by the
128-seed likelihood PF already in the pipeline. *(My first explanation for this — a "GR-flat
zone" — was wrong: the typewell GR gradient is 2.78 API/ft, ~30 API over the visited range.
Steep, but non-injective.)*

**Other public artifacts** — `dmitriigluzdov/rogii-v9-tuned-jump-row-residual-model` needs 57
features (`bank_*`, `jump_vs_anchor`, `cons_vs_anchor`) internal to its author's pipeline and
not reconstructable from competition data; `faustliu/rogii-e254-direct-residual-expert` ships
opaque `component_*.txt` members with no inference code.

---

## 9. What didn't transfer: public vs private

Chronological, all 11 scored submissions:

| date | public | private |
|---|---:|---:|
| Jul 12 | 14.216 | 11.588 |
| Jul 21 | 10.065 | 9.589 |
| Jul 23 | 8.569 | 9.072 |
| **Jul 24** | 8.460 | **8.978** |
| Jul 28 | 8.395 | 8.988 |
| Jul 30 | 8.055 | 9.770 |
| Jul 30 | 8.034 | 9.194 |
| Jul 30 | 6.564 | 9.525 |
| Jul 31 | 6.506 | 9.468 |
| Aug 1 | 6.412 | **9.030** |
| Aug 5 | **6.269** | 9.098 |

Across the 9 real contenders: **Spearman −0.317, Pearson −0.211.** A **2.30 ft public spread
compressed to 0.79 ft private.** My private best came on **July 24**, twelve days before the
deadline; over the following twelve days public improved 2.19 ft while private degraded 0.12.

In leaderboard terms that cost **196th public → 557th private**, a 361-place drop. Note what
that implies: the teams around me on the public board did *not* all fall the same way, so
this was not purely a field-wide shift — a meaningful part of it was self-inflicted.
Selecting my July 24 submission (8.978) over the two I chose would have been worth 0.052 ft.

Two changes that validated on held-out folds *and* on the public LB, and hurt privately:

1. **Decomposing an ensemble into its strongest component.** The promoted blend scored 8.4131
   on my locked fold; `self_fleongg` alone scored **8.1233**, which looked like a textbook
   gate failure — the gate had compared the blend against a baseline, never against its best
   ingredient. Public agreed: 8.395 → 8.055. **Private: 8.988 → 9.770.** The blend was doing
   real variance reduction that a single 151-well fold cannot price. A component beating its
   blend on *one* held-out fold is evidence about that fold, not grounds to discard the
   ensemble.
2. **Recalibrating the residual correction** (section 6). Instrument said +0.040, public said
   +0.143, private said **−0.068**. I flagged the 7× gap between instrument and LB explicitly
   — and then resolved it in the leaderboard's favour. The instrument was right that the
   effect was tiny; it still got the sign wrong, because pooled RMSE under one resampling
   scheme doesn't measure robustness under a different partition of wells.

Conversely, the one thing that clearly **did** transfer was the residual ensemble at its
**shipped, untouched** weights: 9.468 → 9.030 private, a −0.438 gain, the largest real
improvement in the whole log.

---

## 10. What I'd do differently

1. **Build the visible-prefix candidate-and-select machinery.** It is worth ~1.5 ft of honest
   method and my own pipeline never had it.
2. **Distrust simplification wins.** Both of my biggest regressions came from *removing*
   something — dropping a blend for its strongest component, and shrinking a correction toward
   its measured optimum. Ensembling and over-application buy robustness that a single fold
   can't see. "The simpler thing validates better" should raise the evidence bar, not lower it.
3. **Require multi-fold agreement before touching a shipped recipe**, not one locked fold —
   however clean that fold is.
4. **Select final submissions for decorrelation, not public rank.**

---

Thanks to the organisers, and to the notebook authors whose work I ablated — the ladder in
section 5 was only possible because their code was readable and their flags cleanly separated.