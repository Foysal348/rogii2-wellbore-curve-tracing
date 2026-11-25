# rogii-ultra — a physics-first, leakage-audited

Authors: stefanoclss | votes 1 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733256

Thanks to ROGII and Kaggle for a genuinely unusual competition — a geosteering problem
dressed as a time-series alignment task, with almost no tabular signal and a lot of
physics. This write-up documents `rogii-ultra`: not a single clever model, but a
**modular pipeline mined by an AI coding agent from ~1,210 public notebooks** and then
hardened into two Kaggle kernels (`train.ipynb` → `infer.ipynb`) that are reproducible
by construction and audited for leakage at every stage.

I'll follow the same arc the best write-ups here use: what the problem actually is, where
the accuracy comes from, and — candidly — where the honest CV sits versus what the
leaderboard rewards. Most of the implementation was written with a coding agent against a
registry-based skeleton; the repository has far more (mostly inactive) machinery than this
document covers, so treat this as the map, not the territory.

> **TL;DR.** The honest, leakage-free CV is **9.27 ± 0.46 ft RMSE** (GroupKFold-by-well).
> The single biggest *learnable* lever is a **particle-filter physics candidate** blended
> into the stack (−1.46 ft). Every post-processing lever is admitted only through a
> **paired well-bootstrap noise-floor gate**. And because the competition **reuses whole
> wells**, a guarded, inference-only **overlap-recovery** step recovers the exact TVT for
> any test well that is physically a train well, and is a strict no-op otherwise.

---

## 1 · The task

Each well gives you a **horizontal-well log** and a **typewell** — a nearby vertical
reference log of `GR` vs true vertical thickness `TVT`, with formation tops. The horizontal
well has a **visible prefix** near the heel where `TVT` is known, and an **evaluation zone**
where it is hidden. You predict `TVT` (the stratigraphic position of the bit) across the
eval zone; the metric is pooled RMSE on TVT.

A subtlety worth stating up front, because it shapes the whole feature design: a **test
well contains only `MD, X, Y, Z, GR, TVT_input`**. The six formation-surface picks and the
`TVT` truth exist **only in training** — at inference you have the trajectory (fully known,
including in the eval zone) and the gamma ray, and nothing else geological. So the formation
surfaces are not an input you can lean on; they are something the pipeline must **reconstruct
spatially from neighbouring wells** (§5).

![The task](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6213473%2Fbbde88828c02d9c14f71ea85208c57ad%2Ffig1_task.png?generation=1786007742265866&alt=media)

The only *geological log* that continues into the eval zone is `GR` (panel 1) — the
trajectory is known throughout, but it does not by itself tell you the stratigraphic
position. The target `TVT` (panel 2) is anchored at the last known value, so throughout the
pipeline we predict the **residual** `TVT − last_known_tvt`, never the absolute depth.
Panel 3 shows the known well path together with the six formation surfaces (present here
because this is a train well; at inference they are imputed) — the geometry that drives a
family of spatial features.

Numbers for orientation: **773 train wells** and ~**3.78 M** eval rows. The well shown above
has 1,442 known rows and 3,836 to predict.

---

## 2 · Reproducible by construction: the train → infer contract

The single most important engineering decision is that training and inference are **two
separate kernels that share exactly one thing** — a fingerprinted artifact bundle.

![Architecture](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6213473%2F9e94d1cae469f3d46297ab1c2ec2ff0e%2Ffig7_architecture.png?generation=1786007816286993&alt=media)

`train.ipynb` does all validation and fitting and **never touches the test set**. It
writes the base models, the meta-ensemble, the exact 374-column feature order, the fitted
spatial imputers, the OOF-tuned blend weights and post-processing knobs, and a
`manifest.json` carrying the schema, seed, CV scheme and OOF RMSE. `infer.ipynb`
**trains nothing**: it loads the bundle, verifies every file against the manifest (and
*raises* on any mismatch), rebuilds test features with the *same code* and the *loaded*
transforms, predicts, and writes a strictly-audited `submission.csv`.

The payoff is that you can never submit an untrained, mismatched, or drifted model by
accident, and *same bundle + same data → byte-identical submission*. This is the discipline
the 7th-place "agent is all you need" write-up
warns about — agents love to quietly blend in a foreign bundle with a different CV split —
made structurally impossible.

---

## 3 · The pipeline

Under the two kernels is one registry-based pipeline of twelve stages. Features and
post-processing steps are **named, registered callables**, so a step found in another
notebook is merged with a one-line "add-if-missing" gate and slots into dependency /
execution order automatically.

![Pipeline](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6213473%2F627baf5145b5e23ddd0caa374fdb2277%2Ffig8_pipeline.png?generation=1786007835843475&alt=media)

The shape is: **physics candidates + spatial priors → 374 features → GBM stack →
hill-climbed linear meta-ensemble → a CV-gated decision layer → strict submission**, with
the deliberate, inference-only overlap-recovery insert at the very end.

---

## 4 · Physics candidates — the particle filter

The heart of the solution is the same thing the top physics-oriented teams here relied on:
a **particle filter that tracks TVT by matching the horizontal GR against the typewell's
GR-vs-TVT log**. The pipeline runs several — an ANCC-anchored PF (state = absolute
position + rate), a Z-anchored PF (state = absolute TVT + velocity), and a **128-seed
likelihood-weighted ensemble** tempered at multiple scales — plus beam search and
multi-scale normalised cross-correlation as cheaper cousins.

Here is a real ensemble (40 seeds, 400 particles) run on a real well, using only its
visible prefix, scored against the truth:

![Particle filter](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6213473%2F44a8c72531fc43b70487761a09078a4d%2Ffig2_pf_track.png?generation=1786007756857748&alt=media)

One physics track — **no ML** — lands at **4.10 ft** vs **7.45 ft** for holding the last
known TVT. But look at the middle of the eval zone: the truth climbs ~10 ft while the
filter, having locked onto a datum, stays put. That is the defining difficulty of this
competition, and it is worth making explicit:

![Ambiguity](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6213473%2Fe8e8661a222ba68a8e22d70af9cfb862%2Ffig3_ambiguity.png?generation=1786007789048784&alt=media)

The typewell (left) is a repeating stratigraphic column. When you slide the horizontal GR
rigidly in TVT and score the GR match (right), the likelihood is **multi-modal** — and on
this well the **global optimum is a wrong datum ~40 ft off the truth**. A per-row model
cannot resolve this: the same GR pattern fits several depths, so "is this segment the
upper repeat or the lower one?" is close to a coin flip from GR alone. A coherent PF
*track* can carry context across the segment and usually picks right — but when it commits
to the wrong branch, it commits confidently. Everything downstream is, in effect, an
attempt to hedge that branch choice.

Two implementation points that matter:

- **Determinism.** An unseeded PF returns a different track every run — the ~0.03 ft
  "noise floor" that makes CV↔LB tracking dishonest. Every kernel is seeded with a stable
  per-well seed (`crc32` of the well id), so the whole feature matrix and every submission
  are byte-reproducible.
- **Branch statistics.** The lik-PF ensemble also emits a leakage-free **bimodality
  detector** — a weighted two-cluster split of the per-seed eval levels — which the
  post-processing hedge later reads to decide *where* the well is genuinely two-valued.

---

## 5 · Features

The per-well builder emits **374 columns**, grouped roughly as:

| family | examples | ≈ count |
|---|---|---|
| **PF / beam / NCC tracks** | `pf_ancc`, `pf_z`, 7 beam configs, multi-scale NCC + scores, cross-track agreement | ~50 |
| **Formation-plane spatial** | `FormationPlaneKNN` imputes all 6 surfaces at the eval `X,Y`; per-well offsets (full/early/mid/late/WLS); dense-ANCC imputer | ~80 |
| **GR shape & offset ladders** | rolling mean/std (5–101), lags/leads, `d1`/`d2`, envelope/energy, and GR residuals vs the typewell at ±offset **TVT ladders** (`tda/tdbc/tdsc/tdpf`) | ~90 |
| **Geometry & calibration** | `dx,dy,dz,dxy`, `dz/dMD`, `md_since`, robust slopes (vs MD, vs Z), affine `a,b`, prefix RMSE | ~30 |
| **tsfresh** | 159 embedded multi-scale series features | 159 |
| **registry GR** | robust GR z-anomaly, EWMs, soft GR-likelihood match | ~14 |

Two features deserve emphasis because they are where leakage usually sneaks in, and here
it is deliberately closed:

- **Spatial imputers are fit once on train, self-excluded, and reused verbatim.** Because
  the formation surfaces are absent from test wells (§1), `FormationPlaneKNN` /
  `DenseANCCImputer` learn the geological surface field from *neighbouring train* wells and
  predict all six surfaces at the query well's `(X,Y)`. They are fit on train wells only,
  **exclude the query well's own id in every KNN search** (`self_wid`), and are saved into
  the bundle so inference applies the *identical* fitted objects — never refit on test.
  Self-exclusion is applied even at inference, which is what makes a reused well not
  silently borrow its own train copy (a self-leak).
- **A neighbour-density trust gate.** Distance to the k-th nearest *other* well and counts
  within 150/300/600 ft — the same statistics the top write-ups use to decide when the
  XY-neighbour signal is trustworthy.

---

## 6 · The model stack

**LightGBM ×3 + CatBoost ×2**, each trained as a 5-fold **GroupKFold-by-well** OOF with
early stopping. There is **no full-data refit**: the deployable base model is the
`FoldAverager` — the mean of its five early-stopped fold models — which is exactly what
produced the OOF predictions, so the column the meta-learner sees at inference is
consistent with the column it was fit on.

The meta-learner is not a single Ridge but a **hill-climbed blend of every linear learner**
(ridge/lasso/enet at several strengths, OLS, non-negative OLS, Huber, Bayesian ridge),
with blend weights tuned on the learners' *own* OOF predictions and a guard that never
lets the blend lose to the best single learner. On this run it chose **non-neg-OLS 0.41 +
Huber 0.59**.

Raw meta OOF residual RMSE: **10.85 ft**. That is the honest starting point — and, as the
next section shows, it is humbling.

---

## 7 · Leakage-safe CV and the noise-floor gate

This is where `rogii-ultra` differs most from a typical stack, and it is directly inspired
by the "measure your noise floor before believing a lever" school of thought that runs
through the top write-ups.

**The ruler first.** GroupKFold-by-well, every well validated exactly once, with hard
self-checks that *raise* (not warn) if any well straddles folds or any id/target column
leaks into the feature matrix. The competition metric is a pooled row-wise RMSE, but the
**wells are the independent sampling unit** and the error is heavy-tailed — so the honest
uncertainty of the score comes from bootstrapping whole *wells*.

**A diagnostic harness that bounds what is recoverable.** Before trusting any lever, the
notebook prints an **oracle ceiling** — the pooled RMSE of the simplest shapes fit to the
*true* eval tail — and asserts the score cannot fall below it:

![RMSE ladder](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6213473%2F2045ce86f1920fb918323dbef0fe62f6%2Ffig5_rmse_ladder.png?generation=1786007798124167&alt=media)

Read this honestly. The shipped leakage-free OOF (**9.27 ft**) sits *just below* the
per-well **constant-offset** oracle (9.03) and well above the per-well **line** (6.70) and
**deg-6 smooth** (3.05) oracles. In plain terms: **GR-per-row barely resolves the datum
branch** — the ML is capturing little beyond "hold the anchor with a small correction,"
which is exactly the plateau the 6th-place write-up describes ("per-row regression is the
wrong frame for a whole-segment two-way choice"). The 3.05 ft smooth-oracle is a **hard
floor**, and the pipeline turns "OOF below the smooth oracle" into a **leak tripwire** that
halts training before any artifact is saved. (This run: OOF 9.27, headroom 6.22 ft above
the floor — passes. Worst 10% of wells carry 39% of the smooth-oracle error — the bimodal
tail.)

**Every lever must clear the noise floor.** The decision layer tunes the blend and the
whole post-processing chain on OOF, but a lever is *banked only if a paired well-bootstrap
says it beats the current chain in ≥ 85% of 1,000 resamples* — not merely by a
point-estimate hair.

![Decision gate](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6213473%2F5666b397719fcb9e232592ecb741404f%2Ffig6_decision_gate.png?generation=1786007806196110&alt=media)

The gate is exactly what you want: it **accepts** the physics blend (+1.46 ft, P=1.00) and
the IRLS projection (+0.12, P=1.00), grudgingly accepts two sub-hundredth-ft smoothers that
are nonetheless robust (savgol P=1.00, warm-up P=0.99), and **rejects** four levers whose
OOF "gains" are within noise — residual-shrinkage α (P=0.84), the PF branch hedge (P=0.72),
prefix-reselect and delta-clip (P=0.00). Those four would each have nudged the point-estimate
OOF down and then died on a private split; the gate is what stops you banking them.

The blend it accepts is **`stack` 0.51 + `lik-PF` 0.49** (with a whisper of linear
extrapolation) — i.e. the physics particle-filter candidate is weighted almost as heavily
as the entire GBM stack. That is the whole story of the learnable half of this problem:
the value is in the coherent physics track, not in the tabular model.

**Result:** 10.85 → **9.27 ± 0.46 ft**, and it is honest.

---

## 8 · The post-processing chain

Applied in a fixed order at inference, each reading an OOF-tuned knob from the bundle (a
step whose training verdict was "off" is a strict no-op):

`warmup_blend (10)` → `clip_delta (15)` → `savgol_smooth (20)` → `robust_projection (30)`
→ `visible_prefix_reselect (35)` → `pf_branch_hedge (45)` → `overlap_tvt_override (55)`

The warm-up ramp damps the residual for the first feet past the anchor (so the prediction
hugs the last known TVT and only diverges gradually); the IRLS projection robustly
straightens each well's predicted trajectory with a low-order anchored polynomial; the
branch hedge nudges *genuinely bimodal* wells toward the midpoint of their two PF branches,
bounded to ±2 ft. All read only the visible prefix, the physics tracks, and geometry —
never the hidden TVT — and all are CV-gated as above.

---

## 9 · Overlap recovery — the lever that actually moves the test score

Here is the competition's structural quirk, and the pipeline's most consequential
(deliberate) lever: **the competition reuses whole physical wells.** A test well can be the
*same well* as a train well, whose full `TVT` is known and can be interpolated straight onto
the test well's MD grid — so for such a well the eval-zone answer is recoverable exactly.

![Overlap recovery](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6213473%2F08d0f4b7b4c5c3d44b6cfaf537e0add6%2Ffig4_overlap.png?generation=1786007774166190&alt=media)

What makes this safe rather than reckless is the **per-well prefix self-validation guard**:
the recovered TVT is applied **only where it reproduces the test well's *known* prefix to
≤ 1 ft over ≥ 50 rows**. A genuine overlap matches to ~0 ft and is recovered; an
id-collision, a same-pad-different-lateral decoy, or a genuinely-unseen private well fails
the guard and the CV prediction is kept **unchanged**. There is a second match path by
coordinate `(X,Y,Z)` to catch a same well logged under a *different* id, gated by the same
prefix check. And a hard guard refuses to run when source and target splits are equal, so
it can never "recover" a well from itself.

Crucially, this is **inference-only and is deliberately absent from the OOF RMSE** — its
safety is the prefix guard, not cross-validation, and scoring it on OOF would falsely
perfect the number. So `train.ipynb` keeps reporting the honest 9.27 ft while `infer.ipynb`
prints a per-well recovery report. This is the lever that takes ML-only (~9–10) to ~exact
on reused wells; how much it helps the *private* score depends entirely on how many private
wells are genuine overlaps.

