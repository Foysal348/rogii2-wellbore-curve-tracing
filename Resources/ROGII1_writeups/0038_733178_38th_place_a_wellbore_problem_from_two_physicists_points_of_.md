# 38th place — a wellbore problem from two physicists' points of view

Authors: Bingzheng Han, zl642 | votes 5 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733178

**Private 6.842 · Public 7.104 · Final rank 38**

Most strong solutions here are neural sequence models. Ours contains no neural
network at all — a geometric model of the rock built from first principles and from
staring at maps, two classical estimators on top of it, and some boosted trees
borrowed from the public notebooks.

Two physicists, two angles. One treated the task as a **field reconstruction**: layer
surfaces form a smooth field the surrounding wells have already sampled, so most of
the answer can be borrowed and only corrected locally. The other treated it as an
**interpretation**: what a geosteerer does when they match a gamma-ray response
against a type-well column and carry a consistent reading forward. Their residuals
correlate only ~0.55, and the combination beat any further tuning of either.

---

## 1. The submission

A flat weighted blend, fitted once on 773 training wells and never touched again:

| family | OOF pooled RMSE | weight |
|---|---|---|
| **Geology prior + GR fusion** | **7.165** | 0.550 |
| **Geosteering model** (piecewise-linear layer, 512-beam + criterion tournament) | 7.936 | 0.200 |
| **GBM stack A** (public features + our geology prior) | 8.735 | 0.1125 |
| **GBM stack B** (same lineage, different stacking) | 8.357 | 0.1375 |

No selection layer, no prefix calibration, no post-hoc correction.

---

## 2. What is actually being solved

Two identities do most of the work. Within a well, a layer sits at constant TVT
(`TVT + Z − X = c_w`, std 0.007 ft), so one number pins a surface for the whole
trajectory. And along the hole,

```
h'(s) = g_layer(s)·ΔHD − ΔZ
```

with `ΔZ` known exactly from the survey. Everything is measured except **the layer dip
field**. The problem is not "predict a depth curve" but "estimate one smooth scalar
field along a line through it."

Nothing predicts absolute depth: every model outputs `Δ(s)` from the last known point,
`TVT = TVT_PS + Δ`, and the blend is formed in Δ-space.

---

## 3. The geology prior — most of the solution

With no gamma ray at all, the prior scores **9.24**. Holding the last known TVT flat
scores 15.9; our full pipeline reaches 7.16. Two-thirds of the distance from "do
nothing" to our best model is covered before a single GR sample is read.

### 3.1 What the map shows

We stopped looking at wells and looked at the field: every training well's layer level
plotted at its surface coordinates. It looks like a geologist would expect — a broad
regional tilt with smooth local undulations, not noise. A well is therefore not an
isolated series but a **1-D transect through a 2-D surface its neighbours have already
measured**.

The useful question was not how similar nearby wells' layer *depths* are, but how
similar their **slopes** are. Depth similarity decays quickly — the structure really
does undulate. Slope similarity survives much further: wells a fair distance apart,
drilled years apart in different directions, dip almost the same way. *Dip is a
smoother field than depth* — and the two most valuable sources in our prior exist
because of that one observation.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F23934819%2F8db151878d08d6eae3b7875263720b20%2Fcorr.png?generation=1785988082643156&alt=media)
*Every training well's post-PS section, drawn at its map coordinates: the arrow runs
from the landing point to the end of the hole, the colour is the layer slope dH/dMD
that section measured. Neighbours agree on colour across most of the field — that is
the dip field the prior borrows from. Note also the pads where arrows pointing
opposite ways carry opposite colour: the same plane, traversed backwards.*

(One subtlety: slope correlation is **axial**, not directed. Opposite-azimuth wells
sample the same plane, and a projected slope flips sign with traversal direction, so
every neighbour source compares directions modulo 180°.)

### 3.2 Five ways to borrow a dip field

Each source answers *what is the dip along this well?* from a different slice of the
neighbourhood, and each is simple enough that its failure mode is obvious:

- **Constant dip** — extrapolate the dip measured in the well's own known section.
  Right whenever the well is structurally quiet; the baseline the others must beat.
- **Depth-to-TVT map** — the local relationship between vertical depth and layer
  thickness, learned from neighbours, applied to this well's known `Z(s)`.
- **Lateral projection** — take a map-space neighbour, read the slope it actually
  measured, project it onto our trajectory. We copy its *inclination*, never its
  depth: the most direct use of "dip travels further than depth."
- **Curvature/dip field** — instead of one neighbour, fit a local field to all
  measured slopes nearby and evaluate it along our well. Where lateral is a single
  sample of the dip field, this is a smoothed estimate of it; it survives a bad
  neighbour and can represent a dip that is turning.
- **Regional trend** — a low-order trend surface over map coordinates: the broad tilt,
  used when local evidence is thin.

Each returns a full candidate Δ-path plus a confidence, per window.

### 3.3 Combining them

A pairwise LightGBM tournament decides, for each window and each pair of sources,
which is likelier to be closer to truth — given how much neighbour evidence exists,
how far away it is, how much the neighbours disagree, how far the well has run since
its last known point, how much it is turning. The verdicts aggregate through a softmax
(temperature 0.2) into per-window weights, and the mixture is integrated along the
well. The disagreement between sources doubles as a per-row uncertainty, which we
carry forward as `geo_prior_spread`.

---

## 4. The GR correction, as a least-action problem

The prior knows the structure but not where inside the layer this well is running.
That is what the gamma ray is for, and we treat it variationally rather than as a
search.

The action has three terms: **data** (mismatch between the measured log and the
type-well template sampled along the corrected path), **stiffness** (curvature of the
correction), and **memory** — an AR(1) penalty on *changes of tilt*, a gear-change
fee. The state is 2-D per station (offset and tilt velocity); the action is quadratic
and local, so the sum over paths is an exact transfer-matrix product. No beam, no
pruning.

The gear-change fee is what mattered most: under a plain smoothness penalty a
correction that adopts a new dip is punished forever and snaps back, while a penalty
on the *change* of dip charges once and then lets it stay — which is exactly the
physics of crossing a fault. Corridor width and dip leash scale with the prior's local
spread, and the whole correction is shrunk globally by γ = 0.72.

Prior 9.24 → **7.165**.

---

## 5. The second view: many readings, then elimination

The other model formalises what a geosteerer does at the screen, and it contains
nothing learned — a deterministic search over layer geometries and a frozen program
for narrowing them down.

Its starting point is that the gamma ray does not determine the layer uniquely. The
same wiggles fit a well climbing through a marker and a marker dipping past a level
well; several honest readings explain the log about equally well. That degeneracy is
the whole difficulty, and it is the reason this model does not optimise: the set of
valid interpretations is not convex, and the average of two good readings is not a
reading.

So it enumerates. The layer is written as a continuous piecewise-linear function of
measured depth — free to bend, never to jump — anchored at the landing point with the
dip the well was actually in when it landed. Hundreds of complete interpretations run
along the hole at once, kept deliberately different from one another rather than
merely good, and the field is then cut down in stages, each stage asking one question
of the whole path: does it match the log, how much structure does it demand, how often
does it change its mind. The order of those questions is fixed before inference and
never sees truth. One reading survives, and it is emitted exactly as the search
produced it — nothing is smoothed or corrected afterwards.

It scores 7.936 alone and correlates only ~0.55 with the lattice, which is what earns
it 0.20 of the blend: the two models are wrong about different wells.

## 6. The borrowed parts, and the one we removed

We owe the public notebooks a great deal: the particle-filter/beam family and both
boosted stacks are theirs in origin, and reading that stack is how we learned the
dataset. We retrained the trees for exactly one reason — to feed them our geology
prior. That single feature moved a stack's CV from 9.24 to 8.36, about −0.9 ft: the
largest gain we found anywhere, and more than tuning the trees ever produced. Sharing
a lineage, the two stacks enter the blend as effectively one voice at 0.25 combined
weight; the diversity in this solution comes from the two physical models, not from
the trees.

The one component we dropped is the final **visible-prefix calibration**: hide part of
each well's known prefix, score a large candidate pool against it, move the submission
toward the winner. On the public leaderboard it is worth well over a foot, so removing
it looked like vandalism. We removed it because we could not reproduce its benefit
offline — ported onto five different base trajectories over the full training set, it
hurt all of them, and hurt more the better the base was. So we kept the calibrated
pipeline as our first pick in case we were wrong, and made the plain blend our second.

---

Thanks to the organisers for a problem that rewards thinking about rocks, and to the
public-notebook authors, whose work is in the submission that finished 38th.