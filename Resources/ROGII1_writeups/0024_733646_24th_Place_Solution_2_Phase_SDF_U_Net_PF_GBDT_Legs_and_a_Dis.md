# 24th Place Solution — 2-Phase SDF U-Net, PF/GBDT Legs, and a Disagreement-Tiered

Authors: Silogram, Tim Krige, William Wu Chengyuan, Mr RRR, Wanrong Yang | votes 6 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733646

Thanks to ROGII and Kaggle for a genuinely interesting problem, and to everyone who shared publicly —
especially @tuckerarrants, whose U-Net + synthetic-well ideas shaped much of the field, and whoever
first posted the particle-filter baseline.

We finished **24th (silver), private 6.576**, up 74 places from 98th on the public LB. Five of us,
three weeks. Below is the method, how our CV tracked the LB, and — the part we think is worth
reading — where we now believe the approach was structurally limited.

## Method

**Formulation.** We treat the task as **2D alignment**: one image per well, with candidate TVT offset
on one axis and measured depth on the other, anchored so that the last known prefix TVT sits at zero.
The model regresses a **signed distance field (SDF)** to the true TVT path, with extra loss weight
near the contour and deep supervision in the decoder. The path is read out as a soft zero-crossing of
the SDF.

**Channels.** Typewell GR interpolated onto the candidate axis; horizontal-well GR; an explicit
`|typewell GR − horizontal GR|` match channel; **softmax occupancy match fields** built from a
(depth, GR) histogram, so every plausible match stays in the image and the network resolves the
ambiguity instead of a hand-written rule; trajectory geometry; and particle-filter density channels.

**Prefix-in-image.** We prepend a block of supervised prefix columns whose true offsets are painted
into the target, putting the well's own labelled calibration data inside the same image as the
prediction region. The model therefore sees, for this specific well and this specific logging tool,
what a correct alignment looks like. This was one of our better ideas — close in spirit to what 11th
place called *self-reference*.

**Augmentation** (two-stage: synthetic-heavy pre-training, then a short real-only phase):
- **PS-slide** — re-anchor the prediction start earlier in the lateral to generate new GR→offset
  pairings. Crucially, a slide is only accepted if the new anchor is *materially* different from the
  original; inert slides do nothing.
- **Constrained column jitter**, re-sampled every epoch — a jitter is accepted only if it actually
  moves GR. Unconstrained random jitter gave nothing; qualifying jitter helped.
- **RESKIN** — swap a well's GR for a *registered donor well's* log. Donors are registered on
  formation markers, the residual depth misalignment is estimated by a regularized Gauss-Newton fit
  and capped, wells whose de-trended residual still couples to their own gradient are excluded, and
  GR-derived auxiliary channels are zeroed on re-skinned grids so the model cannot learn provenance
  shortcuts.

**Other legs.** A particle filter (used both as an input channel and as an ensemble member); a
LightGBM/CatBoost stack over physics-derived features; and geometric/dip models built on the
structural identity `S = TVT + Z ≈ const` within a well.

**Ensemble.** Two stages. First a **disagreement-tiered trimmed blend**: for each well, rank members
by how far they sit from the member median and keep the closest ones, with the pool widened on wells
where members disagree. Then a **fold-safe Ridge stack** over the selected members, followed by
multi-scale smoothing and a **robust polynomial projection in `U = TVT + Z` space**. Projecting in
`U` rather than TVT matters: `Z` swings several times further than TVT across a lateral, so smoothing
TVT directly smooths the wrong quantity.

## CV vs LB

773-well GroupKFold OOF, scored exactly like the LB metric.

**The public LB was actively anti-correlated for us.** Across our 46 scored submissions:

```
corr(public, private) = −0.568
```

Our two model families split cleanly along that axis:

| Family | Local OOF | Public | Private |
|---|---|---|---|
| A | 5.954 | **6.109 (better)** | 6.909 (worse) |
| B | **5.596 (better)** | 6.273 | **6.576 (better)** |

We selected one submission from each family. The CV-better family was also the private-better one,
and 6.576 turned out to be the **best private score among all 46 submissions we made** — selection
cost us nothing, whereas chasing the public LB would have cost ~0.35 ft.

Our CV→private transfer was also honest in magnitude: +0.98 ft, essentially the same as the winner's
+1.01 (CV 4.627 → private 5.639). **That means our gap was not overfitting or bad luck — it was model
quality, roughly 1 ft of it.**

One thing we got wrong: our OOF was **not comparable across pipelines**. Two submissions reported a
better OOF than the one that actually won for us, and scored ~0.3 worse on private — differing fold
definitions and differing amounts of blender tuning had inflated them. Next time, every leg goes onto
one canonical fold split before any number is compared.

## What we would do differently

**Our ensemble was saturated; our base model was not competitive.** Our best single leg was OOF ~6.25
and ensembling took us to ~5.60. The winner's *single* version was OOF 4.80, and light ensembling of
seven versions took it to 4.63. We spent three weeks on 2×V100 and hundreds of submissions building
ensemble machinery on top of a base model roughly 1.4 ft behind; 2nd place trained his entire solution
in about 10 GPU-hours. Compute was never the constraint.

We measured the saturation directly: the most decorrelated member we could construct still had error
correlation ~0.74 with the SDF leg, and adding it made the ensemble slightly *worse*. All of our
legs were descendants of one model and one feature stack. 8th place, by contrast, got a training-free
HMM at error correlation ~0.36 and gained real LB from it. **Low-correlation members have to come from
mechanistically different models, not from variants of one model.**

Three representation choices we now believe cost us most of the gap:

1. **SDF regression instead of a probability map.** A soft zero-crossing read-out is a MAP-style
   estimate, and an SDF target has one zero-crossing per column — the representation simply cannot
   express "this section might be in layer A, or one layer lower". Stratigraphic self-similarity makes
   exactly that ambiguity the central difficulty here. Every top solution outputs a **per-column
   distribution and decodes its expectation** (1st: cross-entropy + soft-argmax; 2nd: a discrete move
   distribution with exact DP marginalization, reporting that Viterbi, rollout+reranker and GRPO all
   failed; 13th: a large gain from posterior-mean decoding alone). Under RMSE, choosing the wrong mode
   costs the full layer offset while the posterior mean costs half of it — a 4× difference in squared
   error.

2. **Too coarse a vertical grid.** Our candidate axis was about 3× coarser than the typewell's native
   sampling, and our match-field kernel blurred it further, so thin-bed GR signatures — precisely the
   fingerprints correlation depends on — were aliased away before the model saw them. The top
   solutions worked at or below native resolution. Worse, this parameter was inherited from our
   earliest baseline and we never once ablated it.

3. **Synthetic data at the augmentation level, not the generative level.** RESKIN is careful work, but
   it deforms *existing* wells. The top teams **generated new wells from a latent geological column**
   — 5th place emitted typewell and horizontal GR from the same latent column through different
   observation operators, and his model scored private 6.342 **with zero real-well fine-tuning**,
   better than our entire ensemble.

A fourth, smaller one: trimming toward the median reduces variance but structurally cannot exploit a
member that is uniquely right on a hard well — that member is the one that gets trimmed. The top
solutions route the other way: 1st place switches between an XY-neighbor ensemble and a GR-only
ensemble based on neighborhood-reliability statistics; 9th place routes by distance-from-anchor band.
Route members to where they are strong rather than shrinking everything to consensus.

## Team

@larrylin666, @psilogram, @timkrige, @wanrongyang, @williamwu88.

Congratulations to @w5833946 on a deserved and very clean win.
