# [65th] Place Solution for the ROGII

Authors: 62326368 | votes 2 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733240

Full details including the Jupyter notebook: https://github.com/monim343/ml-competition-work/tree/main/rogii-wellbore-geology


Thank you to ROGII and to Kaggle for running this competition. The task is a geosteering problem
with real physics in it: a plain tabular model plateaus early, and getting past that requires
deciding what the data represents. The discussion board carried a large amount of technical detail
throughout.

| | public | private | rank |
|---|:---:|:---:|:---:|
| **Final submission** | **5.888** | **7.341** | **65 / 6125** |

| | |
|---|---|
| **Task** | predict true vertical thickness over the hidden tail of a horizontal well |
| **Metric** | pooled row RMSE in feet, lower better |
| **Training data** | 773 wells · 3,783,989 scored rows |
| **Evaluation** | about 200 hidden wells — about 52 public, 148 private |
| **Doing nothing** | 15.910 ft (hold the last known depth flat) |
| **Context** | [competition overview](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/overview) · [data](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/data) |

> **In short.** Thirteen models — a gradient-boosted tree model, two convolutional networks, four
> searches over the gamma-ray alignment, and six cheap re-decodes of the running blend — combined
> with fixed weights, then corrected row by row using **how much the models disagree with each
> other**. This write-up is mostly about the second half of that sentence: which components were
> worth carrying, and the rule I used to decide.

---

## 1 · The problem, as I framed it

Each well hands you a known prefix — roughly 1,500 rows of already-interpreted depth — and a
hidden tail to predict. I anchored on the **last known value** and modelled only the **drift away
from that anchor**, so every model predicts a displacement rather than an absolute depth. That
puts all of them on one scale, and it makes the flat-anchor baseline in the table above the
meaningful zero.

Underneath, this is an alignment problem:

| | |
|---|---|
| **The reference log** | a vertical gamma-ray trace — the rock column's "barcode" |
| **The horizontal well** | reads that same barcode, stretched and shifted, as the bit crosses layers |

> **Predicting the target means finding the depth path that best explains the observed gamma ray,
> given the reference log.** Everything below is either a different way of searching that space,
> or a way of repairing the answer.

---

## 2 · The solution in one formula

```text
blend  =  .2589  gradient-boosted trees, ~186 engineered features
       +  .1505  dilated CNN over the whole well
       +  .1479  beam search, gamma ray against the reference log
       +  .1233  dilated CNN with cross-attention over a cost volume
       +  .0863  particle filter, learned rankers pick the path
       +  .0395  beam search with a trend override
       +  .0192  dynamic program over rates of change, not depth
       +  .1743  six guided re-decodes                        ( weights sum to 1 )

result =  anchor  +  1.12 × blend
  [1]       + a capped correction from an alternative aligner   ±6 ft
  [2]       mixed 0.94 / 0.06 with a third CNN
  [3]       × a per-row amplitude correction                    0.95 … 1.03
  [4]       smoothed in stratigraphic space
```

Step 1 needs a word of explanation: the beam search can be run a second time with a different
alignment cost, and the *difference* between the two decodes is added back as a correction, clipped
to ±6 ft so it can never move a prediction far. Why it is clipped is the subject of §7.

Steps 1–4 sit *after* the blend, not inside it. That ordering is deliberate: six of the thirteen
models are re-decodes **of** the blend, so leaving the blend untouched means those six regenerate
identically and each correction can be measured on its own. The network at step 2 is a third CNN,
separate from the two carrying weight in the blend, and is injected here for the same reason.

Step 4 is worth a note. The smoother never touches predicted depth. It works on **depth plus
elevation** — the implied level of the rock the bit is sitting in. A well can dive steeply while
staying inside the same layer, so that quantity is far smoother than depth, and much safer to
regularise.

---

## 3 · The thirteen models, and why each is there

| model | kind | weight | alone | error correlation with the blend |
|---|:---:|---:|---:|---:|
| Gradient-boosted trees, ~186 engineered features | trees | .2589 | **7.90** | .84 |
| Dilated CNN over the whole well | net | .1505 | 10.01 | .68 |
| Beam search, gamma ray against the reference log | search | .1479 | 9.95 | .74 |
| Dilated CNN with cross-attention over a cost volume | net | .1233 | 9.59 | .69 |
| Particle filter, learned rankers pick the path | search | .0863 | 9.39 | .73 |
| Beam search with a trend override | search | .0395 | 10.04 | .72 |
| Dynamic program over rates of change, not depth | search | .0192 | 13.34 | **.47** |
| **Six guided re-decodes** | decode | **.1743** | 8.59, 8.77 † | — |

*Alone* is that model's pooled out-of-fold RMSE over the 773 training wells, scored on its own —
not a leaderboard number. *Error correlation* is how similar its mistakes are to the blend's: low
means the model is wrong in places where the blend is not.

*† Only two of the six re-decodes were ever scored in isolation, and both are guided by the later,
stronger estimate — so those two figures are the best of that family rather than a range over it.*

**The three families do different jobs.** The tree model is the strongest single predictor and
also the most similar to everything else, which limits what it can add. The networks read the
whole well at once and see long-range shape that step-by-step searches lose. The searches attack
the alignment directly — a beam search, a particle filter, and a dynamic program — and each gets
stuck in its own characteristic way, which is exactly why carrying all of them helps.

**The six re-decodes** work like this. Take the blend's current estimate, then run a decode over
depth that is *pulled toward* that estimate but still free to follow the gamma ray where the two
disagree. Vary the cost function — measured point by point or over a window, squared or
heavy-tailed, on raw or smoothed gamma ray — and you get six repair paths, each fixing a different
failure mode. They are cheap: no training, just a decode.

### The rule I used to decide what earns a slot

There is an exact answer for squared error, and it takes two numbers. Write **e_b** for the
blend's error on a row and **e_i** for a candidate's. Mixing them at weight *w* gives

```text
MSE(w) = (1−w)²·A  +  2w(1−w)·B  +  w²·C

     A = mean(e_b²)      B = mean(e_i · e_b)      C = mean(e_i²)
```

The derivative at *w* = 0 is `2(B − A)`, so the candidate is worth a non-zero weight exactly when
**B < A**. Substituting `B = ρ·√(AC)`, where ρ is the correlation between the two error series,
that condition becomes:

> **RMSE_candidate × ρ_candidate < RMSE_blend**

Two properties, multiplied. Accuracy alone tells you nothing and correlation alone tells you
nothing. A model can be considerably worse than the blend and still earn a place, provided it is
wrong in a sufficiently different way.

This is not a local approximation. MSE(*w*) is a convex quadratic, so if the derivative at zero is
non-negative then *no* positive weight helps — not merely no small one.

**The clearest case in the table is the dynamic program over rates of change.** It scores 13.34 ft
alone, barely better than holding the anchor flat at 15.910, and it holds weight in every fold —
because at .47 its errors are by far the least like the blend's. Everything else sits between .68
and .84. Separately, I had a network 1.6 ft *more* accurate than the one I shipped that was worth
about four times less, because its errors correlated .82 with the blend against the shipped
network's .60.

### How the weights were fitted

Greedily, one model at a time, then frozen. Fitted weights are expensive: on this data one fitted
weight costs about **+0.039** of optimism and nine cost **+0.147**, so the fewer that are fitted,
the better. Rebuilding the whole blend from scratch pays +0.128 in optimism to win 0.11 in-sample,
which is a losing trade — the models are collinear enough that the joint fit is mostly fitting
noise.

### What has to be trained, and what does not

| | models | what ships |
|---|---|---|
| **Trained** — 4 | the tree model, the two CNNs in the blend, the particle filter's rankers | fitted weights, as artifacts |
| **Training-free** — 9 | both beam searches, the dynamic program, all six re-decodes | nothing — they are computed inside the run from the competition data |

Nine of the thirteen carry no learned parameters at all; their only constants are hand-set search
widths and cost exponents. That is why the re-decode family was cheap to grow — a seventh variant
costs a decode, not a training run. The third CNN, injected at step 2, is trained as well; the
table covers the thirteen blend models only. Nothing in the solution uses external data.

---

## 4 · Letting disagreement set the step size

> **Where the models disagree, the ensemble is guessing — and you can measure that at prediction
> time, without any labels.**

At every row I measure how far apart the thirteen models are, using the spread of the middle half
of their predictions. No ground truth is involved, so the quantity is available on unseen wells,
and it turns out to carry information about how far the blend should move:

| how much the models disagree | what it indicates | correction |
|---|---|:---:|
| **little** — they broadly agree | the blend is overshooting | **× 0.95** |
| **a lot** — they diverge | the blend is undershooting | **× 1.03** |

One multiplier per decile of that spread, fitted in closed form and clipped to a narrow band.

**The size of this, stated plainly.** It is worth −0.021 on public and −0.036 on private: about
half a percent. It is not why I finished where I did. It gets a section because it is cheap, needs
no labels, and should carry over to other ensembles — not because it was decisive.

Three details mattered as much as the idea.

**Use the middle half of the spread, not the standard deviation.** A standard deviation is
inflated by one badly-behaved model, so its most extreme bin fills up with rows where a *single*
predictor misbehaved. The middle-half spread instead asks whether the group as a whole is
confused. Across eight different fold partitions, the two variants' score ranges did not overlap.

**The correction must not disturb the global gain.** The pipeline already applies a calibrated
1.12. A multiplier whose average drifts away from 1 quietly re-fits that constant, and across
different sets of wells the drift was not even consistent in sign. Forcing its weighted mean to
exactly 1 improved the score *and* halved its variance across folds.

**Decide the bins from the run being scored, not from thresholds frozen during training.** This
nearly cost me the whole idea:

| how the bins are set | what happens at prediction time |
|---|---|
| thresholds frozen during training | **99.3%** of rows land in one bin — the correction all but vanishes |
| ranked within the run being scored | **83 / 17** split, as intended |

The reason is a distribution shift I had not anticipated: cross-validated predictions come from a
single model per well, whereas at prediction time five folds are averaged, which compresses
extreme disagreement. Ranking within the run being scored is immune to that shift.

---

## 5 · Features and validation

| family | what it is | why it is legitimate |
|---|---|---|
| Anchor-relative geometry | everything measured relative to the last known value and rows since | absolute depth is a nuisance variable |
| Gamma-ray mismatch | difference against the reference log resampled at each candidate depth, plus derivatives and smoothed forms | this *is* the alignment signal |
| Structural surfaces | layer thicknesses, how they change along the well, position within the stack | supplied over the prediction zone |
| Trajectory geometry | inclination, dogleg, lateral displacement, straightness | how the well is actually drilled |

I dropped two early features that summarised how far a well drifts over the prediction zone: they
were computed from the answer. Worth saying plainly — **shuffling checks do not catch this class
of leak**, because the feature still looks predictive after shuffling. It *is* predictive; it is
simply not available at prediction time. Tracing every feature back to its source is the only
reliable check.

**Validation** was nested 5-fold grouped by well, pooled row RMSE over all 773 training wells,
with model selection, blend weights and the gain all fitted on outer-training folds only.

Pooled RMSE was never the only gate. Every candidate also had to pass a per-well distribution
check: how many wells improved, how many were damaged by more than 0.5 / 1 / 2 ft, the 5th and
95th percentiles of the per-well change, and a well-level bootstrap at both evaluation-set sizes.
A change that improves the pooled number by rescuing a handful of wells while quietly damaging
many is not a change I wanted to ship.

**Searching the weights exactly.** Pooled squared error is a quadratic function of the blend
weights, which means each well can be reduced to a small fixed set of summary quantities. Once
those are precomputed, the pooled score for *any* weight vector and gain follows in closed form —
no re-scoring of rows required. This compresses 3.78 million rows to roughly 15 MB and turns the
weight search from sampled into exact.

---

## 6 · What each piece contributes

| stage | public | private | Δ public | Δ private |
|---|---:|---:|---|---|
| Base ensemble — 13 models, gain, smoother | 5.930 | 7.474 | | |
| **+** dropout-regularised CNN at 0.06 | 5.918 | 7.415 | █ −0.012 | ██████ −0.059 |
| **+** disagreement amplitude correction | 5.897 | 7.379 | ██ −0.021 | ████ −0.036 |
| **+** capped correction from an alternative aligner | **5.888** | **7.341** | █ −0.009 | ████ −0.038 |
| | | | **−0.042** | **−0.133** |

Every piece helped on both boards, and in aggregate about three times more on the private set than
on the public one.

I used my two final slots on entries that differed only in the last row, hedging the component I
was least confident in. That component turned out to help, so the second slot was simply a weaker
version of the first — the hedge cost nothing and gained nothing.

---

## 7 · What did not work

Each row is something I tried, measured, and abandoned. These were more instructive than the
successes.

| what I tried | what happened |
|---|---|
| **An alternative aligner, at full strength** | The largest cross-validation gain anywhere in my bank, and every dose of it made the public score worse: cross-validation improved 6.758 → 6.457 across doses while public went 5.930 → 6.428. I diagnosed it as decorrelated tie-breaking rather than genuine information — a 49.4% per-well win rate and a −0.007 ft median advantage — and shipped only a small capped dose. |
| **Neighbouring-well features** | Built with leave-one-out and a guard against same-well neighbours, and still **+0.083 worse** in cross-validation, so I dropped the family. Correct on my own evidence, but better constructions of the idea exist — see §8. |
| **Two acceptance gates I had been relying on** | Both asked, in different ways, whether a gain was concentrated in a few lucky wells. I checked them by running each against a constant multiplier applied identically to every row — a change that *cannot* be concentrated in a few wells. Both gates fired anyway, so neither could distinguish what I was asking it to. The control took minutes; I should have run it before trusting either. |
| **Dropout to decorrelate a network** | Works only on an *under-regularised* model. My training harness had a 4.8× gap between training and validation error, so dropout was fixing that rather than revealing a general lever. On an already-regularised architecture the same change moved the error correlation by .037 and the accuracy cost cancelled it exactly. |
| **Pushing error correlation ever lower** | Twice tested, twice wrong. At the extreme the model reached the lowest correlation I ever measured and still lost, because its own RMSE had inflated by 4 ft. Decorrelation bought with noise buys nothing — which is exactly what the two-number rule in §3 predicts. |
| **Screening candidates on a single fold** | One run overstated its true five-fold gain by **5.6×**, another by **11×**. Error correlation replicated well from a single fold; the gain did not. Screen on correlation, never on gain. |
| **Averaging seeds of the same network** | At equal weight this is worth *less*, not more. The two-seed average was more accurate than either parent **and** more correlated with the blend — averaging strips out exactly the idiosyncratic error that earns a slot. |
| **Calibrating each well from its own prefix** | Looked worth about 1 ft. Inserting a gap between the calibration stretch and the target stretch made the estimator **invert**: it had been fitting local continuity, not anything durable about the well. |
| **Sampling smooth polynomial corridors** | The candidate family was sound — picking the best candidate per well in hindsight scores 2–5 ft — but no scoring function I built or trained could rank them better than the estimate I already had. |
| **Training with the gamma ray withheld at prediction time** | Hoping for a privileged-information effect. It is covariate shift, not privileged information. Cost **+0.17**. |
| **A peak-snapping post-processor** | Worth **0.144** in cross-validation and lost on the board. A repair operator only pays on a base that needs repairing. |
| **Perturbing beam-search cost weights by ±3%** | A literal no-op — bit-identical output. A small nudge shifts every candidate's score by a similar amount, the ordering never changes, and the same path wins. Beam decoding is piecewise-constant in its cost weights; only structural changes create diversity. |

---

## 8 · What I would do differently

Not the validation machinery — that part I would keep. The gap was **representation**.

**A two-dimensional alignment image.** Rather than predicting a number per row, build one image
per well: rows are candidate depths, columns are position along the well, and the channels carry
the reference log, the observed gamma ray, their mismatch, and a mask marking the known section. A
segmentation network then traces a single continuous path down that image.

> Stated that way the problem stops being regression and becomes image segmentation with a path
> constraint, which is closer to what the geology actually is. The ensemble machinery I built is
> sound, but it was combining models whose ceiling was set by an input representation I had
> already identified as the limiting factor and did not change. The idea is in my own notes from
> May; no experiment followed from it.

**Information from neighbouring wells.** My version made cross-validation worse and I dropped it.
Better constructions exist — estimating a well's drift from a plane fitted through its neighbours,
or deriving a smooth dip field from them. What makes this interesting is not the size of the gain
but its signature: constructions of this kind tend to improve cross-validation while making the
public score worse. That is the same shape as the alternative aligner in §7, which I resolved the
other way.

**Manufacturing training diversity.** I diagnosed the ceiling correctly — 773 wells is not enough
variety, and sequence models start memorising individual wells' gamma-ray fingerprints — and then
accepted it as a limit. It is not a limit; it is a generation problem. Synthetic wells, and
augmentations that resample the depth path while holding the stratigraphic level fixed, or rescale
and offset the gamma ray so the model cannot lean on absolute values, all attack it directly. If
diversity is the binding constraint, manufacture diversity.

**Read the labels, not just the rock.** The target is an interpretation produced by software from
sparse manual picks, and the formation surfaces are piecewise linear with a handful of control
points per well. That structure was posted on the discussion board early and recorded in my notes
in June. I spent my time modelling the geology and none of it modelling the annotation process.

---

## 9 · What I took from the community

The tree-model branch descends from a public notebook; I rewrote the training side from scratch,
but the feature lineage is not mine. Particle-filter approaches were circulating in public
notebooks well before I built my version.

The largest debt is to the technical discussion threads. Two ideas from there run through this
solution: that the problem is better posed against a **stratigraphic** target than a depth one —
subtracting the geometric component leaves a far smoother quantity to model, which is exactly what
my final smoother operates on — and the piecewise-linear structure of the formation surfaces,
whose consequences §8 describes.

Congratulations to the winners, and thanks again to the organisers and to everyone who posted.
