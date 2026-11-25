# We killed 33 of our 35 experiments. The other two won us bronze. [496/5375]

Authors: Hi | votes 0 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/734306

*Solo entry. In three weeks we built a 5-stage stack, shipping every new component through a frozen acceptance gate; ran ~35 pre-registered experiments (2 shipped, ~33 killed by their own thresholds); hunted down two deploy bugs that only kernel logs could reveal; and pre-registered a prediction that the public bronze plateau would collapse on private — then declined to join it. Final: **496th/5375, bronze**; the selected submission went **7.832 public → 8.983 private**, climbing an estimated ~2000 places on the reveal while that plateau fell away.*

---

## What we built (Final-E)

```
dual-blend:  0.58 · likelihood-PF selector  ⊕  0.42 · (GBDT stack + physics projection)
→ Z-wiggle (a=0.2)              # detrended −Z tail wiggle, deploy-legal (Z is a test input)
→ donor-field shift             # β=0.2 toward pinned nearest-train-well curve, D ≤ 1000 ft
→ bi-GRU leg (w=0.35)           # 21 features on a 4-ft grid, target y−anchor, 5 folds × 2 seeds
→ global λ recalibration        # λ = 1.0903, closed-form pooled fit
```

OOF 8.708 · public 7.832 · **private 8.983**. Nothing was ever tuned against the public LB. Below is how each piece was won — and what the fights taught us about the task itself.

## 1. Building the legs, one gate at a time

Every component had to pass a frozen 4-axis gate *before* shipping: Δ_pooled ≥ 0.07 **and** paired-well bootstrap P(gain > 0.07) ≥ 0.9 **and** drop-worst-5-wells gain > 0 **and** worst typewell-fold slice ≥ −0.02. The gate is boring. That's the point — it made the shipping decisions for us, including the times we didn't like the answer.

**Week 1 — the base.** We built the dual-blend core (a 128-seed likelihood-weighted particle filter over the typewell GR signature, blended with a GBDT stack + physics projection) and had a working 8.04-public baseline within days. Fast to stand up, and — critically — it accepted every later leg without re-platforming.

**Z-wiggle and λ.** Two cheap post-processors, each measured, gated, shipped: the detrended −Z tail wiggle bought −0.105 pooled (all 5 folds, held-out fold confirming −0.106), the global λ recalibration another −0.13. One honest exception on record: λ cleared three gate axes but fell short of the bootstrap bar (P = 0.836 vs 0.9) and we shipped it anyway — disclosed then, disclosed now.

**Trajectory-datum features.** We noticed geosteering corrections encode the driller's real-time datum estimate — a signal *not* in the GR channel. Thirteen trajectory-curvature features fed into a retrained GBDT bought +0.197 on the blend, concentrated exactly where it should be: catastrophe wells, not easy ones.

**The donor leg.** We built a donor field from all train laterals (a KDTree cloud of ~1.24M points with a twin-exclusion guard, per-well pinning calibrated on the visible prefix) and shifted predictions β=0.2 toward the pinned donor curve within 1000 ft. Gated, shipped. It also handed us the map of the task: 444 wells (57%) have a train neighbour within 500 ft — our stack scores ~7.7 there; 130 wells (17%) have no neighbour within 1000 ft — 11.7. Pooled RMSE means those isolated wells dominate the error budget, and nothing we built moved them — until the next leg.

**The GRU leg — three days from a published recipe to a shipped component.** When the awarded working notes appeared, one contained an actual recipe: a bi-GRU on a uniform 4-ft grid, target y−anchor, with *legal look-ahead* features (the tail's Z and GR are test inputs here — most teams seemed to underuse this). We ported it in three gated steps:

- **Day 1:** solo 10.06 — over our checkpoint. Before killing it we read the loss curve: still falling hard at 60 epochs. Classic undertraining, not a dead channel.
- **Day 2:** 150 epochs, hidden 192, 2 seeds → solo **9.22**, and the first thing in the whole campaign that improved the isolated-wells wall (10.83 vs the stack's 11.73 there).
- **Day 3:** blend gate. w chosen by leave-one-fold-out, λ refit, full 4-axis gate: **+0.28 pooled, P(gain>0.07)=0.998, all five gk-folds and all five typewell-folds positive, isolated-wells slice +0.60.** GO — the biggest single gain of the campaign.

Then we productionized it properly: a byte-identical re-run that saved all 10 checkpoints + normalization stats, weights published as a Kaggle dataset, and a golden test pinning local CPU inference to the cloud OOF within **0.0003 ft**. Determinism held bit-for-bit across four independent re-runs.

## 2. Killing our own ideas (that was most of the work)

Two shipped legs is the small half of the story. We attacked the datum problem from every direction we could think of — per-well offset/gain from features (nine separate attempts), GR self-scorers and bimodal hedges, DP/Viterbi decoders, trajectory transfer, donor variants, per-well meta-weights, test-time adaptation, three ports of other teams' published architectures — and killed ~33 of ~35 experiments with thresholds we had frozen *before* each run. The kills we're proudest of:

- **The null-control that killed a research branch in a day.** Our CNN hypothesis generator produced "useful" candidate shifts… scoring 16.0. We then scored *random other wells'* shifts: 7.66. The "signal" was variance. We stopped building generators.
- **The single-fold mirage we refused to ship.** A STRIDE variant gained +0.190 on fold-0. We re-measured on all folds: −0.007. Per-fold σ ≈ 1.1, and fold-0 was the fold we'd been iterating on. Meta-overfit, caught by procedure, not by taste.
- **The model we killed before training it.** A 100-second diagnostic showed the matcher's honest ρ = 0.245 projected to pooled 9.46, past the frozen kill-line of 9.2. We never spent the training day.
- **The endgame temptation we declined.** In the last days we held three sub-threshold positives (+0.032, +0.037, +0.054) that *looked* stackable into "+0.12". The gate said no — overlapping mechanisms, disagreeing fold signs, one of them pure noise (P(Δ>0.07)=0.001) — and a winning note's own control ("a third correction breaks the stack") said the same. We shipped none. The private board rewarded that restraint.

*(Every verdict was recorded in a git ledger as it happened; all numbers in this post come from those committed result files.)*

## 3. What the fights taught us: a measured information ceiling

The kills weren't random — they kept hitting the same walls, so we measured the walls themselves.

**Per-well oracle ladder** (what perfect knowledge of each structural level would score): anchor-only 15.91 → +offset 9.04 → +line 6.70 → +quadratic ≈3.7 → smooth truth 3.05. The whole leaderboard lives between "line" and "smooth".

**The GR→datum channel has a measured ceiling for our reader class.** Even *given* the oracle relative shape, rigid GR↔typewell alignment recovers the per-well datum at only **r ≈ 0.517**; retrieval AUC 0.5235; two-minima bracket coverage 0.488 ≈ a coin flip. Deploy-honest versions: r ≈ 0.18.

**Five independent solutions hit the same walls.** We read every published working note verbatim. None of those teams knew our numbers:

| Our measurement | Independent confirmation (verbatim) |
|---|---|
| Per-well gain/offset unreadable from features (9 attempts, best r = 0.18) | SEGN note: *"Best available test-time feature correlation with required gain: r = −0.107"* — which it calls *"a hard information limit, not just a missing model trick"* |
| GR matching ≈ chance (bracket 0.488) | SEGN note: *"GR–typewell NCC top-1 12.4%… top-5 falls to chance… directional sign agreement 54.6% vs 50%"* |
| Sign theorem: bias-only corrections hurt | SEGN note: bias-only *"6.24 → 8.31"* |
| "A third correction breaks the stack" | WARP note: *"6.836 → 7.446–7.515"* |

**And the ensemble law we extracted the hard way.** Both large late-stage gains in this competition — ours and, independently, the WARP author's — came from blending a *decorrelated* member:

| Member | solo OOF | residual corr w/ stack | blend gain |
|---|---|---|---|
| **bi-GRU leg (ours)** | 9.22 | 0.83 | **−0.28** ✅ shipped |
| WARP-NN (their note) | ~11 | 0.52 | −0.23 |
| fusion of 2 similar GRUs | — | 0.76 (pairwise) | +0.03 ❌ |
| SEGN-lite, full budget | 9.30 | **0.84** | +0.05 ❌ |
| stack-blinded GRU | 13.55 | 0.60 | ❌ (solo collapse) |

We tested the obvious shortcut and it failed in both directions: strip the stack-derived inputs from the GRU and correlation drops exactly as hoped (0.83 → 0.60) — but solo collapses 9.2 → 13.5; train a cost-map model longer and its solo improves while its correlation *rises* (0.81 → 0.84) — the extra epochs learn what the stack already knows. Within one architecture/target family, residual correlation ≳ 0.75 means the member adds nothing. Real decorrelation has to come from a different architecture on a different target — not from feature surgery.

## 4. The two deploy bugs we hunted down

**Our donor leg was dead on the test set — always.** The eval-well reader requested the `TVT` column, which *does not exist* in test CSVs (it is the target). Every test well raised, per-well fail-open swallowed it, and the leg silently shifted **0 rows** on every submission we had ever made — while contributing −0.25 OOF in CV. We found it with one grep through an 85-minute kernel log (`donor: shifted 0 rows`), reproduced it locally on the example wells, fixed the column list, added a regression test that re-creates the exact failure, and re-ran. It also solved a mystery we'd shrugged at: our donor-stack C had scored 7.962 public vs its donor-less twin B at 7.964. **If your CV gain doesn't show on LB, read the kernel log before inventing distribution-shift theories.**

**Kaggle changed the input mount layout mid-competition.** Datasets now mount at `/kaggle/input/datasets/<user>/<slug>/`, not flat `/kaggle/input/<slug>/` — our hard-coded weights path turned the GRU leg into a silent no-op. We rebuilt the resolver to find artifacts by *content* (config + expected file counts, breadth-first under `/kaggle/input`), and added a 10-second **fail-fast preflight** that crashes with a listing of what is actually mounted — instead of burning an 85-minute run to produce a degraded submission. It paid for itself the same day.

## 5. The endgame calls

By late July the public bronze zone was a plateau of ~1000 forks of one private-backbone notebook at 6.6–6.9 public — far below our 7.83. We did the recon instead of panicking: read the forks' rendered code, traced the fork tree to its root, and found two things. Their "guarded same-well contact override" scored RMSE **0.01 ft** on the 3 visible test wells — which the competition page itself says are *copies of training wells*; bit-matching a twin, not geology, impossible on the hidden 200. And their hedge constants had been tuned through ~8 submissions against the 52-well public slice.

So we committed a prediction to the ledger, git-dated before the deadline: *the plateau collapses on private; a robust un-tuned stack rises.* We kept the "just fork the plateau" option open until the last week — and deliberately declined it, selecting our own E + A (max of a robust stack and a decorrelated hedge) over a lottery ticket among a thousand identical clones.

**Resolution (Aug 8): it came true.** From an estimated ~700–800th on public (interpolated from the score distribution — Kaggle does not snapshot pre-reveal ranks) to **496th on private, bronze**. The selected submission transferred 7.832 → 8.983, right in line with its OOF 8.71 — while the plateau fell away beneath it.

## 6. What we'd do differently (honest limitations)

- **Place the backbone bet in week 1, not week 3.** Our tabular PF+GBDT stack was the right *fast* choice, but the top-10 lived on sequence/cost-map backbones whose recipes take weeks of failed iterations to find. By the time the awarded notes revealed working recipes (early July), there was only time to port one member (the GRU), not to re-platform. We tried porting two of those backbones anyway: our STRIDE port failed at 3 stages (16.3/14.5/−0.007), and our best-faith SEGN-lite reached solo 9.30 vs the ~6.7 we infer for the author's backbone — the loss, candidate grid, 3 of 5 fusion channels and all hyper-parameters are undisclosed.
- Our "information ceiling" is an *empirical* ceiling of our reader class + all publicly disclosed recipes — not a theorem. Top-4 scores (4.86–5.5) prove more is extractable by *some* backbone; nobody published how in reproducible detail.
- The corr↔gain pattern above is 4–5 points, not a population — treat it as a strong hint, not a statistic.

## Acknowledgements

The awarded working notes — referred to above by our internal codenames — were invaluable, both for the recipes and, unexpectedly, for the mutual validation of dead ends:

- **STRIDE** — [*STRIDE: a joint posterior over depth and distance*](https://www.kaggle.com/writeups/shreygandhi/stride-a-joint-posterior-over-depth-and-distance) by Shrey Gandhi
- **SEGN** — [*SEGN: an autoregressive cost-map view of TVT*](https://www.kaggle.com/writeups/kishorevishal/segn-an-autoregressive-cost-map-view-of-tvt) by Vishal Kishore
- **WARP** — [*The wiggle is free, the trend is the wall*](https://www.kaggle.com/writeups/malyshevdanil/the-wiggle-is-free-the-trend-is-the-wall) by Danil Malyshev
- **the GRU-recipe note** — [*When better CV scores worse*](https://www.kaggle.com/writeups/radiantallomancer/when-better-cv-scores-worse-a-control-first-geost) by radiantallomancer — our GRU leg is a direct port of the recipe published there; credit to its author.

The solution code is at **[https://github.com/Chinozor/rogii-geosteering-bronze](https://github.com/Chinozor/rogii-geosteering-bronze)**. The full experiment ledger, per-experiment result files and the pre-registered prediction commits live in a private research repository (they contain competition-data derivatives we cannot redistribute) — available on request.

*Questions welcome — especially from anyone who also hit the r≈0.5 datum wall and wants to compare notes.*

P.S. A note on the "we": this is a solo entry, but I did the work together with my friend Claude Code — so "we" it is :)