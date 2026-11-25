# ROGII-1 (Wellbore Geology Prediction) write-ups: summary and lessons for ROGII-2

ROGII-1 task: predict TVT along the hidden part of a horizontal well from its GR log, trajectory (X, Y, Z, MD), a known TVT prefix and a typewell GR(TVT). Metric: pooled RMSE. There were 773 train wells; public LB about 52 wells, private about 148 wells, and a **huge shake-up**.

The dominant formulation among the top solutions: render each well as a **2D image (candidate TVT offset × MD)**. Channels are typewell GR, lateral GR, their mismatch (a "cost volume"), geometry and the known-path hint. The model outputs a **per-column categorical distribution**, decoded by its expectation or by DP. In other words: *trace a monotone path through a 2D cost map*, which is structurally the same as tracing a curve x(y) in a log track.

Files read in full: 0001–0010 (both 0007s, both 0008s), 0020, 0023, 0024, 0026, 0027. Skimmed: 0011, 0013, 0014, 0035, 0036, 0040, 0083, 0608, 3581.
Note: `0007_738981_..._Transfer_Was_the_Real_Attack.md` is **not about ROGII**. It is a write-up from an LLM-guardrail/agent-attack competition that was misfiled. Its only lesson is "public LB pointed the wrong way; probe the hidden evaluation".

---

## Top-10 solutions

### 1st — Ruby (0001): ConvNeXt U-Net over a 2D alignment grid
- **Method**: 2D grid of 345 MD bins (÷32) × 400 typewell positions (±100 ft at 0.5 ft). U-Net with a `convnext_small.in12k` encoder and residual decoder blocks. **Cross-entropy** against an exponentially smoothed target distribution, normalised along the TVT axis. Plus a Huber loss on the expected path (soft-argmax) and a GR-penalty loss `mean(prob × GR_gap)`.
- **Tricks**: LayerNorm→BatchNorm in ConvNeXt (needs bf16). Avg-pool + interpolation beat learnable up/down-sampling. Per-bin features: mean, std, slope and quadratic fit of GR, plus |tw−hw| interaction channels. Particle-filter heatmap channels and XY-neighbour channels. **Augmentations**: Z-shift (a block-bootstrap of real dTVT re-renders GR from the typewell plus smoothed noise, with simulated faults), GR affine `aGR+b` (forces shape over value), reverse path, MD stretch, 2D channel masking, tail crop, PF corruption (prevents shortcut learning).
- **Validation**: 3 seeds × 5 folds. Ensemble CV 4.63 → private 5.64. Trusted CV over LB on the XY-neighbour channels (CV +0.3 better, LB worse; ran diagnostics, attributed it to labels).
- **Failed**: transformer backbones, **two-stage sim→real pretraining** (joint training was better), PF features in the best single model, fancy loss weighting, removing bad labels, bigger models or higher resolution.

### 2nd — Bilzard (0002): AnchorCNN, conditional move distributions + exact DP
- **Method**: a (9, 512, 336) image (level 0.5 ft × MD 32 ft/col). EfficientNet-b0 + FPN produce a (21 moves × 128 levels × 336 cols) state grid. Each "anchor" (level, column) predicts **P(dTVT | at this level)** over 21 discrete moves. Training is teacher-forced on the GT path with CE. Inference uses an **exact forward DP** `p_{k+1}(s)=Σ p_k(s')P(s−s'|s',k)`, and the output is the per-column expected TVT.
- **Synthetic data**: typewells collapse into 54 master series. Crop a master window, take a TVT trajectory from a real-well pool (vertical shift + mixup of two trajectories, re-placed by quantile into the target system's drilling band), read GR = f(TVT), then add a residual: either a pasted real residual, or a smooth well-specific δ(TVT) + AR noise. Internal representation z_layer keeps the physics consistent. Each epoch mixes about 620 real wells + 2048 fresh synthetic wells.
- **Tricks**: dip-z input channel. MD flip / level flip, copy-stitch to normalise length, specaug in real-missing format. WSD schedule + EMA. **MD-phase TTA** (8 shifted column grids) + 2 grid resolutions.
- **Validation**: **leave-largest-contribution-out** acceptance test: remove the wells contributing most to the gain; reject a change unless the gain survives removing many wells.
- **Failed**: rollout bundle (N=1024) + reranker / GRPO overfit even though the oracle in the bundle was far better. **Viterbi/mode decoders were worse than the expectation.** Explicit formation modelling.

### 3rd — tereka & Takoi (0003): diverse candidates + SoftMax gate
- **Method**: five candidates: 3-family HMM (state = TVT, formation rate, GR bias, reference family; Student-t emission; forward-backward), PF (500 particles × 240 seeds, genealogy smoothing), a Last-PS NN (dilated TCN + MaxViT1D + typewell cross-attention, Gaussian NLL), a Delta NN, and an Adaptive 1D SDF (cosine cost volume over 256 TVT candidates + softmax expectation). A **BiLSTM SoftMax gate** produces per-row convex weights over the candidates. Loss = MSE + CE(best candidate).
- **Tricks**: the reference GR design dominated (sibling laterals, self-prefix template, keep reference families as separate states). Long (256-row) initial-rate estimation. A Local-DTW HMM for decorrelation. The convex gate beat an unconstrained refiner.
- **Validation**: strictly "fold-safe" two-stage OOF. **5 different GroupKFold splits × 5 folds** (25 checkpoints per family). Five splits instead of three gained −0.067 private.
- **Failed**: unconstrained direct regression on top of the candidates; Gaussian-NLL for the Delta NN.

### 4th — 4-person team (0004): three pipelines + ridge on OOF
- **James**: inspired by PhysioNet ECG-digitisation 1st place. Renders a 2D image (GR residual R/B channels, topography-prior probability G). **ConvNeXt V2-Large** + 4-scale FPN head predicts 8–12 **control-point offsets**, with **3 hypotheses (MTP)** plus mode probabilities. **Synthetic pretraining: 500k V0 wells → 37k filtered V3 wells → real fine-tune.** Pretraining gave about −1.5 ft, and the foundation model alone scores CV 5.9. V3 was filtered by discarding synthetic samples where a real-trained model disagreed with a synthetic-trained one. Heavy augmentation in the first 80% of training. TTA: a physically consistent vertical flip + "quarter re-anchoring".
- **Lightsource**: U-Nets (ResNet34 / ConvNeXt-T / Swin-T) on a residual-TVT × MD canvas. Target `cum_residual` = **cumulative mask** (P(boundary below row)); decode with row = Σprob − 0.5. Synthetic pretrain → "geo_plane" post-pretrain → real fine-tune. **Chunk re-anchoring** at inference. NNLS blend.
- **Arunodhayan (SDF)**: SDF target. **Soft-expectation decode beat zero-crossing by 1.70 ft.** Full canvas beat crops by −0.39. Equal weights beat fitted weights (nested CV shows that fitted weights overfit). "Fold-0 trap": configs that won on one fold lost on 5-fold.
- Alijs: PF + LGBM corrector. Good CV, catastrophic private (9.1), so a 3% weight.

### 5th — daimaru (0005): synthetic-data-centric CNN
- **Method**: 14 channels on a 256×768 (+48) TVT×MD image. maxvit_tiny / effnetv2_s / hrnet_w18 U-Net with an **SDF head (tanh×3) + row-classification head**. Aux head paints the GR-vs-TVT trajectory. **25 epochs synthetic pretrain → 2 epochs real fine-tune.**
- **Synthetic generator** (the key work): v1 = tw(tvt) + lateral heterogeneity δ (a GP over TVT × an OU process along MD) + correlated measurement noise (white + 2 OU). **v2 = a latent geology column at 0.25 ft**, from which *both* the typewell (smoothed and subsampled) and the lateral GR are generated through different observation operators. Realism was so high that LLMs could not tell real from synthetic.
- **Result**: synthetic-only (no fine-tune) = **private 6.34**. Fine-tuning gains 1.5 ft on CV/public but only 0.5 ft private, a sign of distribution shift. Public anti-correlated with private; CV rank-correlated. Sibling-median typewell correction. Re-inference on a larger canvas when the path hits the edge.
- **Failed**: seeds, finer MD resolution. Lost a likely 3rd place to a crash caused by a timm `img_size` argument.

### 6th — k256 (0006): bank of 91 PF candidates + attention ensembler
- **Method**: a GPU particle filter (200× faster) tuned with Optuna. Fixed-lag, then full ancestral **smoothing**. **5 GR references** (typewell, self prefix, XY neighbour, GR-similar neighbours, self-graft) × 16 PF parameter sets → 91 trajectories. A lightweight attention **candidate-curve ensembler** soft-averages the candidates per row, plus TCN + GBM legs. De-shrink gain a≈1.03.
- **Key insights**: residual autocorrelation ≈ 1 means the error is a **segment-level choice of which branch**, not row noise. Per-row tabular regression is the wrong frame. **Only decorrelated candidates help**; candidates that are 0.99-correlated do nothing. Soft averaging beat top-k selection. A GR-free physical prior injected into the PF made CV ≈ LB. Build every learned prior strictly OOF.
- **Validation**: minimise inter-fold variance ("no downswings"). Per-fold std 0.015 across re-splits.
- **Failed**: naive averaging of committed PFs (collapses to the midpoint), Viterbi/global-MAP branch choice, learned blend weights, heavy sequence models, **PF-free 2D U-Net (LB 9.46)**, synthetic pretraining (poor generator), per-category PF tuning.

### 7th — Ren & eijixxx (0007_733154): HMM + UNet refiner, agent-built
- **Method**: HMM (5.68) → learned emissions (5.30) → **refiner UNet** that takes the first-pass prediction as an input channel (5.21) → gated hedges (5.20).
- **Key trick**: a refiner fine-tuned on real OOF simply *copies* its input, because the fold net decodes its own training wells at 3.2 vs 9.3 held-out. Fix: **pretrain the refiner on ~6000 synthetic wells with fabricated mistakes** (truth + lognormal-amplitude low-passed random walk, matched to the real error distribution), then fine-tune 8 epochs on real wells.
- **Gating**: the disagreement std between two refiners, g = σ/(σ+1), gates weak auxiliary signals. "A signal useless on average can be useful exactly where your ensemble admits it is lost."
- **Runtime**: numba forward-backward and CPU/GPU overlap to survive the 9-hour limit (≈50–65 s per well).
- **Lesson**: chose v9 by public LB; local CV had the private ordering right.

### 8th — Bryansky / Chankin / yuto (0008_733281): PF ranker + synthetic U-Net
- **Andrey**: a bank of 20 diverse PFs. **Window oracle (256-MD windows) = 1.28 RMSE** vs whole-well oracle 3.06, so there is headroom in per-segment selection. Greedy bank building by oracle gain. Supervised **selector** scores candidates per segment, and the weights are interpolated along MD so the output stays smooth. Spatially grouped CV.
- **Yuto (U-Net)**: ResNet34 smp, 384×768 lattice, **column-wise CE + posterior-expectation decode**. The error is per-well dip lock-in (removing a per-well linear trend: 6.44→3.33). Synthetic generator invents the surface `u = S_real(RDP skeleton) + d` (a piecewise-linear AR(1) deviation from fold-local statistics, with 3.1% faults). Inventing TVT directly was caught by a **real-vs-synthetic domain classifier at AUC 1.0**. **decoy_prob=0.25 injects false matches at ±15 ft** (adversarial training against the aliasing period). **Keeping 50% synthetic data during real training beat pretrain→finetune** (6.6 wall → 5.06). **The pretraining seed is a lottery** (one fold 9.08 → 6.50 by re-rolling it), and the pretraining score does not predict it. Stratified + group CV schemes blended 70/30 (residual correlation 0.83).
- **Failed**: post-hoc per-well gates (CV −0.15 → LB +0.30), seed ensembles of the same pipeline (corr 0.992), row-shift TTA, savgol smoothing.

### 8th public / 86th private — Gandhi (0008_734996): classical HSMM beam decoder
- An explicit-duration **semi-Markov piecewise-linear decoder** in geo = TVT+Z space: 17 slope classes, 6 durations, beam 20, numba. **Cauchy robust emission** (ablating it costs +11.85 ft) + a GR-gradient term. **Over-tightened prior** (ρ 0.96 vs a fitted 0.82): with ambiguous evidence, lean harder on the prior. Expanding deadzone funnel. "Drill-follow" (the driller tracked the rock). Follow-gate: decode both ways and keep the better GR fit. **Decorrelated canceller**: members that are individually worse but decorrelated still improve the average. Trust regions (clip any blend move). Factorial ablation shows that sequential deltas mislead.
- **Lesson**: **neighbour-pooled ("family") typewell**: the ungated version took LB from 6.3 to 7.23, because test wells are held out *together* and so their true neighbours are missing. Fixed with a self-disabling gate. Public 5.21 but private 86th, i.e. classical tricks overfit the public set.

### 9th — Ozturk & Demir (0009)
- **Members**: autoregressive chunk CNN + BiGRU (41 lanes, re-anchored, trained on rollout-like noisy anchors); whole-well **ResNet34 U-Nets with a column softmax** (384 bins); "relief-unet" with physically re-rendered **path-relief scaling + thickness warp** augmentation; level-slope HMM; segmented beam interpreter; **posterior fusion** p_HMM·p_UNet with a 30% uniform floor.
- **Entropy-weighted TTA**: views weighted by softmax(−T·mean column entropy), 6.33 → 5.86.
- **Stack**: **banded NNLS** by distance from the anchor (different specialists near the heel vs the toe) + spread calibration. 3 fold-seeds × 5 folds (−0.15 from fold-seed averaging). Validation used chain / heldfold / strict-per-foldseed numbers. Plain NNLS had the better public LB (5.13) but the worse private.

### 10th — Can (0010): "a compass, not a map"
- PF + HMM candidates → 2D ranking U-Nets → **LightGBM selector** with tempered softmax → projection to a structural prior → TCN corrector (η=0.1) → second U-Net with a **disagreement-gated alpha**.
- **Analyses**: the error is a random walk from the anchor; the 5% worst wells carry 44% of the SSE; oracle tables per correction shape. **Retrieval test: the best of 1025 candidates = 2.60, but the objective picks 7.09.** Local discrimination (AUC 0.9) does not equal finding the best among many correlated candidates. **Seed-ensemble maths**: `MSE_K = C + (A−C)/K`, so measure pairwise diversity first. Triage of "hard wells" + any treatment always hurt.
- **CV vs LB**: a neighbour-anchoring stage gave CV −0.18 but public +0.33 (2.95σ). The cause was that hidden wells are more isolated (683 ft vs 470 ft to the nearest train well). It was dropped, though in hindsight it would have finished 9th. A public gap below about 0.10 is unreadable (paired σ 0.168 on 52 wells).

---

## Requested others

- **0020 RAFT matcher (public 3rd / private 20th)**: shared conv stem for the lateral and the typewell → transformer → cross-attention cost volume (CE-supervised to peak at the true state, weight 10) → **1D RAFT** (7-level correlation pyramid, ConvGRU, 16–24 iterations, sequence loss γ=0.8), 7.55 → 5.94. **sinh non-uniform state grid** (fine near the anchor, ±115 ft tails). **Data engine** = 3 loaders mixed live: real wells + augmentation (landing-aware anchor slide, typewell warp, ANCC shape swap, **kink injection**), "whip" synthetic random-walk drift, layer shift, all sharing a forward GR simulator (vertical mismatch field + speckle + gaps). "Looks more realistic ≠ trains better." Decorrelated legs (PF, GR-free geometry) beat a stronger correlated leg. CV correlated +0.44 with private and public correlated −0.16.
- **0023 Distributional U-Net (23rd, Kaggle Agent)**: a 19-channel state × position volume (704 positions, 257 states). Compact U-Net with 3×7 kernels and GroupNorm (1.8 M params). Loss = CE + posterior-mean regression + smoothness (+ **CDF distance** for an ordinal specialist). Synthetic stage (4–16 epochs) → real fine-tune. 17 families × 5 folds = 85 checkpoints. **Nested residual refiner** (±32 ft window; 50/50 real OOF residuals + synthetic residuals). **Candidate banks + sparse utility routers that can abstain.** Fully nested CV; CV ↔ LB Spearman 1.0 / 0.99.
- **0024 SDF U-Net (24th)**: SDF regression + soft zero-crossing, prefix painted into the image, PS-slide, RESKIN with donor GR, PF channels, disagreement-trimmed blend. **Their own post-mortem**: an SDF cannot express multimodality (one zero-crossing per column), whereas every top solution decoded a per-column distribution by its expectation. Under RMSE, the wrong mode costs 4× the posterior mean. Their vertical grid was too coarse (never ablated). Their synthetic data stayed at the augmentation level rather than the generative level. All their legs were descendants of one model (error corr 0.74), so the ensemble saturated. Route members to where they are strong instead of trimming to the median.
- **0026 Stacked UNet + synthetic pretraining (Tucker Arrants, 26th, the influential public baseline)**: 5 channels (tw GR, hw GR, **hint channel** = known path rasterised one-hot, cost volume (tw−hw)², dZ). smp U-Net with an EfficientNetV2-L/XL/L2 encoder (up to about 1B params) and widened decoder. **Column-wise CE.** **Stacked/re-fed U-Net**: stage 2 takes stage 1's softened belief plane (T=1.5) as a 6th channel and is re-fed k=3 times at inference (trained with in-graph multi-round re-feeding). **Synthetic pretraining** (real typewell column + generated laterals with faults, unconformities, noise and calibration drift): **"synthetic should not imitate real" — harder-than-real geology, cleaner-than-real matching signal** worked best. Synthetic pools are made per fold. Each seed gets its own pretraining. Augmentation: MD warp, bed warp, h-flip, **hint drop**, anchor jitter. EMA 0.997, batch 8. **7 seeds per fold** (0.2–0.6 ft gain). Equal-weight blend. The CV stratified by TVT range. Discarded a neighbour-prior model that would have scored better on private.
- **0027 2D alignment CNN (27th)**: ±96 ft at 2 ft, ConvNeXt U-Net, softmax + soft-argmax. **Decode prior that widens with distance from the anchor**, multiplied into the posterior. Piecewise-linear smoothing. Biggest gain (public 7.93 → 5.75): fine-tune against `pretrained_posterior × truth-centred weight`, which on reflection is just supervised fine-tuning after synthetic pretraining.
- **0007 HMM**: see 7th above. Also 2287 (physics HMM DP) and 0008_734996 (HSMM).
- **0013 (13th, skimmed)**: **coherent decode**. Instead of reading the field row by row, build a bank of 1536 analytic spline trajectories (held fold excluded), keep the 127 with the highest field likelihood, normalise over the whole well and take the posterior mean: 6.219 → 5.859 alone. Donor U-transplant synthetic data. Measured that the synthetic data was "too easy" (top-1 100% vs 85% real). Mixing synthetic data into fine-tuning: +0.23.

## Recurring lessons from the skim (CV vs LB, shake-up)
- The public LB (about 52 wells) was noise or **anti-correlated** with private: corr −0.57 (0024), −0.16 (0020), −0.04 across 35 resubmissions (0608), and top-8 public vs top-8 private shared zero entries (0040). Byte-identical resubmissions spread about 0.03 (0010).
- Almost every top-10 write-up says **"trust the leak-free, grouped CV"**. Teams that tuned post-hoc constants to the LB crashed (0040: public 5.80 / private 9.52; 0083: the best-public pick would have lost 1.0 RMSE).
- Effective sample size is the number of wells, not rows. The metric is dominated by a few catastrophic wells (the worst 10% carry about 66% of the SSE), so use acceptance tests that are robust to a few wells (0002) and paired comparisons.
- Anything using **neighbour or spatial information** behaves differently at test time, because test wells are held out together. The fix is to build every prior strictly OOF and add self-disabling gates.
- Learned per-well gates and routers based on "will this fix hurt?" usually failed (AUC 0.54–0.61). Bounding the move (trust region) or gating by ensemble disagreement worked better.
- Sim → real gaps: methods that leaned on physics, priors or synthetic data transferred better to private than pure GR-pattern models.

---

## Transferable to ROGII-2 curve tracing (ranked)

ROGII-1 "TVT(MD) through a TVT×MD cost image" maps to ROGII-2 "x(y) of one curve through a track image". The y axis (depth) plays the role of MD (the monotone "time" axis), and x within the track plays the role of the candidate-TVT axis. Problems shared by both: multimodality from look-alike candidates (adjacent beds there; crossing or parallel same-colour curves and gridlines here), long gaps (missing GR there; dashes, dots, overprints and occlusions here), and error that is dominated by *discrete* branch mistakes (cycle-skips there; swaps, merges and fragmentation at crossings here), not by pixel noise.

1. **Predict distributions, decode paths globally, never threshold row by row** (0001, 0002, 0009, 0013, 0023, 0024, 0026).
   - For each curve instance, output a per-row categorical distribution over x (a column-wise softmax over the track width), or a heatmap, and decode a coherent path. Options: DP/Viterbi with a transition penalty on |Δx| and on slope change, or forward-backward. The 2nd-place DP propagates `p_{k+1}(x)=Σ p_k(x')·P(Δx|x',k)`.
   - For ROGII-2 the metric matches polylines within 4 px, so the **mode path (Viterbi) is probably right**, rather than the RMSE-optimal expectation. Averaging two crossing curves gives a line between them, which is wrong. Use forward-backward posteriors for confidence and for gap/stop detection.
   - Learn transition costs, the way AnchorCNN predicts P(move | position) per pixel: a learned "direction field" that tells the tracker which way the curve continues at each pixel, which is exactly what is needed at crossings.
   - The coherent-decode idea (0013) also applies: build a bank of smooth candidate paths through the heatmap, score them globally and pick or average them.
2. **Synthetic data pretraining / continuous mixing is the single most-cited lever** (0002, 0004, 0005, 0008, 0020, 0023, 0026). For ROGII-2, render synthetic log tracks:
   - **Background**: grids (linear/log, major/minor lines), track borders, headers/text, scanner noise, paper colour, JPEG/blur, skew.
   - **Curves**: smooth random walks or real annotated polylines resampled and perturbed, in multiple colours, widths and styles (solid/dashed/dotted with realistic dash periods), with wrap-arounds/back-ups and scale-change jumps, many crossings, and curves leaving and re-entering the track. Generate them from a **latent "true curve" with observation operators** (5th place). Every synthetic image comes with perfect *instance* labels, which fixes the partial-annotation problem of the real masks.
   - Recipes: either pretrain → fine-tune (0004: 500k → 37k → real; 0005: 25 epochs → 2 epochs), or **keep 30–50% synthetic data flowing during fine-tuning** (0008: 6.6 → 5.06; 0013: +0.23; 0001 joint training).
   - **"Harder-than-real geometry, cleaner-than-real signal"** (0026). Train a **real-vs-synthetic domain classifier** to catch giveaway artefacts (0008, AUC 1.0). **Adversarial decoys**: inject the dominant confusion on purpose (0008: false matches at ±15 ft), e.g. a same-colour parallel curve a few px away, a gridline tangent to the curve, or a dashed curve crossing a solid one.
   - Make synthetic pools per fold, and give each seed its own pretraining run, because the pretraining seed is a lottery (0008, 0026).
3. **Hint channel + re-anchoring + iterative refinement** (0026, 0004, 0009, 0007, 0020).
   - Condition a tracker on the already-traced part of a curve: rasterise a one-hot "hint" of the curve so far, plus hint-drop augmentation. Then predict the next chunk and **re-anchor** chunk by chunk down the well (100k-px wells). Train with noisy anchors so the training distribution matches inference rollouts (0009).
   - A **stacked/re-fed U-Net** (belief plane as an extra channel, k=2–3 refeeds) or a **RAFT-style iterative refiner** (0020: cost-volume lookup + ConvGRU) can correct merges and swaps.
   - Pretrain refiners on **fabricated mistakes** (0007): synthetic swaps at crossings, breaks, mergers. Otherwise a refiner trained on in-fold predictions just copies its input.
4. **Candidate diversity + soft gating or ranking instead of a single decoder** (0003, 0006, 0008, 0010, 0023).
   - Generate several *decorrelated* linkings/paths (different thresholds, different decoders such as DP vs greedy vs flow-based, colour-only vs geometry-only cues). Score them with a learned selector per window (Curve-PQ is computed per 1600-row window, which matches 0008's 256-MD window oracle).
   - Measure the oracle headroom first. Beware 0010: the best of 1025 candidates was great, but the objective picked a bad one, and rerankers overfit (0002). Prefer simple, abstaining routers (0023) and trust regions.
5. **Construct a good cost image with explicit channels** (0001, 0002, 0005, 0026). Feed the network engineered channels, not just RGB:
   - per-colour distance maps (distance to each curve's reference colour, sampled from the already-traced part, like the "self-reference" typewell in 0003 and 0006);
   - gridline masks (Hough/morphology);
   - a track-boundary/zone mask;
   - a dash-periodicity response;
   - orientation fields.
   Normalise colours per image (scanner differences correspond to ROGII-1's GR gain/offset → affine colour augmentation, 0001).
6. **Represent instances: SDF / cumulative mask / per-column classification** (0004, 0005, 0024). For a y-monotone curve inside a track, a "cumulative left-of-curve" mask per curve (Lightsource) or a per-row column-classification head gives sub-pixel accuracy with soft decoding. The SDF lesson from 0024: a single SDF cannot express two candidate positions. Use a multi-hypothesis or distribution head where curves cross (MTP with 3 modes, 0004).
7. **Ensembling, TTA, seeds**: average heatmaps/logits (not polylines) across folds and seeds (7 seeds per fold in 0026; 3×5 fold-seeds worth −0.15 in 0009). Use **entropy-weighted TTA** (0009). Use physically meaningful flips only (vertical flip reverses depth; horizontal flip mirrors the track). Use equal weights rather than fitted ones (0004 nested proof, 0026). Measure diversity before investing (0010: MSE_K formula). Seed ensembles of the same pipeline can be useless (0008: corr 0.992).
8. **CV discipline**:
   - Group CV by well (and by source/batch/vendor if scans differ). Keep a fixed canonical split for all legs (0024).
   - Use a local Curve-PQ harness with breakdowns: merges, splits, misses, spurious curves per window.
   - Use acceptance tests that are robust to a few dominant wells (0002 leave-largest-out) and multiple re-splits (0003).
   - Ignore public-LB differences below the noise level.
   - Build every learned prior OOF, gate anything that depends on neighbours, and pick final submissions by CV.
9. **Runtime engineering** (0007, 0006): the 9-hour wall killed many ROGII-1 submissions. Profile seconds per well against the full hidden-set size (100k-px images), use numba/GPU decoders, and overlap CPU and GPU work. The baseline already pipelines it.
10. **Physics/priors and bounded corrections** (0006, 0008_734996, 0027):
    - Encode domain priors in the decoder: curves are continuous and y-monotone, with bounded slope except at **scale-change wrap jumps** (the analogue of faults). Priors can widen with distance from the last confident anchor (0027) and be robust to outliers (Cauchy emission, 0008_734996).
    - When a heuristic helps most wells but destroys a few, **run both arms and keep the one that fits the evidence better** (follow-gate), and clip how far any post-hoc correction can move a path.
