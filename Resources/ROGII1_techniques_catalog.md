# ROGII-1 techniques catalog (all write-ups)

This catalog covers about 65 write-ups in `ROGII1_writeups/` (the filename prefix is the private rank; 9999 means the rank is unknown) and the code in `ROGII1_top_code/`. For details on the top 10, see `ROGII1_writeups_summary.md`. This file is about breadth across all write-ups. Scores are given as CV / public / private where the write-up reports them. The metric is RMSE in ft.

Folders skipped because the clone is incomplete (only `.git` on disk): `01_ruby_github/` and `29_pavel_github/`. `23_daxiongshu_github/` is listed in INDEX.md but is not on disk.

---

## 1. Model families

| Family | Ranks (file prefix) | Role | Reported gain / note |
|---|---|---|---|
| **2D U-Net, ConvNeXt encoder** | 1 (convnext_small), 13 (ConvNeXt-T), 18 (ConvNeXt-S), 27, 4 (ConvNeXt-T, ConvNeXt V2-L FPN) | main | 1st: ens CV 4.63 → priv 5.64. 13th: ConvNeXt alone 6.219/6.364/6.931 |
| **2D U-Net, EfficientNet encoder** | 2 (b0+FPN AnchorCNN), 13 (B4), 18 (EffV2-L), 26 (V2-L/XL, L2 ~1B), 5 (effnetv2_s) | main | 26th: ResNet34 plateaus at ~7.5, EffV2-XL at ~5.1. Model scale broke the "~7.5 wall" (2055 author) |
| **2D U-Net, ResNet34 encoder** | 8 (yuto, smp), 4 (Lightsource), 26 (early) | main | Weaker than larger encoders (26th) |
| **HRNet-W18 encoder** | 5, 13, 35 (+ **U-Net++ decoder**) | main / ensemble diversity | 35th: ResNet/SE-ResNeXt/ConvNeXt were 0.3–1.0 worse for this team |
| **MaxViT / Swin / DINOv3 ViT-L** | 5 (maxvit_tiny), 4 (Swin-T), 18 (DINOv3 detection head) | decorrelated member | 18th: DINOv3 5.48 solo, raises the blend to 4.91 |
| **Compact custom 2D U-Net** (GroupNorm+SiLU, 1.8M params) | 23, connortynan (`UNet2`), 21 (8-ch emission CNN), 207 | main / emission model | 23rd core 6.19 OOF |
| **Custom 1D residual U-Net with candidate-row softmax** | 14 (`src/rogii_research/tucker_unet.py` `CompleteWellUNet` L743) | main | 30-checkpoint blend 6.405/6.110/6.313 |
| **Stacked U-Net** (stage 2 sees stage-1 belief) | 26 | main | Re-feed k=3 at inference |
| **Refiner U-Net / dilated 2D ResNet on (shift × position)** | 7, 23, 36, 19, 162 | refiner | 7th: 5.30→5.21 (needs synthetic mistakes); 23rd: 6.19→6.13; 162nd "Reader" CNN 7.87→7.585 |
| **RAFT-1D** (correlation pyramid + ConvGRU, iterative) | 20, 52, 29 | refiner / candidate generator | 20th: readout 7.55 → RAFT 5.94; 52nd: bank 8.107 → 7.913 |
| **Transformer, cross-attention to typewell** | 20 (grtx), 3 (MaxViT1D), 19 (d2m), 31 (GeoFM), 130 (pointer transformer, 449 bins), 21 (pointer, entropy-gated), 207 | main / candidate generator | 130th: 8.60→8.08. 1st: transformer backbones failed |
| **Typed Crossformer** over candidate channels | 52 | ranker/stacker | 9.147 bank → 6.36 OOF |
| **1D CNN / TCN** | 3 (dilated TCN), 22 (dTVT TCN), 51 (candidate scorers), 21 (dip-candidate scorer), 17 (1D conv → EffNet-B0), 25, 65, 131, 142 | candidate generator / scorer / leg | 51st: best single 6.2/8.2. 13th: a 1D leg ~1.4 ft weaker was the most valuable member |
| **LSTM / GRU** | 3 (BiLSTM gate), 19 (CNN+BiLSTM slope → DP), 35 (BiGRU path head), 131, 9999_734306 (BiGRU 9.22), 2055 (GRU 8.85) | gate / leg | 26th: GRU CV 7.8 vs U-Net 5 |
| **Siamese 1D CNN likelihood** | 247 (cost volume ±75 ft), 9999_734458 (E4 → PF log-lik table) | emission model | 734458: +0.065 |
| **Neural SDE / CDE path generator, flow matching, DDPM** | 78 (ALiBi + OU noise, 50 paths), 9999_733374 (flow matching 12×4 samples), 242 (DDPM failed) | candidate generator | 733374: fused generative 8.75→8.29 private. Oracle good, selection is the bottleneck |
| **TabM / RealMLP / MLP** | 242 (TabM residual on PF), 40, 131, 207, 53 (GR-likelihood MLP, spatial MLP) | residual regressor | 242nd: PF 9.65 → TabM 8.37 private |
| **GBDT (LGBM / XGB / CatBoost)** | 17 (2:1:1), 14 (abs-frame XGB), 38, 65, 83, 85, 140 (1684 features), 247, 352, 301, 2055, 557, 9999_733256 | residual regressor / gate / ranker / segment error | 17th: M1 7.09/6.31/7.83. 14th: XGB corr 0.982 with the CNN, so "diversity was illusory" |
| **Gates / routers** (ExtraTrees, XGB depth-1, BiLSTM softmax, LGBM log-error) | 3, 23, 31, 207, 14 (GateV2), 1 (`xy_safe` threshold gate) | ensembling | 23rd routed 6.13→6.07. 22nd learned routing CV −0.33 → LB +0.33 |
| **Particle filter** | 6 (GPU, 91 candidates), 8 (bank of 20), 3, 19, 20, 34, 53, 64, 76, 83, 130, 242, 608, 2055, public lineage (`301_hujile`) | candidate generator / feature source | Public PF ≈ 11 → tuned ≈ 7 (76th). Scored alone: 64th 7.39 OOF / 7.34 private |
| **HMM / exact forward-backward on (offset, rate) grid** | 7, 3, 2287 (no NN: 5.98/7.19/7.44), 34 (Tube-HMM), 130 (cell 0.0625 ft, −0.42), 21, 9999_734458 (E7), connortynan (`decode` L291) | main / smoother | 2287 gets rank 75 with pure physics |
| **HSMM / semi-Markov segment decoder** | 8 public (Gandhi), 247 (EXP051), 19 | main / candidate | Cauchy emission is critical (ablating it costs +11.85 ft) |
| **DP / transfer-matrix / Viterbi** | 109 (2nd-order DP + kriging), 38 (least-action transfer matrix), 19 (CNN-slope DP), 83 (multi-start DP), 65, 2055 (cost-volume CNN + Viterbi 8.60), 51 (beam over slices) | main / candidate | 38th: prior 9.24 → 7.165 |
| **Beam search** | 51, 65, 38 (512-beam), 3 (`beam_search` L1207 in `03_tereka...py`), public lineage | candidate | |
| **Kriging / IDW / GP / surface least squares** | 109, 20 (ancc), 35 (GPR prior channel), 2055, 207, 142 (bilinear LS + Laplacian), 247 (EXP052), connortynan kNN field | prior / weak leg | 142nd: −0.2 to −0.3 private. 11th: neighbours do nothing on isolated test wells |
| **PPO RL agent, spectral filters** | 4255 | main | 12.0 (weak) |
| **Analytic spline-trajectory bank** (1,536 cubic splines → posterior mean) | 13 | decoder | 6.219 → 5.859 |
| **OT stacker** | 19 | ensembling | Beat the convex blend OOF |

## 2. Representations, output heads, losses

**Canvas.** The dominant input is a 2D canvas: rows are candidate TVT offsets (0.25–2 ft per row, window ±64…±192 ft), columns are MD (10–32 ft per column). Channels are the typewell GR, the lateral GR, their mismatch (a cost volume), geometry and the known-prefix hint. Variants:
- 18th: rows are relative to a chord from start to end of the known Z trajectory ("single biggest lever").
- 35th: rows follow the EGFDU / TVT+Z trend, which shrinks the search range from 156→23 ft.
- 20th: a sinh-spaced grid, fine at the centre with ±115 ft tails.
- 11th, 21st, 23rd, 36th: a second mismatch image against a self-reference built from the well's own prefix. The self-reference was the better reference in 64% of wells (11th).

| Head | Who | Notes |
|---|---|---|
| Per-column softmax + CE, expectation (soft-argmax) decode | 1, 8, 11, 13, 14, 23, 26, 27, 21, 9999_733549 | Most common. 26th: binning + CE beat Huber regression. 2nd: expectation beat Viterbi/mode |
| Heatmap with Gaussian soft label | 18 (σ 8 ft), 35 (σ 1/6 px, SmoothL1 on the heatmap), 19 (σ 3) | |
| SDF | 5 (tanh×3 + row-cls head), 4 (Arunodhayan), 24, 22 (Adil) | 4th: soft-expectation decode beat zero-crossing by 1.70 ft. 24th: SDF cannot express multimodality. 131st: standalone SDF U-Net LB 16.2 |
| Cumulative mask, P(boundary below row) | 4 (Lightsource) | Decode row = Σp − 0.5 |
| Conditional move distribution + exact DP | 2 | P(dTVT \| level, col), 21 or 5 moves |
| Control points + MTP (3 hypotheses + mode prob) | 4 (James) | 35th and 557th: top-k / MTP heads collapse to one mode. 242nd: MTP selected 9.47 vs oracle 6.27 |
| Detection (coarse cell + offset regression) | 18 (DINOv3) | |
| Distribution / Gaussian NLL | 3 (GNLL Last-PS NN), 19 (Gaussian slope) | 3rd: GNLL failed for the Delta NN |
| Pointer CE over typewell bins | 130, 21 | |
| dTVT increments + cumsum | 19, 22, 31, 35 (GRU), 9999_733549 | Drift accumulates; 22nd: U-Net on dTVT collapsed |

**Losses and auxiliary terms:**
- CE on a smoothed target, plus Huber on the expected path, plus a GR-penalty `Σ p·gap` (1st).
- Sparse-neighbour CE plus a JS consistency term across 8 shifted views (9999_733549).
- CE plus a 5×CDF ordinal term (23rd).
- 14th (`complete_well_loss` L1849): soft CE 1.0, regression 0.1, slope 0.1, history 0.25, candidate prior 0.75.
- 20th: RAFT sequence L1 with γ=0.8, plus CE×10 on the cost map.
- 3rd gate: MSE + CE(best candidate).
- 52nd: masked RMSE with deep supervision.
- Robust emissions (Cauchy or Student-t) are used throughout the physics models (8 public, 34, 76, 242).

## 3. Decoding and search

- **Expectation (posterior mean)** beats mode/Viterbi almost everywhere: 2nd, 18th (Hough/DP ridge failed), 6th (Viterbi/global MAP failed), 9999_734306 (DP/Viterbi failed).
- **Exact forward DP** over a conditional move field: 2nd.
- **Exact forward-backward HMM** over (offset, rate) or (offset, dip, curvature) grids: 7, 21, 34, 130, 2287, 734458.
  - Overconfidence compounds over about 600 emissions. 21st fixes it by decimating emissions to 1 per 32 ft and adding an entropy gate.
- **HSMM / piecewise-linear segment decoders**:
  - 8-public: 17 slopes × 6 durations, beam 20.
  - 247th: EXP051.
  - 21st: piecewise-linear replay; labels are StarSteer polylines with ~15–37 vertices.
- **Beam**: 51st (dip slices with constraints), 38th (512 diverse interpretations + staged elimination).
- **Particle filter**:
  - State U=TVT+Z with an OU/AR(1) rate.
  - FFBS or fixed-lag / genealogy smoothing.
  - Many seeds (128–256) beat one big particle cloud (19th: about −0.5).
  - Score at group level, not per particle (64th).
- **Candidate banks + selection**:
  - 6th: 91 PFs plus an attention ensembler.
  - 8th: 20 PFs, segment selector.
  - 25th: 66 candidates → CNN → CRF.
  - 29th: 325 candidates.
  - 52nd: 65 channels.
  - 734458: 40 shapes × 5 datums.
  - Constant finding: oracles are excellent (window oracle 1.28; spline oracle 2.25–3.0), but blind selectors fail (733374: ≤10% top-1 vs 44% needed). **Soft averaging of decorrelated candidates beats hard selection.**
- **Re-anchoring / chunked rollout**: 4th (chunk / quarter re-anchoring), 22nd (75%-overlap rollout), 5th (re-infer on a larger canvas when the path hits the edge).

## 4. Synthetic data generators

| Rank | Generator | Mix / gain |
|---|---|---|
| 5 | v2: a latent geology column at 0.25 ft; the typewell and the lateral GR are rendered from it by different observation operators. v1: GP×OU heterogeneity plus correlated noise | 25 ep synth → 2 ep real. Synth-only gave **private 6.34** |
| 2 | 54 master typewell series; real TVT trajectories (shift + mixup) re-placed into the drilling band; GR = f(TVT) + pasted real residual or a smooth δ(TVT) + AR noise | ~620 real + 2048 synthetic per epoch |
| 4 (James) | 500k V0 → 37k V3, filtered by disagreement between a real-trained and a synthetic-trained model | about −1.5 ft |
| 8 (yuto) | Surface = real RDP skeleton + AR(1) deviation + 3.1% faults. **Decoys at ±15 ft with p=0.25**. A domain classifier caught the naive generator at AUC 1.0 | Keeping 50% synthetic during real training beat pretrain→finetune (6.6→5.06) |
| 13 | Borrow the donor's U=TVT+Z and keep the target's own typewell and geometry, then add real gain/offset/drift/gaps | 12.64→8.98 vs direct TVT transplant. Keeping synthetic in fine-tuning: +0.228 |
| 14 | Real-well augmentation: scale the future path ×U(0.65,1.45), flip sign with p=0.25, add knot noise; GR = typewell + rolled/reversed real residual (`scripts/train_unet.py` L2170, L2247) | Synthetic p=0.5 |
| 18 | "Shift" (re-render GR as if drilled s0 deeper) and "swap" (another well's typewell); noise model is a measured gain plus coloured noise | Too-clean GR hurt. Annealing the synthetic dose to 0 helped |
| 20 | 3 loaders per batch: real + warps, "whip" (random-walk funnel), "layer" (whole-well shift), forward GR simulator with a TVT-persistent mismatch field | A realistic steep-heel variant hurt |
| 21 | AR(1) dip increments (φ=0.636/100 ft), OU misalignment; calibrated so local-minima count and top-1 match real | Pretraining 12k→240k steps kept helping |
| 23 | Smooth paths through typewell GR + gain/offset/noise + gaps + **false cycles** | 4–16 epochs synthetic, then real. Refiner trained 50/50 real OOF residuals / synthetic |
| 26 | `tuckerarrants.../rogii-synth-generator.ipynb` `generate_synthetic_well_method_a_v3` L127: linear dip + 3 sinusoids; faults (p=.33, ±5–50 ft); unconformities; dip-breaks; repeated sections; GR via AR(1) offset + gain N(1,.06) + noise | 25k per fold, pretrain only. **Harder geology and cleaner matching than real**; closing the stats gap hurt |
| 7 | Synthetic *mistakes* for the refiner: truth + low-passed lognormal random walk | Fixes a refiner that otherwise copies its input |
| 27 | Own trajectory + borrowed drift shapes + prefix residual noise | Public 7.93→5.75 |
| 24 | RESKIN (donor GR registered by Gauss-Newton), PS-slide | Says augmentation-level synthetic data was its limit |

Failures:
- 6th: a poor generator.
- 1st: two-stage sim→real was worse than joint training.
- 2055: 5 attempts; its simulator was "too realistic".
- 22nd: donor relocation gave ±0.
- 207th: VAE synthetic data.

## 5. Ensembling, TTA, seeds, stacking

- **Seeds**:
  - 26th: 7 per fold, 0.2–0.6 ft gain.
  - 14th: CV = a + b/n, asymptote reached at about 30–58 checkpoints.
  - 8th: same-pipeline seeds correlate 0.992 (useless).
  - 65th: seed averaging hurt blend value.
  - 8th: the pretraining seed is a lottery (one fold 9.08→6.50).
- **Folds/splits**: 3rd uses 5 GroupKFold splits × 5 folds, which gave −0.067 private.
- **TTA**:
  - 2nd: MD-phase TTA, 8 shifts × 2 resolutions.
  - 18th, 35th, 4th: vertical flip.
  - 26th and 8th: TTA / row-shift TTA failed.
- **Blending**:
  - Equal or fixed weights beat fitted weights: 4th, 26th, 2055 (frozen 7.64 beat refit 7.69), 242nd (learned gates gave nothing).
  - NNLS / ridge on OOF: 4, 22, 131, 733374.
  - DCT-band residual fusion: 25th, and `25_gufanmingmie.../candidate-path-ensemble-with-residual-correction.py` L428.
- **Inclusion rules**:
  - 65th: keep a member if RMSE_c·ρ < RMSE_blend.
  - 9999_734306: a member with residual corr ≳ 0.75 adds nothing.
  - 6th: only decorrelated candidates help.
- **De-shrink gain** of about 1.03–1.15: 6th, 65th, 130th, 557th, 301st.
- **Disagreement-modulated hedges**: 7th (σ/(σ+1)), 65th (×0.95–1.03 by decile), 22nd.

## 6. Validation and LB lessons

- **Public LB was about 52 wells**, with bootstrap σ ≈ 0.9–1.1 ft. Correlation of public with private:
  - 608th: −0.04
  - 557th: −0.32
  - 24th: −0.57
  - 22nd: −0.69 in the endgame
  - 40th: +0.2
- **CV correlated with private**: 0.84 (22nd), 0.93 (2287), 0.955 (131st), 0.991 (23rd).
- Teams that climbed picked on CV: 11th (public ~1240 → 11), 2287 (public 2287 → 75), 2055 (→158), 64th.
- Teams that crashed fitted public constants: 40th (public 40 → private ~2000), 22nd (public 2 → 22), 31st V171 (5.74 → 7.78).
- **Gates that worked**:
  - Paired well-bootstrap P(gain)≥0.9: 14th, 734306, 256.
  - Leave-largest-contribution-out: 2nd.
  - Improve every difficulty tier: 17th.
  - Do not worsen median per-well RMSE: 21st.
  - Minimise inter-fold variance: 6th.
  - Develop on folds 0–1, confirm on 2–4: 29th.
- **Fold-0 trap**: single-fold screening overstated gains 5.6–11× (65th, 4th).
- **Error structure**: per-well datum + dip ≈ 75–80% of squared error; removing a per-well line → 3.2 (14th, 2055, 733374). The worst 10% of wells carry about 55% of SSE. **Errors are segment-level branch choices / cycle skips** (~7.5 ft jumps vs a 12.5 ft repeat; 2287), not row noise.
- **Spatial neighbour features**: strong in CV but near-useless on isolated test wells (11th, 26th dropped them yet they were in its best private subs, 301st reversed).
- **Leak traps**: 40th, 9999_733256.
- **GPU nondeterminism** changes PF candidates (29th).

## 7. Failed ideas (cross-write-up)

- Transformer backbones in place of CNN encoders (1st). Bigger attention model (2055: 9.70 vs 9.23).
- Viterbi/mode decoding instead of expectation (2nd, 6th, 18th, 734306).
- Reranker/GRPO over a large rollout bundle (2nd). Learned rankers or selectors in general (8th post-hoc gates, 78th, 242nd, 733374, 734458, 2287).
- Unconstrained refiner on candidates (3rd). A refiner trained on real OOF only copies its input (7th).
- PF-free 2D U-Net without a good generator (6th: LB 9.46). Standalone SDF U-Net (131st: LB 16.2). 2D heatmap U-Net with no synthetic data (142nd).
- Multi-trajectory / top-k heads collapse (35th, 557th). CE-only or mixup to force multimodality (18th).
- Raw GR / learned matching / GR-denoiser inputs (18th). Self-training (18th). Test-time training (207th leaked; 2055).
- Prefix self-calibration of the GR: >1 ft on public, but it hurt offline (38th, 65th, 53rd).
- Spatial level snapping (608th: 13–17 RMSE). Replacing the trend with the neighbour slope (608th: 115).
- Per-well adaptive weights or routing (557th, 22nd, 734306, 544th "routing wall").
- Fitting about 20 constants to the public LB (40th).
- Learned emissions through a differentiable forward-backward: ≈ the hand-built version (733374).
- MD-warp augmentation (130th), PixelShuffle / BAN / auxiliary tasks (26th), finer MD resolution (5th), bigger models / higher resolution (1st).
- Synthetic data "too realistic" or too clean (2055, 18th, 26th). Naive TVT-invention synthetic data (8th, AUC 1.0).

---

## 8. Adopt for ROGII-2 (scanned well-log curve tracing → polylines, Curve-PQ)

ROGII-2 context:
- Each curve is y-monotone: x(y) is a function, with 0% backtracking.
- 69% of wells have crossings.
- About 1/3 of curves share a colour with another curve in the same well.
- About 10% of images are binary or palette scans.
- The metric tolerates ±3 px.
- Losses come mainly from fragmentation and merging.

The problem maps cleanly onto ROGII-1: **one categorical over x per image row, per curve**. Ranked by expected value:

1. **Per-row softmax over x per curve + expectation decode** (1st `0001`, 13th, 26th, 8th yuto; 14th code `tucker_unet.py` L1943/L3074). ROGII-2 form:
   - A U-Net with an encoder (ConvNeXt-S/EffV2) outputs K curve-slot logit maps of shape H×W.
   - Apply a softmax along x for each row and slot; the target is a Gaussian at the true x with σ≈1.5–3 px.
   - CE plus Huber on the soft-argmax x. Monotonicity is built in, so there is no fragmentation by construction.
   - Add a per-row "present" logit to handle the curve's start and end.
2. **Exact DP / forward-backward per curve over the per-row distribution, with a smoothness transition** (2nd AnchorCNN `0002`, 21st, 130th, 2287).
   - Predict P(Δx | x, y) with ~±8 px moves, then run forward-backward to get the posterior mean.
   - This is how to get through crossings: the transition prior carries the curve's slope through the crossing (momentum state, as in the HMM (offset, rate) state).
   - Use the posterior mean, not Viterbi (2nd, 6th, 18th). Under ±3 px tolerance, a Viterbi variant could be tested only for sharp kinks.
3. **Synthetic renderer with a latent truth and separate observation operators** (5th v2, 8th decoys, 23rd false cycles, 26th "harder than real").
   - Generate monotone polylines (piecewise-linear, as in ROGII-1 labels, 21st / 733374) with forced crossings and same-colour pairs.
   - Render them through scan operators: grid lines, palette/binary quantisation, JPEG, blur, dashes, gaps.
   - **Decoys**: add near-parallel distractor strokes of the same colour (8th, decoy p=0.25).
   - Keep about 50% synthetic data in real training (8th, 13th: +0.228) rather than pretraining and then fine-tuning.
   - Check realism with a real-vs-synthetic domain classifier (8th).
4. **Slot assignment across crossings, solved jointly**. Run a multi-curve DP or a Hungarian match between slots per band of rows, with a crossing-aware cost on slope continuity. This combines the 6th/3rd idea (choose among decorrelated hypotheses by segment) with the 2nd (conditional move field).
   - Same-colour curves: give the model **instance-conditioned inputs**, i.e. a "hint" channel marking the curve's seed point or start (ROGII-1 known-prefix hint channel: 26th, 23rd, 1st). The model then traces *that* curve.
5. **Stacked / refiner pass with synthetic mistakes** (26th stacked U-Net with belief plane; 7th refiner pretrained on fabricated errors; 20th RAFT-1D iterative).
   - Feed the first-pass trace back in as a channel.
   - Train the refiner on GT perturbed by low-passed random walks and slot swaps at crossings, so it learns to fix merges and swaps instead of copying its input.
6. **Augmentations that preserve the row structure** (1st, 18th, 2nd):
   - Colour/palette remap and binarisation (the analogue of GR affine aGR+b, forcing shape over value).
   - Horizontal flip; vertical crop/stretch; MD-phase-style TTA (shift the image by a few px, average).
   - Channel masking.
7. **Ensembling**: equal-weight average of the per-row distributions across 3–5 folds × 2 backbones, before decoding. Seeds have diminishing returns (14th, 26th).
   - Keep a decorrelated "lineage" member: a classical colour-tracker plus DP (13th 1D leg; 6th "only decorrelated helps").
8. **Validation discipline**: GroupKFold by well; paired bootstrap gate P(gain)≥0.9 (14th); "leave-largest-contribution-out" (2nd); report per-difficulty tiers (crossing / same-colour / binary) and accept only changes that do not worsen any tier (17th). Do not trust a small public LB (22nd, 40th, 557th).
9. **Low priority / avoid**:
   - Learned rankers over large candidate bundles (2nd, 733374).
   - MTP / top-k heads, which collapse (35th, 557th).
   - SDF heads, which lose multimodality at crossings (24th).
   - Transformer-only backbones (1st, 26th).
