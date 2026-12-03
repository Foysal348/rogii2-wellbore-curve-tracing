# PhysioNet ECG Digitization (2025) and Benetech: lessons for ROGII-2

Sources: 25 ECG write-ups in `Resources/ECG_digitization_writeups/` (1st–15th, 17, 21, 24, 26, 27, 51, two 97th, 98th; every line read). 7 Benetech write-ups in `Resources/Benetech_writeups/`, kept because they mention line extraction. Code in `Resources/ECG_digitization_code/`. ECG metric: mean SNR in dB. The winning score was about 23 dB private.

## 0. How ECG differs from ROGII-2 (read this first)
- **ECG has a fixed layout.** It has 4 rows (3×4 leads plus a lead-II rhythm strip). Every solution rectifies the page to a canonical template (stages 0 and 1, from hengck23's public notebook). Then output channel k is always row k. There is exactly **one curve per channel per column**, so ECG has **no instance problem**. Overlap only happens when a tall QRS spike reaches into the next row.
- **ROGII-2 has a variable number of curves per track, and they cross.** About 69% of wells have crossings, and curve identity is not fixed. The parts of ECG that transfer directly are the **curve codec and decoding**: sub-pixel per-column (for us, per-row) localisation, the losses, resolution, gap filling and TTA. The instance and crossing problem needs the conditioned / "target vs others" ideas from the 7th, 9th and 24th places (section 3).
- **Axes swap.** ECG signals are y = f(x), with one value per column. Our curves are y-monotone, so they are x = f(y), with one value per **row**. Wherever ECG does softmax over H per column, we do softmax over W per row.

## 1. Per-solution summary

| Place (private dB) | Model / encoder / input | Curve representation | Separation of signals | Decoding / post-proc | Aug / synthetic | Measured gains |
|---|---|---|---|---|---|---|
| **1st** (≈23.0; best single 22.75) | Encoder only (convnextv2 tiny/base, effnetv2-m, hgnetv2-b6, mambaout, caformer, inception_next). Input 5056×1280 or 2528×1280, grey plus coordinate channels. Head: features split by height into 4 bands → **direct regression** to 4×10k–20k values. 10-model ensemble. | Direct per-column value regression (SmoothL1) | Fixed 4 height bands (layout). Showed that crossing V3/II is still predicted correctly. | Middle N outputs, `scipy.signal.resample` (FFT) beat linear (+1.6 dB on one image). Lead II fusion, Einthoven blending. | Blank synthetic ECGs (to suppress hallucination), GT jitter, moiré, flare, overlaid non-rectified images. | TTA (gamma 0.9/1.0/1.1, crop/resize): **+0.07**. Einthoven: **+0.06**. Rectify from high-res source: 21.27→23.83 dB on 1 image. |
| **2nd** (23.27) | U-Net, timm encoders (EffNet-B6/B7/V2-M/L) plus hengck CoordUnetDecoder. Whole image 1280×5600. "Series" 2.5D model: 4 row-crops of 480×5600 with a shared encoder and **cross-row feature fusion** (conv2d / conv3d) in the skip paths. | **Sparse mask, at most 2 px per column**: the label is split between floor(y) and floor(y)+1 by the fractional part, i.e. a sub-pixel soft label. | Channel per row. The series model shares phase information across rows and fills occluded regions. | Per-column weighted mean of the probabilities (the code is 10 lines; it is in the write-up). FFT resample. hflip TTA. | Light: brightness, shadow, blur, CoarseDropout, ToGray, hflip. Some synthetic data (marginal). Replaced GT with the original 500 Hz PTB-XL. | 500 Hz GT replacement: single fold **21.67→22.49**. Series > whole (+0.3–0.5). BCE pos_weight 20, 50 epochs, bs 4, AdamW 5e-4–1e-3, gradient checkpointing. |
| **3rd** (≈22.9) | U-Net decoder plus ConvNeXtV2-tiny / HRNet-w32 (also EffNetV2, ResNet34 tried), CoordConv, 4352×1696 (2× width). | **1-px-wide mask** (Gaussian-blurred soft labels did *not* help). Trained to "overfit" so lines come out thin. | Channel per row | **Parabolic sub-pixel** around the argmax, δ=(yL−yR)/(2(yL−2yC+yR)), clamped to ±0.5. Confidence < 0.15 → PCHIP interpolation. FFT resample. TTA: h, v and hv flips. Ensemble at the signal level (better than averaging probabilities). | Very heavy: GridDropout, CoarseDropout, Perlin dirt, MotionBlur, Downscale, JPEG, noise, ToGray, HSV, shadow, small Elastic, h/v flip. | Mask width 2200→4400: mask round-trip SNR **24.2→31.2 dB**. Ranking: ConvNeXtV2 > HRNet > EffNetV2. BCE pos_weight 10, bs 2, 30–40 epochs, lr 1e-4. |
| **4th** (22.69) | Grid-index rectification. Each segment is resized to 800×800 and holds 4 stacked signals. U-Net with an **asymmetric decoder** (2D upsampling to 1/8, then width-only) → mean over H → 1D conv regression. Auxiliary seg head. Backbones: EffNet-B6/V2-M/L, ResNetAA101 (pretrained FCMAE for the grid stages). | Direct regression plus auxiliary per-lead segmentation | 4 stacked inputs share information; height-attention pooling variant (one learned query per lead) | Weighted **median** ensemble: 22.69 vs mean 22.37, more robust to spikes. | PTB-XL and CODE-15% rendered with ecg-image-kit (gives per-lead masks for the auxiliary task). | Median over mean: **+0.3**. SNR-shaped loss. |
| **5th** (22.63) | Keypoint U-Net for 2,422 grid points (ConvNeXt-S, 2048²). Then crop each lead with **piecewise local homography (K=16)**. Lead U-Net with dual encoder: **VGG19 (stride-1 fine features) + CoaT-Lite-M / ConvNeXt-L**. 6-block decoder down to stride 1, LayerNorm+GELU. Input 1024×1024 plus a grey blank-template channel. | **Column-wise 1-D Gaussian heatmap** (σ=2 px, sigma grows with local slope). Softmax over H per column, **column-wise JSD loss**. | One lead per crop; the crop is padded wider so errors stay inside. | **Plain per-column argmax (+0.5 px)** at inference (verified in the notebook; the DSNT expectation head exists but is not used for decoding). Models are ensembled 0.7/0.3 at the signal level. A "TALL" model replaces values only where \|pred\| > 3.195 mV. | Grid-keypoint offset noise (σ=0.4 px) is the only augmentation that helped. Photometric augmentations p=0.1. ~70k steps, effective bs 8, EMA 0.999. | Ablation (repo `docs/ABLATION_STUDY.md`, read fully): JSD 22.90 > CE 22.88 > BCE 22.72. σ 1.5–2 best (σ 6: 22.35). Adaptive σ +0.07. **Input 512→1024: +0.67**. Encoder stride 4→1: +0.29. Decoder width [128..32]→[320×4]: **+0.50**. DCNv2 +0.18. Lanczos warp ≫ nearest (+1.05). K=16 vs K=4 warp +0.19. Template channel +0.12. CoaT best backbone (23.38 vs ConvNeXt-S 22.87). |
| **6th** | hengck stage 2 with a **soft-argmax head**: 1×1 conv → softmax over H (T=0.5) → expected y → mV, trained on the signal directly. | Soft-argmax regression | Channel per row | FFT resample (`resample_torch`) | – | Output length 2560→5120: **21.36→22.20**. hflip TTA +0.16. 150 epochs +0.07. |
| **7th** (22.48) | Lead detection/segmentation model (13 classes, trained on synthetic data, coarse 512² masks) → crops. Digitizer A: MaxxViTv2-nano, mean-pooled over H, then a 1D U-Net decoder; **5-channel input = RGB + target-lead probability + max of other leads' probabilities** (coarse region priors, see 5b). Digitizer B: ViT-S DINOv3 with a linear patch-to-pixel head, progressive width 896→3584. Muon optimizer. | Direct per-column regression (SNR loss / MAE) | **Target/other conditioning channels.** This is what handles overlapping leads (most relevant to our crossings). | OOD detector (ArcFace embeddings) masks the in-distribution model: 22.10→22.48. | Modified ecg-image-kit: backgrounds (DTD textures), shadows, colours. Text overlay. | min-crop-size fix +0.2–0.3. Muon ≫ others. |
| **8th** (22.03) | Three pipelines (EffNetV2B1-UNet / DINOv2-base / ResNet34-UNet). Input 1632×4480. DINOv2 output **1694×8792 (2× input width, 4× output)**. | Seg plus **CoordLoss**: softmax over y per column with a local Gaussian CE target (separate head from BCE seg) | Channel per row. **y-clustering** of the seg output to fix lead mix-ups. | top-k (k=10) softmax expectation: +0.28 vs argmax. Low-confidence (CI > 0.4 mV) → interpolate: +0.13. Top-hat sharpen +0.04. Edge fix +0.05. Signal-aligned ensemble +0.6. | 175k synthetic images (unsplash backgrounds, stains, wrinkle shading, B/W scanner simulation). Synthetic pretraining only +0.17 dB for 2 GPU-days. | **CoordLoss +1.0 dB** (two people found this independently). Wide output resolution **+4.1 dB**. Flip TTA +0.28, 2 models/orientation +0.18. Sharp 1-px GT masks better than blurred. Training on rectification errors acts as augmentation. |
| **9th** (21.92) | ALIKED+LightGlue homography, grid U-Net, piecewise affine. U-Net ResNeSt-14d. Per-lead crops 600×491 with xy positional channels. W expanded 6× → per-column logits over y. **Two soft-expectations (top-biased / bottom-biased) plus a gate**. | Per-column softmax expectation, SNR loss plus L1 | **3-class seg: background / target / non-target signal** | 4-flip TTA: +0.15–0.2 | Synthetic PTB-XL pretraining (21k images) | Synthetic pretraining **+1.0**. Type-specific finetune +0.2 |
| 10th | YOLOv12 keypoints, line-index U-Net rectification (18→21 dB), 16 lead crops 640×984 | Mask + vertical argmax | crops | – | aug on type 0001 | rectification 18→21 |
| 11th | ConvNeXt-L, multi-scale input | – | – | – | – | SNR loss **+1.6**. ResNet34→ConvNeXt-L +0.6. Einthoven hurt. |
| 12th | Seg U-Net + learnable warp field + 1D CNN regression + learnable resampler (convnext DINOv3) | seg → regression | per-lead crop, ±1 neighbour context | – | keypoint noise aug | resampling phase matters (21.49 vs 20.1) |
| 13th | U-Net EffNet-B3 1280×5600 → **differentiable centroid** → 1D ResUNet refiner. E2E training: L1 + SNR. | soft centroid | channel per row | resampling-method ensemble | hflip **+0.6** | BiLSTM refiner −0.9 vs ResUNet |
| 14th (21.37) | HRNet-W48, CoordConv decoder, RGB skip, PixelShuffle, GroupNorm, bs 1 at 1696×4352 | BCE pos_weight 10 | per row | softmax-y centroid | segment-type-specific degradations | **Resolution +2.9**, HRNet +2.7, full data +0.1, hflip TTA +0.27 |
| 15th | ResNet18/34d U-Net, full plus half-width crops | mask | per row | NaN fill, beat-phase imputation | heavy geom + photometric | – |
| 17th | SIFT homography, grid seg, 512-window sliding segmentation; regression model squashes H → transformer with RoPE → soft-argmax | seg → soft-argmax | – | – | pretrained on GT masks (30 dB oracle) | – |
| 21st | hengck baseline. 2× width best (vs 2×2, 1×4, 1×8). Grid-point refiner CNNs (0.146 px error). | **2-pixel soft labels** (sub-pixel) | per row | weighted average in a ±100 px window around the argmax | – | – |
| 24th | ConvNeXt-B U-Net, **height attention (softmax over y) → 1D regression**. Cross-row refiner with a **Gaussian guide channel from the previous prediction**. | regression | rows cropped individually; refiner sees all rows | – | synthetic pixel-perfect GT | "Regression > segmentation" for them |
| 26th | ResNet34-UNet 1696×4352; phase 2 adds differentiable soft-argmax with L1+L2 | seg → soft-argmax | per row | prob-level ensemble | 20k synthetic | – |
| 27th | public models only | – | – | **pixel→series redesign +1.3 dB**: quadratic sub-pixel, NaN-then-interpolate instead of baseline fill, confidence-aware despike, SavGol. Learned 1D refiner +0.4–0.6. | – | – |
| 51st / 97th / 98th | public models | – | – | Gaussian blur before argmax, interpolate gaps instead of zero (big), per-source preprocessing. **Recolouring B/W grid lines red: +1.0 CV on B/W types.** Moiré bilateral filter +2.1 CV. | – | – |

Benetech (charts): the winners were image-to-text models (DePlot/MatCha) for lines, and detectors (YOLOX) for scatter points. Only the 7th and 13th places segmented line pixels (U-Net / U-Net++ EffNet-B5) and then projected onto ticks. **Not relevant to tracing crossing curves**, apart from "segment, then sample".

Hardware and time notes: 2nd and 14th used batch size 1–4 at about 1.3k×5.6k with gradient checkpointing and AMP. 8th: RTX 5090s, 2 GPU-days for synthetic pretraining. 17th: one RTX 4080, about 10 h. 26th: 4×4090. Inference about 70–90 min on 2×T4.

## 2. Consensus findings (largest measured effects first)
1. **Output resolution along the curve's free axis.** Widen 2× input / 4× output: +4.1 dB (8th). Resolution +2.9 (14th). Mask 2200→4400: +7 dB oracle (3rd). 512→1024: +0.67 (5th). Our analogue: the axis the curve moves along is **x (width)**, and τ=4 px. Run the decoder at stride 1 in x, never lower than native.
2. **Per-line distribution loss instead of plain BCE.** Softmax over the free axis plus a Gaussian / 2-px soft target (CoordLoss, column JSD/CE): +1.0 dB (8th, measured twice). JSD > CE > BCE (5th). Soft-argmax heads (6th, 13th, 26th).
3. **Sub-pixel decoding and gap handling.** Parabolic or top-k expectation instead of argmax (+0.28). Low confidence → NaN → interpolate instead of a default value: +1.3 dB together with the despike (27th), +0.13 (8th), "massive" (51st).
4. **Thin, sharp GT** (1 px, or 2-px split by the fractional part). Blurred or thick masks were worse (2nd, 3rd, 8th, 27th). Tune σ≈1.5–2 px for heatmaps.
5. **Flip TTA:** +0.15–0.3 everywhere. hflip as a training augmentation: +0.6 (13th).
6. **Strong high-res encoder and wide decoder:** HRNet / ConvNeXtV2 / CoaT, decoder channels [320×4] (+0.5), plus a stride-1 fine branch (VGG19) or RGB skip to the head.
7. Synthetic pretraining: +1.0 (9th). Only marginal for 2nd and 8th once real data was plentiful.
8. Training with **geometric jitter of the conditioning** (keypoint noise 0.4 px, old rectifier): small but consistent gains.

## 3. How ECG separated overlapping signals (the crossing analogue)
- **7th: conditioning channels.** The input is RGB + P(target lead) + max P(other leads). The model regresses only the target curve. They reported this as what made overlapping crops robust.
- **9th: 3-class output** (background / target / non-target). The model learns to suppress the other curve, plus top/bottom-biased expectations with a gate for ambiguous columns.
- **24th: guide channel.** A Gaussian (σ=15 px) is drawn around the previous prediction and fed as an extra input. A refiner predicts a residual, and cross-row attention fixes inconsistencies.
- **8th: y-clustering** of seg masks to fix channels that grabbed the wrong lead.
- **2nd: series model** shares features across rows, so the model recovers peaks hidden by artifacts.
- **4th: height-attention queries**, one learned query per lead pooling over H. This is a DETR-like slot per curve.

## 4. What to copy for ROGII-2 (ranked recipe, aimed at 0.85+ fast)
Goal: never fragment a curve. In ECG, fragmentation is impossible by construction, because the network emits exactly **one value per column per curve**. ROGII-2 should get the same property: one x per row per curve instance, over the curve's y-extent.

1. **Represent each curve as x(y) and decode with a per-row softmax ("CoordLoss / column-JSD", with rows and columns swapped). Expected impact: largest (fixes fragmentation directly).**
   - For each curve instance, the target is a 1-D Gaussian over x in every row it covers (σ≈1.5–2 px, larger where |dx/dy| is large, as in the 5th place's adaptive σ). Train with softmax-over-W + CE/JSD, masked to the curve's y-range, plus a small BCE "present" logit per row for start/end.
   - Decode with top-k (k≈5–10) expectation or parabolic refinement. Rows with low confidence get NaN, then linear interpolation, then a confidence-aware median despike (27th). The output is a continuous polyline per instance, so there are no fragments.
2. **Get curve instances by conditioning, not by linking (7th/9th/24th). Expected impact: large on crossing wells (69%).**
   - Stage A: a high-res binary curve-pixel segmentation (thin soft labels, BCE pos_weight 10–20) plus a **seed head** (heatmap of curve starts at the top of each 1,600-row window or at curve tops, as in 5th-place keypoints).
   - Stage B, the tracer: input = image + seg prob + a **guide channel** (Gaussian strip around the seed, or around the previous window's x for that curve) + optionally max(other curves' guides). Output = per-row softmax over x for *that* curve (recipe 1). Train it with "target vs others" (the 9th's 3-class auxiliary output) so it learns to stay on its own curve through crossings. Colour is optional, which suits the 37% binary images.
   - Alternative if you want a single shot: K learned queries pooling over the feature map (the 4th place's height attention, transposed) → K per-row distributions plus an existence logit, trained with Hungarian matching. This is closer to DETR. It is riskier but needs one pass.
3. **Resolution and architecture. Expected impact: big (+several pts in ECG).** Keep full native width in x. The decoder ends at stride 1 (extra decoder blocks, or a VGG19 / RGB-skip fine branch). Use a wide decoder (≥256 channels in the late blocks) and CoordConv (append x,y to each decoder block). Use HRNet-W32/48, ConvNeXtV2-tiny or CoaT. Use the asymmetric decoder (upsample only along x after 1/8) to save memory along y, and tile y in 1,600-row windows. Gradient checkpointing + AMP, bs 1–4. Train on full-width crops.
4. **Thin sub-pixel GT and 2-px split labels for the seg head. Expected impact: medium.** Rasterize the GT polyline at 1 px, putting weight (1−f, f) on floor(x) and floor(x)+1. Do not use thick or blurred masks. Check the mask→polyline round-trip score as an upper bound (2nd/3rd/27th all did; the 27th found their GT construction was the bottleneck).
5. **TTA and ensembling at the polyline level. Expected impact: +1–3 pts.** hflip TTA (flip x, then un-flip the predicted x). Optional vflip, with a monotonicity check. Averaging logits was slightly better than averaging decoded values (8th). Use a weighted median across models for robustness to spikes (4th). Align instances (Hungarian on mean x) before averaging.
6. **Augmentation and synthetic data. Expected impact: medium, helps the binary/palette 37%.**
   - ToGray / binarize / palette-quantize (simulates B/W), JPEG, downscale, blur, CoarseDropout (thin) to simulate gaps, Perlin dirt, shadows.
   - hflip with label flip.
   - Small elastic/grid distortion (keep it small; 8th and 5th found heavy geometric augmentation harmful for the final digitizer).
   - Synthetic renderings of random y-monotone crossing curves on log-grid backgrounds for pretraining (+1.0 in the 9th place). Include **blank tracks**, which stop the model hallucinating curves (1st).
7. **Post-processing:**
   - Enforce y-monotonicity by construction (one x per row).
   - Light SavGol smoothing on x(y). Top-hat sharpening was only worth +0.04 in ECG.
   - Clip to the track bounds.
   - Do not "fill with default x" anywhere; interpolate instead (the biggest cheap win in ECG, +1.3 dB).

Training defaults that worked repeatedly: AdamW lr 1e-4 (5e-4–1e-3 for bigger batches), cosine, EMA 0.995–0.999, 30–80 epochs, BCE pos_weight 10–20, gradient clipping 1.0. The 7th place found the Muon optimizer clearly better.

## 5b. Code-verified details (second pass: corrections and additions)
- **7th (overlapping leads): what the conditioning channels really are.**
  - The lead model (`det2.py`) is a U-Net plus a YOLO-like box head. It is trained only on **synthetic ecg-image-kit pages**. The per-lead masks come from the plotted pixels, max-filtered 5×5 and then dilated 5×3 (`gen_ecg_image_from_data.py: generate_segmentation`). They are predicted at **512×512** and bilinearly upsampled.
  - Channels 4 and 5 of the digitizer input are therefore **coarse "which lead owns this region" probabilities**, not sub-pixel traces. The crop box is the lead box ×1.05 wide and ×1.3 tall, so neighbouring leads do appear in the crop.
  - The digitizer (`models/digi.py`) is a MaxxViTv2-nano encoder with features **mean-pooled over height**, then a 1D U-Net decoder and a 1D head. Output length is 2×W.
  - Loss is `SNRLossV2`: an SNR loss after the optimal vertical shift, which matches the metric.
  - Training: 5 progressive stages with width 1248 → 3072 → 5120 → 5888 → 8704 (height 320–384). vflip with sign inversion is used from stage 3. 250 epochs, 35–40 h per model on A100/H200, EMA. The training data is only the competition images.
  - Inference: 4-way flip TTA (vflip multiplies the output by −1).
  - Harshit's ViT: DINOv3-S at 336×3584, a linear head maps each patch to 16×32 pixels, **mean over height** gives the 1D signal, hflip TTA.
  - Lesson for ROGII: **a coarse ownership prior plus "the rest" is enough to pick the right curve among overlaps**. The precise position is then regressed by a model that collapses the free axis.
- **6th:**
  - A **from-scratch U-Net**: 8 levels, dims up to 320, InstanceNorm and LeakyReLU, residual 1×1 skips. It starts from the author's own earlier weights, not ImageNet.
  - Head: a 1×1 conv, then softmax over H (T=0.5), then soft-argmax.
  - Loss: SNR + multi-resolution STFT + L1 on first differences. There is **no pixel supervision at all**.
  - The input image is FFT-resampled along W to 5120.
  - 8-GPU torchrun, bs 1, lr 5e-4, 100–150 epochs, RTX 3090 class.
  - README ablations: the query-attention head was worse (21.91 vs 22.25). Extra synthetic data was worse (22.03 vs 22.25). Output length 10250 was worse than 5120 (21.6 vs 22.2).
- **14th:**
  - The final config trains **pixel BCE only** (pos_weight 10, rasterized 1-px line), with regression, SNR and JSD losses all disabled. GroupNorm, decoder dropout 0.1, 80 epochs, bs 1 at 1696×4352, EMA 0.999.
  - Head: concat of [decoder features, y-coord, RGB input] → 2 conv → 4 channels.
  - Decoding is argmax with an **envelope trick**: take the top-most argmax when the curve is above the baseline and the bottom-most when below, which keeps spike extremes. Columns with max prob < 0.1 fall back to the baseline.
- **2nd:**
  - The rectified image is resized so that **1 px = 1 output sample** (width 5600 for 5000 samples).
  - The whole and series models are averaged **at the probability level** with hflip TTA, then decoded by the per-column weighted mean.
- **3rd:**
  - The submitted decoder uses parabolic sub-pixel plus **linear** gap interpolation (PCHIP is commented out), and an FFT resample.
  - 5 folds per architecture are averaged at the signal level, with weights 0.5 / 0.3 / 0.2 for ConvNeXtV2, ConvNeXtV2 and HRNet.
  - 4-flip TTA is applied only to the first model.
  - Augmentation (`utils/augmentation.py`): GridDropout/CoarseDropout p 0.2, fast Perlin dirt p 0.3, a degradation OneOf p 0.5, a colour OneOf p 0.5, Elastic p 0.1, h/v flip p 0.5 each.
- **4th losses:** `SimpleSnrLoss` with per-channel offset correction, plus `MeanMatchingLoss` (weight 0.01). Huber+SNR and uncertainty-weighted SNR variants exist. `MultiComponentWaveLoss` combines L1, first and second differences, multi-scale L1 and STFT magnitude.
- **5th model:** `SignalHeatmapModel` with an optional stem-stride change, a column softmax activation, and a ColumnDSNT regression branch. Segmentation-head bias is initialised to a prior of 5e-3.

Effect on the recipe:
- Recipe 1 is unchanged. The 8th place's measured +0.28 for top-k expectation over argmax still stands, but note that the 5th place got 22.6 with plain argmax.
- Recipe 2 is **strengthened and simplified**. The 7th place shows the conditioning prior can be coarse: a low-resolution ownership mask or band, not a precise trace.

## 5c. Third pass (remaining code and notebooks read in full): additions
- **14th:**
  - The training config includes a `SYN` segment, so synthetic ECGs *are* used. Each synthetic sample is degraded with a randomly chosen real image-type profile, picked through cluster to segment mapping ("augmenter_cluster").
  - `train_split` is 1.0 (no validation).
  - The dataset rasterizer defaults to 2 px thickness, but the final config sets 1 px.
  - Rectification runs at high resolution (3116×4032 for training, 3024×4032 at inference). The image is then cropped and resized to 1696×4352.
  - Inference: hflip TTA at the logit level; Einthoven correction applied to I and III only.
  - Augmentations are segment-aware profiles (`SEGMENT_AUGMENTATION_PROFILES`). For example, B/W types get grayscale plus a tint, and photo types get vignetting plus noise. Degradation masks are precomputed (Perlin, mold, stains, moiré, glare, creases) in shared memory, about 25 GB, for speed.
  - **ROGII takeaway:** build degradation profiles *per image type* (colour / binary / palette) and apply them to synthetic renders.
- **7th:**
  - The `digi_ii` model handles the 10 s rhythm strip separately. Its crop height is 2.15× the box, and its centre-crop scale is 0.8–1.0.
  - The detection model is trained on synthetic pages (DTD backgrounds, random grid colours, B/W conversion, QR codes). It has an IoU-tracked YOLO-like head plus a DiceBCE lead-segmentation loss.
  - The rotation model is a 4-way classifier.
- **6th:** `resampling_benchmark.py` measures round-trip SNR of FFT, polyphase, linear, cubic and torchaudio resampling. This is where the "FFT resample is best" claim comes from.
- **3rd notebook:**
  - The high-res rectification computes the homography and grid at low resolution, scales them by W_orig/1440, warps the original image with INTER_CUBIC, and resizes to 4400×1700.
  - The submission averages short and long lead II, then applies Einthoven correction with equal weights.
- **5th notebook:**
  - Rotation is predicted by an EfficientViT-B2 classifier.
  - Keypoints come from 5-fold DSNT models; heatmaps are averaged and main keypoints are medianed.
  - A homography is fitted with MAGSAC++ at thresholds 3→9, with a 4-point fallback. If the homography is near identity and the image is 2200×1700 (an original type-0001 image), the reference keypoints are used directly.
  - Grid points are decoded with an NMS radius scaled by the homography, then registered.
- **97th:** B/W images (0004, 0012) are pseudo-colourized: non-signal pixels, found by morphology and darkness threshold, are recoloured red to mimic a colour grid. This gave +1 CV on B/W types (2nd pass). A Canny/Sobel "stage-1 quality" score chooses between raw and preprocessed rectification. For 0006, a double bilateral filter plus shadow division gave 16.89 → 18.76 CV.
- **98th:** an `eca_nfnet_l0` source classifier (12 classes, 256 px) plus the same per-source preprocessing and stage-1 quality selection, using public weights.
- **Recipes:** no change to the ranking. Two additions:
  - Recipe 6: degradation profiles per image type, applied to synthetic data (14th).
  - For binary or palette ROGII images, try converting the input back into a canonical colour/contrast style before the model (97th); this is a cheap check.

## 5. Code pointers (read)
- 2nd: `physionet-image-digitization/src/models/{whole_model,series_model}.py` (CoordUnetDecoder, cross-series fusion), `evaluation/pixel_to_series.py`, `data/mask_utils.py`, `data/transforms.py`.
- 3rd: `physionet-ecg-image-digitization-3rd-place/utils/postprocess.py` (parabolic + PCHIP), `models/stage2_net.py` (ConvNeXtV2/HRNet/EffNetV2/Segformer + CoordUnet), `data_preparation/generate_masks.py` (1-px AA polylines → resize to width), `configs/stage2.py`.
- 4th: `physionet_4th_place/src/models/components/ecg_digitization_net.py` (asymmetric decoder, H-mean → 1D head, height-attention queries, transformer variants).
- 5th: `kaggle_ecg_digitization/src/ecg/utils/codecs.py` (ColumnGaussianHeatmapCodec, adaptive σ), `src/ecg/loss/signal_heatmap_loss.py` (masked column CE/JSD), `docs/ABLATION_STUDY.md`.
