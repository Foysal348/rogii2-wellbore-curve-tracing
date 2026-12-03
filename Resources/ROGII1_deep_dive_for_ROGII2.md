# ROGII-1 deep dive for ROGII-2 (curve tracing)

Sources read: all 65 write-ups in `ROGII1_writeups/`, the three existing summaries, and the code in `ROGII1_top_code/` (all repos were present, so `clone_repos.sh` was not needed).

Legend: (C) = verified in code, (W) = taken from a write-up only, (I) = our inference.

Coverage gaps:
- **Closed in pass 2.** The 2nd-place source is now downloaded to `ROGII1_top_code/02_tatamikenn_weights_dataset/` and read in full. 14's `train_unet.py` and `tucker_unet.py`, Ruby's `seq_NN_dataset.py` (simulator) and the PF/FFBSi kernels are also read in full. See **Full code read (pass 2)** at the end; several statements below are corrected there and marked *[corrected in pass 2]*.

## 0. The one-paragraph summary

ROGII-1 strong solutions all turned a 1-D regression into **tracing one monotone path through a 2-D cost image**: a (candidate depth × along-well) raster, with one row/column softmax and a DP or soft-argmax readout. That is the same geometry as tracing one y-monotone curve x(y) through an image, so three things transfer well:

1. **Path decoders**: banded Viterbi or forward-backward, (position, slope) state, robust emissions.
2. **A per-row categorical output head**, decoded by DP instead of skeletonize plus greedy linking.
3. **Synthetic pretraining, bigger pretrained encoders, EMA and seed/fold averaging in probability space.**

Two things do not transfer:

- **Recall.** ROGII-1 always had exactly one path with a known start, so nothing there addresses *how many curves exist, where they start, or which is which at a crossing*. Our biggest loss, about 2.5 GT curves per well missed entirely, is a detection/recall problem that no ROGII-1 decoder fixes.
- **The RMSE habits.** ROGII-1's winning "posterior mean" readout is right for RMSE but **wrong for τ = 4 px PQ** near crossings: the mean of two branches is a phantom curve.

---

## (a) What each top solution's code actually does

### 1st place: Ruby (`01_ruby_github/.../reference_results/0803_V2/`, plus `w5833946_submit-reproduce/submit-reproduce.ipynb`) (C)

**Model** (`seq_NN_pretrained_unet.py: PretrainedUNet2d`, L422-605; wrapper `seq_NN_models.py: SeqUNet2DModel`, L469-801):
- **Backbone**: timm `hf_hub:timm/convnext_small.in12k_ft_in1k_384` with `num_classes=0`. Only `backbone.stages` are used (96/192/384/768 channels).
- **Stem**: a custom `ResBlock2d(n_channels → 32)`, then `AvgPool2d(stride=(2,4))` (anisotropic), then a 1×1 conv to 96.
- **Norm swap**: every ConvNeXt LayerNorm is replaced by fp32 BatchNorm (`_convert_convnext_norms`, L301-366). The write-up says this was consistently better.
- **Decoder**: bilinear upsampling with residual skip blocks (`BilinearResUpBlock2d`, L185-211).
- **Head**: a `Conv2d(32,1,1)` head yields logits [B, rows, 400 bins].

**Input** (`seq_NN_dataset.py: _make_unet_static_input`, L2092-2371): a C×345×400 raster with 16–20 channels. The key channel is a cost volume `|GR_h[i] − GR_tw[j]|/std` (`_make_gr_abs_diff_channel`). Other channels are broadcast statistics plus **particle-filter heatmaps fed back as input channels** (`pf_prob_ffbsi`, `pf_particle_density_prob`).

**"Soft path decode"**: there is **no DP in the network**. Each row is softmaxed and the TVT is the expectation (`_regression_from_logits`, L713-716). Afterwards a Savitzky-Golay smoothing is blended in at 0.726 (`apply_pred_sg_smooth`).

**Particle filter** (`_pf_heatmap_kernel` L3404+; FFBSi `_pf_heatmap_ffbsi_kernel` L3998-4790):
- State is (pos, rate), where pos = TVT + Z (the formation surface) and rate = d(pos)/dMD. The update is `rate = 0.9995·rate + 0.0009·ε` (0.998 is only the code default). Gaussian jumps fire with probability 7.5e-5 per ft. Heavy-tail jumps exist in the code but are switched off (prob 0). *[corrected in pass 2]*
- The backward pass draws 64 backward-simulated paths. Their histogram becomes the input channel.

**Loss** (`seq_NN_train.py: _unet_loss_single`, L1300-1460):
- Soft cross-entropy against a Gaussian label with σ = 1.25 bins.
- Huber loss on the soft-argmax.
- A **"GR penalty"**: the expected emission mismatch under the posterior, `Σ p·clip(z²,25)`.

**Training**:
- AdamW, lr 2e-4 → 5e-7 cosine, 200 epochs, batch size 16.
- `ModelEMA` with decay 0.99, also used for checkpoint selection.
- bf16 autocast and channels_last.
- 5 geo-stratified folds × 3 repeats.

**Augmentations** (`aug_cfg` L409-520):
- 2-D channel masking (applied with p = 0.7; each channel then zeroed with p = 0.1, all PF channels together with p = 0.05), row masking (p = 0.1, up to 30% of the suffix), reverse path (p = 0.25), MD stretch 0.7–1.3 (p = 0.4), tail cut (p = 0.2).
- GR affine `a·GR + b` on the **typewell** (p = 0.6, a ~ N(1, 0.05), b ~ N(0, 2)).
- Corrupting the PF prior channels: `PF_rotate_shift` (p = 0.1). The bigger `prior_corrupt_2d` is disabled (p = 0). *[corrected in pass 2]*
- Joint synthetic + real training beat pretrain-then-finetune for Ruby.

**Offline weights**:
- Training pulls the HF-hub weights.
- In submit mode `make_model` sets `unet_pretrained=False` (`seq_NN_train.py` L1924-1930).
- The models are **pickled whole `nn.Module`s** (`seq_NN_main.py` L544/553). The `seq_NN*.py` sources ship in the same dataset, and the notebook copies them next to the pickle before unpickling.
- There are 7 datasets `w5833946/rogii-*-cv*`. The notebook forces `amp_dtype='float32'` because the T4 has no bf16.

**Ensemble**:
- 15 fold models are averaged in output (TVT) space.
- Families are combined with a per-well gated weighted mean (notebook cell 17). *[corrected in pass 3]* 7 families are inferred, but only 6 contribute: 0802_V2 is in neither combo. The gate is a set of neighbour-well statistics that selects an "xy-based" combo or a "GR-only" combo.
- No flip TTA.

**Runtime**:
- MD downsampled 32×.
- PF heatmaps are cached on disk under a hash key.
- Each family runs as a **separate subprocess** to bound RAM, and models are moved to CPU between uses.

### 2nd place: Bilzard / tatamikenn, AnchorCNN (`tatamikenn_rogii-2nd-place-inference/`; source now in `02_tatamikenn_weights_dataset/src/`, see pass 2)

**Inference driver** (C):
- `kagglehub.dataset_download("tatamikenn/rogii-2nd-place-weights")` resolves the attached dataset offline.
- `pip install --no-index --no-deps wheels/*.whl` installs timm from the dataset.
- `sys.path.insert(0, ANCH_DIR/"src")` puts the shipped source on the path.
- Checkpoints are `model/plan147/dzl_w1/ep119_seed*_fold*.pt` and `model/plan148/r16/...` (15 each). They are loaded with `torch.load(map_location="cpu")`, unwrapping `sd.get("model", sd)`.
- The GPU is used only if its compute capability is ≥ 7.0.
- Each checkpoint is loaded, run and freed in turn.
- TTA: 8 column-phase shifts `PHASES=[0,8,…,56]`.
- Blend: `pred = 0.5·(mean_dzl + mean_r16)`, two grid resolutions.

**Model** (now C, see pass 2):
- efficientnet_b0 (timm `features_only`, stem stride 1) with an FPN-sum decoder.
- Input is a 9-channel image of 512 × 336 (dzl family) or 512 × 672 (r16 family).
- At every anchor (level s, column k) it predicts a move distribution P(Δ | s, k). It has **21 classes (Δ ∈ ±10 bins of 2 ft) for dzl but only 11 (±5) for r16**. *[corrected in pass 2]*
- Training is teacher-forced: cross-entropy **only at the GT anchor** in each column, plus a within-bin offset loss.
- 120 epochs at constant lr 1e-3 (WSD without decay), EMA, 2,048 fresh synthetic wells per epoch.

**DP** (now C, `gr2tvt_model.py: dp_expected_level` L747-785): an exact forward Chapman-Kolmogorov pass. It is a **filter (forward only, no backward pass)**.
- `p_{k+1}(s) = Σ_{s'} p_k(s')·P(Δ = s−s' | anchor(s',k))`, initialised as a point mass at the known end of the prefix.
- Readout is `Σ_s p_k(s)·y(s)`.
- There is no separate emission term: the evidence is already inside the transition.
- Viterbi/mode decoding was consistently worse **for RMSE**.
- Sampling 1,024 rollouts plus a reranker or GRPO overfit.

### 3rd place: tereka (`03_tereka_.../rogii-exp417-gnll-five-groupkfold-submit.py`) (C)

- **Source on the path**: `ensure_source_import_path()` globs `/kaggle/input` for `src/pf_grid/hmm_torch.py` and adds that folder to the path.
- **Grid HMM**: `compute_grid_hmm_curves` is a torch grid HMM over a 2-D state (position at 0.5/0.25 ft, rate in ≤ 41 bins). It has a Cauchy emission and exact forward-backward.
- **Particle filters**: 500 particles × 256 seeds.
- **Beam search**: `beam_search` uses moves {−2..2}.
- **Fusion**: `CNNGate` / `LSTMGate` are per-row softmax gates over 5 candidate paths, `pred = Σ softmax·cand`.
- **Gate checkpoints** store their architecture hyperparameters and the candidate order, which is asserted on load.

### 14th place: keithtyser (`14_keithtyser_github/src/rogii_research/joint_path_decoder.py`) (C)

`BandedJointPathDecoder` is a **differentiable banded forward-backward CRF on top of U-Net logits**. *[corrected in pass 2]* It is an optional screen (`--joint-path-decoder`). It is **not** in the promoted recipe: every retained recipe in `train_unet.py` pins `joint_path_decoder=False`. The retained readout is a per-column softmax mean followed by a GRU `CosineTrajectoryRefiner`.
- **Band**: transitions are limited to a band of ±`max_steps`, implemented with gathers via `source_for_destination`.
- **Learned Gaussian transition**: `-0.5·((Δ−center)/σ)²`, with the centre and σ predicted per column.
- **Forward step**: `alpha = emis + logsumexp(alpha[src] + strength·trans)`. The posterior is α + β − log Z.
- **Loss**: `target_nll` is the CRF NLL of the true path.
- **Numerics**: runs in fp32 under bf16 and guards against all-−inf rows. With `transition_strength = 0` it reduces exactly to a per-column softmax.
- **Model**: `tucker_unet.py: CompleteWellUNet` adds `TemporalRowAttention` and `AxialMatchBlock` (axial attention).
- **Ensembling**: 16-checkpoint seed averaging; the write-up fits CV = a + b/n, so the gain saturates.

### 23rd place: daxiongshu (`23_daxiongshu_github/c016/pipeline/rogii/dp.py`) (C)

- **Viterbi**: numba `_viterbi`, with transition `w·jump²` (|jump| ≤ 4) and a **capped** emission `min(r², cap)`.
- **Calibration**: robust IRLS affine (`_robust_affine`).
- **Speed**: decodes every 10th row, then `np.interp` back to full resolution.
- **Distributional U-Net** (W): 1.77M params, 3×7 kernels, GroupNorm + SiLU, a categorical output per column, a CDF/ordinal loss, and 85 checkpoints.

### 26th place: Tucker Arrants (W) and the synthetic generator `tuckerarrants_rogii-synth-generator/rogii-synth-generator.ipynb` (C)

**Model** (W):
- SMP Unet with ImageNet encoders. ResNet34 plateaued at about 7.5; EfficientNet-B7 / V2-L / V2-XL / L2 reached about 5.0.
- Decoder widened to (512, 256, 128, 64, 32).
- **Stacked**: stage 2 gets the stage-1 softened output (T = 1.5, detached) as a "belief plane", trained in-graph and re-fed k ≤ 3 times.
- A hint channel carries the known path.
- EMA 0.997; 7 seeds × 5 folds.
- Lesson: **synthetic data should be harder than real on geometry and cleaner on signal**.

**Generator** (`generate_synthetic_well_method_a_v3`, C):
- Pure numpy, seeded `RandomState`.
- Lengths and ranges are drawn from the empirical train distributions.
- Trend: a linear dip plus 3 sinusoids (wavelengths L, L/5, L/20).
- Optional terms, each with its own probability:
  - AR(1) amplitude modulation;
  - faults (1–2 steps of 5–50 ft);
  - an unconformity (slope change);
  - an event pack (`v3_expA`) on its own RNG stream: dip breaks, repeated sections. Guard checks trigger a redraw up to 6 times.
- The observation is rendered from the latent path and labels are exact.
- **Per-fold leakage asserts.**
- A single realism statistic (`match_corr` ≈ 0.64) gates the generator.

### Other code worth knowing

- **29 pavel** (C): `pf_best_jul22/pf/core.py: _generate_paths_numba`.
  - Constant-velocity particle filter with noise schedules.
  - Synthetic "perturb the path, regress the known correction" refiner data.
- **65 monim** (C): segment beam over straight segments of 120–1,280 rows with slope families, and a robust emission `mean(log1p(d²))`.
  - A LightGBM **ranker over candidate paths**.
  - Keras weights shipped as a Kaggle dataset with sha256 checks.
- **207 dragoshh** (C):
  - `trellis_port.py`: Student-t trellis with an exact one-changepoint search via cumsums.
  - `flowtraj/export_onnx.py`: torch → ONNX export for CPU inference.
- **53 ywkim22** (C): log-space HMM with Huber look-ahead emissions and a **posterior-median** readout (`argmax(cumsum ≥ 0.5)`).
- **25 gufanmingmie** (C): DCT-band residual fusion with an endpoint taper.
  - Its source is embedded as zlib + base64 inside the script.
- **connortynan** (C):
  - SDF head → `softmax(-(sdf·40/T)²)` → expectation.
  - Forward-backward with sd-based shrinkage.
  - Weights located with `glob('/kaggle/input/**/e2e2_fold0.pt')`.
- **x_vignesha1** (C):
  - Per-family subprocess serve scripts and `HF_HUB_OFFLINE=1`.
  - A bf16 → fp16 fallback for T4/P100.

### Write-up-only highlights relevant to us (W)

| Place | Idea that matters for us |
|---|---|
| 4th | ConvNeXtV2-L, 500k synthetic samples → filtered → real. The two wins that counted both **changed the output representation** (SDF decoded as `exp(−\|sdf\|/τ)` expectation; cumulative mask). Full canvas beat crops. |
| 5th | maxvit / effnetv2 / hrnet_w18 U-Net with SDF plus row-classification heads. The best real fine-tune epoch was about 2. **Lost 3rd place to a timm `img_size` crash at deploy.** |
| 7th | Refiner U-Net trained on **fabricated wrong first passes** (truth + lognormal-amplitude low-passed random walk); otherwise it learns to copy its input. |
| 8th (Yuto) | smp ResNet34 from the "smp-offline" Kaggle dataset. Pretraining seed is a lottery. Keep 50% synthetic data during fine-tuning (6.6 → 5.06). **Decoy near-duplicate paths** injected with p = 0.25. |
| 9th | **Entropy-weighted TTA**, `softmax(−T·mean entropy)` (6.33 → 5.86). Posterior fusion `p_HMM·p_UNet` with a uniform floor. |
| 13th | ConvNeXt-T / EffNet-B4 / HRNet-W18. **Whole-curve coherent decode** over a bank of 1,536 spline candidates (6.22 → 5.86). |
| 18th | Narrow "chord" window giving high resolution was the biggest lever. Gaussian-label CE. h/v resize augmentation. |
| 19th | CNN predicts slope mean and σ, which feed the DP transition (10.4 → 7.2). HMM over a candidate bank with min-dwell. |
| 20th | 1-D RAFT iterative refiner (7.55 → 5.94). |
| 21st | **Forward-backward over correlated per-row emissions is overconfident.** Fix: decimate emissions to every 32 rows and add an entropy gate. Largest single gain (6.30 → 5.60). |
| 24th | Self-diagnosis: an SDF cannot express multimodality; use a per-column distribution. |
| 34th | Tube HMM with (offset, slope) state, shift-only transitions and a Student-t cost on slope change. Removing the tube made it wander. |
| 35th | **HRNet-W18 + U-Net++** chosen to keep thin structures. Heatmap target σ = 1/6 px with positive and negative pixels normalised separately. Flip TTA. Multi-hypothesis heads collapsed. |
| 36th | **Hard-commit to the best global mode**, then a soft posterior inside it ("averaging gives a nonexistent middle layer"). |
| 53rd | Small learned pairwise likelihood trained with **16 hard negatives**; the biggest real gain. |
| 2287 (75th public) | Optimal priors were about 3× stiffer than the measured statistics. Heavy-tailed jumps hurt. |
| 0608 | Exact backward smoothing **hurt** when the likelihood is misspecified. |

---

## (b) How each technique adapts to multi-curve image tracing

### B1. Per-curve banded Viterbi / forward-backward instead of greedy linking (sources: 14, 23, 34, 0109, 2287)

- **State**: x (column) at row y, optionally binned to 2 px. Our curves are 100% y-monotone, so x(y) is a function and a chain over rows is exact.
- **Emission**:
  - −log p_mask(x, y), **capped** (23) or `log1p` (65), so text, grid lines and other curves cannot veto a path.
  - Decimate the emission to every 4–8 rows and add an entropy gate (21st) so correlated rows don't over-sharpen.
- **Transition**: band ±K px per step with a quadratic cost.
- **Slope state**: better is a (x, slope-bin) state with shift-only transitions and a Student-t cost on slope change (34th). The slope state is what carries a curve's identity **through a crossing**, because momentum picks the branch that continues straight. Use stiff priors (2287).
- **Seeding and multi-curve**: seed chains from curve starts detected at the zone top and at "birth" points. Run the chains sequentially, and after each decode suppress the mask along the chosen path except within ±N rows of predicted crossings.
- **Readout**:
  - Viterbi/MAP, or the posterior **mode** with the local mean taken only within ±3 px of the mode (36th "hard commit").
  - Not the global mean: ROGII-1's mean readout won only because the metric was RMSE.
- **Cost**: O(rows × states × band). For 280k rows with 1-px steps and 850 states × 9 moves this is about 2×10⁹ operations. It is fine in numba, or on GPU in strips with α carried across the strips. An int16 backpointer at row stride 4 is about 60 MB, which fits our RAM.
- **Fragmentation**: a single chain spans a whole 1,600-row window by construction, which attacks the most expensive PQ error directly. Gaps should become `null` only where the emission is low over a long run.

### B2. Direction-field DP: AnchorCNN for images (2nd place)

- **Head**: at each (y-strip, x) the head predicts P(Δx | x, y) over e.g. 21 moves per 8-row strip.
- **Training**: teacher-forced cross-entropy at GT polyline points only, which is cheap with dense labels.
- **Decode**: forward DP per seeded curve.
- **Why it helps at crossings**: the head sees local context and can learn "this stroke continues up-left", which a binary mask cannot express. The DP then uses learned continuity in place of hand-tuned linking.
- **Phase TTA**: shift the y-strip origin.
- **Caveat**: at a true X-crossing the move distribution is legitimately bimodal *only if* the anchor doesn't know which curve it is on. Add a slope/incoming-direction input, or condition on the previous move (state = (x, last Δ)).

### B3. Output representation: per-row categorical, heatmap or SDF (1st, 4th, 23rd, 24th, 35th)

- **Option 1: thin-line heatmap.** Replace the binary mask with a heatmap regressed to a very sharp Gaussian (35th: σ ≈ 1/6–1 px, positives and negatives normalised separately). Optionally add a horizontal-distance SDF channel decoded as `exp(−|d|/τ)` (4th, connortynan), which gives sub-pixel x for τ = 4.
- **Option 2: per-curve x(y) softmax in a band** (18th "chord"). Crop a narrow band of about ±32 px around each tentative curve and run a per-row softmax over x with Gaussian-label CE plus Huber on the soft-argmax (Ruby's exact loss). This is a **refinement** model, not a detector.
- **Option 3: crossing-specific channels**, e.g. orientation/direction field (dx/dy) and a "crossing/junction" heatmap. These directly serve B1/B2 at crossings.
- **What does not transfer**: a single softmax across x per row assumes one curve per row, while we have K curves. Use it only within per-curve bands.

### B4. Pretrained encoder offline via a Kaggle dataset (1st, 2nd, 5th, 8th, 13th, 18th, 26th, 35th)

**Encoders to try**:
- `hrnet_w18` for thin lines (35th);
- `convnext_small.in12k_ft_in1k_384` with the LayerNorm→BatchNorm swap (1st);
- `tf_efficientnetv2_s/m` (26th found that capacity mattered: ResNet34 7.5 → EffV2 5.0).

Our 1.56M U-Net is far smaller than every top entry. Inputs are grey or binary, so use `in_chans=1/3` and replicate channels for binary/palette scans.

**Offline recipe** (the patterns seen in 1st, 2nd, 3rd and connortynan code):
1. Locally run `timm.create_model(name, pretrained=True)` and save its state_dict. Upload one Kaggle dataset containing that file, our src/ and any wheels (e.g. `segmentation_models_pytorch`/`timm` wheels if the Kaggle image lacks the needed version).
2. In the notebook:
   - set `HF_HUB_OFFLINE=1`;
   - install with `pip install --no-index --no-deps /kaggle/input/<ds>/wheels/*.whl`;
   - build the model with `create_model(name, pretrained=False, …same kwargs…)`;
   - load with `load_state_dict(torch.load(p, map_location='cpu'))`;
   - find files with `glob('/kaggle/input/**/marker.pt', recursive=True)`.
3. For trained checkpoints, prefer a state_dict plus a stored config over pickled modules (Ruby's pickle approach needs the exact source snapshot).

**Deploy guards**:
- Assert that the construction kwargs match (the 5th-place `img_size` crash).
- Use fp16, not bf16, on T4/P100.
- Load and free one checkpoint at a time.
- Run each family in a subprocess (Ruby, x_vignesha1). This matches our RAM-OOM lesson.

### B5. Synthetic data (26th generator, 2nd, 4th, 8th, 23rd)

**Render synthetic log pages** with the tuckerarrants structure (trend + multi-scale sinusoids + steps + slope breaks, each with a probability, a separate RNG stream per event pack, and guard-redraws). Our version:
- y-monotone x(y) curves with forced crossings (≥ 69% of pages);
- near-parallel decoys at 3–15 px offset (8th);
- wrap-around/scale steps;
- dashes, varying widths and colours;
- a **binary/palette render for ~40% of pages**;
- grid, text and scan noise.

**Rules from the write-ups**:
- Labels are exact.
- Make it **harder than real** on geometry (26th) but calibrate one realism statistic against real data (Tucker's match_corr; 21st's top-1-rate match). Audit with a real-vs-synthetic discriminator (8th).
- **Training schedule**: pretrain on synthetic, then fine-tune keeping about 50% synthetic data (8th, 13th). Ruby found joint training better, so test both.

**Honest caveat**: ROGII-1 synthetics only had to fake a 1-D GR log. Faking scanned TIFF appearance is harder, and the gain comes from geometry diversity (crossings, decoys), not from texture realism.

### B6. Refiner trained on fabricated errors (7th, 29th, 20th RAFT, 26th belief plane)

- **Stage 2 input**: image plus a stage-1 heatmap/skeleton channel.
- **Training data**: corrupt GT on the fly by breaking curves, shifting segments with a low-passed random walk (lognormal amplitude), swapping identities at crossings and deleting curves. Otherwise the refiner learns to copy its input (7th).
- **Sub-pixel refinement**: alternatively, use a perturbed-GT band raster to regress the known x offset (29th).
- This is the most promising route to recover the **missed curves**: feeding "what we already found" lets stage 2 look for what is absent.

### B7. Candidate generation plus re-ranking (65th, 19th, 25th, 0013, 3rd gates)

- **Generate** K candidate paths per curve: Viterbi under several priors, AnchorCNN DP, greedy linking.
- **Score** them on mean probability, coverage, gap count, curvature and overlap with other curves, using a small GBM trained on window-level PQ.
- Alternatively, run an HMM over "which fragment" states with a switch penalty and minimum dwell (19th, 25th). That is linking-as-HMM.
- **Warning** (10th, 9999 GR-Events): candidate *availability* is easy, *selection* is the hard part. Gains are modest unless the features are discriminative.

### B8. TTA and ensembling (1st, 2nd, 9th, 14th, 26th, 35th)

- **Average in probability space, then decode once.** Never average decoded polylines: at crossings that produces phantom curves.
- **Views**: horizontal flip of x (physically valid: curves stay y-monotone); vertical flip only if the model is direction-agnostic (the curves stay monotone under a flip); y-tile phase shifts (2nd); entropy-weighted view weights (9th).
- **Weights**: EMA 0.99–0.997. Average seeds × folds, but first measure pairwise disagreement (10th: diversity needed). Seed ensembles of the same pipeline can be 0.99-correlated (8th).

### B9. Training tricks

- Gaussian-label CE plus Huber on the expectation (1st, 23rd).
- An "expected emission cost" auxiliary term (1st GR-penalty), which for us is the expected darkness/colour mismatch under the posterior.
- Channel and row masking. Intensity affine and binarisation jitter (1st "a·GR+b") is a direct match for the 37% binary/palette images.
- CRF NLL through the decoder (14th) once B1 works.
- Deep supervision at 1/8 resolution (35th).
- Fixed epochs with EMA instead of early stopping (78th).
- Fake-anchor / window re-start augmentation (22nd, 131st), which for us means random tile boundaries so the model handles curves entering mid-tile.

### B10. Validation hygiene

- Effective n is the number of wells.
- Cluster-bootstrap gate with P(gain) ≥ 0.9 (14th).
- Leave-largest-contribution-out (2nd).
- Tiered reporting: crossing vs non-crossing, colour vs binary (17th).
- **Decode parity**: the Kaggle decode must be bit-exact to the OOF decode (22nd). GPU nondeterminism can flip discrete linking decisions, so use float64 or CPU for decisions (29th).
- Leave runtime margin; several teams lost submissions to it.

### What does NOT transfer (be honest)

- **Physics and geology**: typewell/GR physics, U = TVT + Z, dip/kriging/neighbour-well spatial priors, formation tops, the prefix calibration tricks, and the amplitude de-shrink ×1.03–1.15 (an RMSE artefact).
- **Readouts**: posterior-mean readout, multi-basin averaging and DCT-band path fusion all assume one path and an RMSE metric. Under PQ with τ = 4 they create off-curve phantoms at crossings and near parallels.
- **Tabular stacks**: LightGBM/CatBoost row residual stacks, routers and gates fit on per-row RMSE.
- **Particle filters**: our state space is a discrete pixel grid, so exact Viterbi/forward-backward dominates sampling. A PF is worth it only if the state includes continuous slope/curvature at sub-pixel resolution.
- **Control-point / MTP heads** (4th, James): cannot represent curves 280k px long.
- **Leaks**: train/test overlap tricks such as 301 `guarded_contact_override`. Check ROGII-2 for duplicate scans, but don't count on any.
- **Recall**: no ROGII-1 idea addresses curve *count* or *instance detection*. Our missed-curve problem needs a detector-side fix (B4, B5, B6).

---

## (c) Ranked adoption plan

Value is the expected impact on our 0.51 local score. Effort is in working days. Risk is the chance it doesn't pay off.

| # | What | Why (evidence) | Effort | Risk |
|---|---|---|---|---|
| 1 | **Replace greedy linking with a per-curve banded Viterbi on the existing U-Net probability map**. Capped/`log1p` emission, (x, slope-bin) state, stiff priors, row decimation, seeded from the zone top and birth points, sequential suppression. Mode readout. CPU numba. | Fragmentation is the costliest PQ error; every strong ROGII-1 decoder is a DP; it needs no retraining and slots into E2's linking stage. | 2–4 | Low–med (seeding and crossings need care) |
| 2 | **Bigger pretrained encoder, offline**. smp/timm U-Net with `hrnet_w18` or `tf_efficientnetv2_s` (and `convnext_small` with the BN swap), shipped as weights + wheels in a Kaggle dataset, `pretrained=False` + `load_state_dict`. Output: sharp thin-line heatmap plus an optional direction channel. | 26th/35th/13th: capacity and thin-structure encoders mattered; it targets missed curves (recall). Mind the RAM budget and tile the 280k px. | 3–5 (plus GPU time) | Med (RAM/runtime on Kaggle; we already OOMed once) |
| 3 | **Intensity/binarisation augmentation plus channel/row masking** (palette/binary rendering of colour pages, contrast affine). | 37% of test images are binary; 1st-place affine and masking augmentation; nearly free. | 0.5–1 | Low |
| 4 | **Probability-space ensembling and TTA** (x-flip, y-phase shift, EMA, 3–5 seeds/folds), decode once. Measure pairwise disagreement first. | 1st/2nd/9th/26th; needs #1 to be in place. Don't average polylines. | 1–2 | Low (runtime) |
| 5 | **Procedural synthetic page generator** (Tucker-style: crossings, decoys, binary renders), pretrain → fine-tune with 50% synthetic data, calibrated by one realism statistic. | 26th/8th/4th/2nd: synthetic data was a top-5 lever; we are data-limited at crossings. | 4–7 | Med–high (appearance gap with real scans) |
| 6 | **Direction-field head + forward DP (AnchorCNN)**. Add a P(Δx \| x, y) 21-class head trained at GT points; use it as the transition in #1. | 2nd place's core idea; learned continuity at crossings. | 4–6 | Med–high (crossings may still be ambiguous). The 2nd-place src is now local (pass 2), so this can be a port rather than a rebuild. |
| 7 | **Stage-2 refiner on fabricated errors** (image + stage-1 map; corruptions: breaks, shifts, swaps, deletions). | 7th/26th; best chance to recover missed curves and fix identity swaps. | 5–8 | High (copy-collapse if the corruption is too weak) |
| 8 | **Per-curve band refiner** (per-row x softmax in a ±32 px band, Ruby loss), for sub-pixel x. | 18th/1st; helps τ = 4 tail errors only, and ±3 px shifts are already free. | 3–4 | Med (small headroom) |
| 9 | **Candidate bank + GBM re-ranker / fragment-HMM** | 65th/19th/25th; selection is hard. | 3–5 | High |
| 10 | **Differentiable CRF training** (14th `target_nll`) | Path-level supervision; only after #1, #2 and #6 work. | 4–6 | High |

**Process items (no score of their own, protect everything above)**:
- Cluster-bootstrap gate per well.
- Tiered CV: crossing vs non-crossing, colour vs binary.
- Decode parity between local and Kaggle.
- Deterministic CPU decisions.
- A runtime budget against the full hidden set, with about 1 h margin.

**Suggested order**: #1 and #3 now (cheap, with direct PQ impact); #2 and #4 in parallel as the next GPU experiment; then #5 → #6/#7, depending on whether misses (go to #7) or identity swaps (go to #6) dominate the post-#1 error audit.

---

## Full code read (pass 2)

### What was read (every line)

| File | Lines | Read |
|---|---:|---|
| `01_ruby_github/.../0803_V2/seq_NN_dataset.py` (simulator, augmentation, dataset) | 6,494 | all |
| `01_ruby_github/.../0803_V2/seq_NN_data_prep.py`: `_run_numba_pf_heatmap_bins` and all numba kernels | L2412-2812 and L3094-4787 (2,095) | all of those ranges |
| `01_ruby_github/.../0803_V2/seq_NN_cfg.py`: PF, simulation and augmentation config | L95-560 | that range |
| `14_keithtyser_github/scripts/train_unet.py` | 5,880 | all |
| `14_keithtyser_github/src/rogii_research/tucker_unet.py` | 2,217 | all |
| `02_tatamikenn_weights_dataset/src/gr2tvt_model.py` | 823 | all |
| `02_tatamikenn_weights_dataset/src/anchor_deploy.py` | 257 | all |
| `02_tatamikenn_weights_dataset/src/gr2tvt_data.py` | 284 | all |
| `02_tatamikenn_weights_dataset/src/zlayer_mlp.py` | 158 | all |
| `02_tatamikenn_weights_dataset/README.md`, `NOTICE` | 42 | all |

**Not read in full in this pass** (all of these were read in pass 3, below):
- `seq_NN_data_prep.py` L1-2411 and L2813-3093: cache plumbing, seed grids, the suffix-merge helpers and benchmarks.
- `seq_NN_cfg.py` outside L95-560.
- The FFBSi kernel's argument list, L3999-4099. It was scanned by name only; it repeats the forward kernel's signature.
- The `w5833946_submit-reproduce` notebook. Pass 1 covered it.
- 14th's helper modules (`joint_path_decoder.py`, `trajectory_refiner.py`, `shifted_path_rank_loss.py` and others).
- `LICENSE` and `SHA256SUMS`: downloaded, not read.

**No weights were downloaded.** The 2nd-place `model/*.pt` files do not appear in `datasets files`. That listing returns only LICENSE, NOTICE, README, SHA256SUMS, `src/*.py` and the timm 1.0.27 wheel.

### 1st place (Ruby): simulator and PF/FFBSi

#### The "simulator" resimulates a well path; it does not make synthetic pages

`Simulator` (`seq_NN_dataset.py` L4375-6218) takes a **real** well and rewrites its hidden TVT path. It then regenerates GR that is consistent with the typewell. It never renders anything 2-D and never makes more than one path.

`process()` (L6103-6218) runs these steps in order. The probabilities are those of 0803_V2.

| Step | Function (line) | p | What it does |
|---|---|---|---|
| keep original | `keep_ori_path` (6100) | 0.0 | no-op |
| typewell mirror | `typewell_mirror` (5672) | 0.0 | reflects TVT and S about the anchor |
| **z_shift** | `z_shift` (5228) | **0.85** | new suffix TVT path; see below |
| faults inside z_shift | L5274-5283 | 0.05 | 0-3 Laplace steps (σ = 1.75 ft), applied as a cumsum |
| xy_shift / switch typewell / start shift / GR noise shift | — | 0.0 | off |
| typewell GR jitter | `typewell_gr_jitter` (5633) | 0.2 | gain N(1, 0.04) clipped to [0.9, 1.1]; offset N(0, 2); smooth drift (σ = 1.5, window 15/30/60 ft); smoothing at p = 0.1; horizontal GR rebuilt so its residual stays coherent |
| reverse path | `reverse_path` (5800) | 0.25 | "drill backwards": strip the steep head, reverse, make the first 256 rows the visible prefix |
| GR_trf | `GR_trf` (6031) | 0.6 | typewell `a·GR + b`, a ~ N(1, 0.05), b ~ N(0, 2); smooth or sharpen at p = 0.1 each |
| typewell drift | `typewell_drift` (6093) | 0.3 | typewell TVT axis shifted by N(0, 1) ft |
| MD stretch | `MD_streching` (5959) | 0.4 | resample rows by a factor of 0.7-1.3 |
| tail cut | `tail_cut` (5996) | 0.2 | drop up to 50% of the suffix |

`z_shift` builds the new path as `TVT_sim = TVT[0] + trend + cumsum(original jumps with abs(dTVT) ≥ 0.15)`, where `trend = TrendSampler.get(L)`. It then:
- changes Z so that TVT+Z stays fixed;
- applies a random range shift within ±40 ft that stays inside the typewell window;
- rebuilds GR as `interp(TVT_sim, typewell) + noise`.

**Path generator** (`TrendSampler`, L3586-3914):
- The pool holds the true suffix `diff(TVT)` of every train well that has at least 1,000 hidden rows. Steps with abs(d) ≥ 0.15 are dropped (L3700).
- The 0803 model is `diff_block_bootstrap` (L3827-3890). It concatenates derivative blocks taken from random wells at random offsets. Block lengths are 1024/2048/4096 rows, with weights 0.45/0.40/0.15.
- The first 16 samples of each new block are blended linearly from the previous value (`diff_block_join_width`). A block can also be reversed and negated (p = 0 here). The result is then integrated.
- With `candidate_count > 1`, it would keep the candidate whose statistics best match a real path. The statistics are max-abs, std, d-std, dd-std and sign-change rate, scored with a log-ratio loss (`_score_bootstrap_path`, L3860). In 0803, `candidate_count` = 1.

**Noise generator** (0803 uses `TVT_bias_v2`, L4720-4761). The GR noise is not additive white noise. It comes from **evaluating the typewell at a jittered TVT**:
- The jitter is 0.95 ft × a standardised sum of boxcar-smoothed Gaussians. The windows are 1536/256/2 rows, with weights 0.68/0.20/0.12.
- The residual is `typewell(TVT + jitter) − typewell(TVT)`.
- The residual is rescaled to a target std drawn from {5.6-8.4, 8.4-12.2, 12.2-17.5}, with weights 0.24/0.51/0.25.
- An offset drawn from N(0, 2) is added, and the result is clipped to ±36.
- The NaN mask is the real mask, cyclically shifted (`nan_mode='shift'`, L5435).

Other noise modes exist but are unused:
- `real_block`: 512-row donor residual blocks.
- `structured_random`: a multi-scale boxcar plus a t(5) tail.
- `conditional_GR` and `decomposed_GR`: a residual mean and std conditioned on the matched-GR level, in 28 quantile bins.
- `TVT_bias_v3`: smoothstep TVT steps of 3-7 ft at p = 0.1, a power-compression response of 0.9308, and a prefix residual that decays from the boundary.

#### PF forward kernel (`_pf_heatmap_kernel`, data_prep L3404-3995)

**State.** Each particle has:
- `pos` = TVT + Z (state_z_weight = 1), which is the formation surface;
- `rate` = d(pos)/dMD.

**Initialisation:**
- pos = the last known TVT + Z;
- rate = the median slope over the last 30 prefix rows;
- stratified, uniform ±√3·sd, with pos sd 2.0 and rate sd 0.02.

**Transition** for each PF step, with dmd = max(1, ΔMD) (L3645-3672). *[corrected in pass 3]* With 0803's `PF_heatmap_suffix_merge_k = 64`, a step is a merged 64-row block, not a row; see pass 3 below:
```
shock_pos = 0.2*shock_pos + sqrt(1-0.04)*N          # one correlated shock shared by all particles
rate_j = 0.9995*rate_j + 0.0009*N + 0.001*(init_rate - rate_j)
pos_j  = pos_j + rate_j*dmd + 0.0025*(0.5*N + 0.866*shock_pos)
with prob 7.5e-5*dmd (+2e-4*(1-gr_power)*dmd where GR is missing):
     pos_j += N(0, 7 ft);  rate_j += N(0, 3e-4)
clip TVT to [tw_min - 100, tw_max + 100]
```

**Emission** (`_pf_gr_point_likelihood_numba`, L3213):
- `lk = exp(-0.5*min(d^2, 600)*obs_power)`, where d = (GR − tw(TVT))/σ and σ = clip(std(prefix GR − tw), 10, 60).
- It is blended at a weight of 0.075 with the raw-typewell likelihood.
- `obs_power` depends on how many consecutive finite-GR rows precede this one (the run length). It is boosted by 0.06·log(1 + run), then multiplied by 1/sqrt(1 + (run − 1)), floored at 0.6.
- A weak anchor prior is multiplied in: exp(−0.5·((TVT − tvt0)/80)²·0.002).
- The shape-correlation and look-ahead likelihoods are in the code but disabled (power 0).

**Resampling.** Systematic resampling (`_pf_resample_numba`, L3252) runs when ESS < thr·N:
- thr = 0.30/(1 + 0.45·obs_power), floored at 0.30;
- afterwards, roughening adds N(0, 0.08) to pos and N(0, 0.006) to rate.

**Output.** At every output bin:
- each particle's TVT is splatted with linear-interpolation weights onto 400 bins covering ±100 ft (0.5 ft per bin), using its particle weight;
- a count-only "particle density" histogram is also kept;
- so is the weighted mean path.

**Run size.** 500 particles × 128 seeds. Each seed draws its parameters from a 5-profile mixture, and the seeds are combined with likelihood weights. The profiles (`PF_heatmap_profile_mixture_spec`, cfg L195-244) are base 0.65, wide_init 0.20, smooth_stiff 0.05, jump_rare_big 0.07 and tight_init 0.03.

#### FFBSi (`_pf_heatmap_ffbsi_kernel`, L3998-4787)

1. **Forward pass.** The forward pass is the forward kernel above, plus a **snapshot of pos, rate and weight once per output bin**, taken at the bin's middle row (L4171, 4605-4620). It allows at most 512 bins. Beyond that it returns a failure and the caller falls back to the filtered output.
2. **Backward pass**, repeated 64 times (L4687-4776):
   - Draw the last particle by weight.
   - For a = last − 1 down to 0, score every particle j with `log w_j − 0.5((r' − 0.9995·r_j)/σ_r)² − 0.5((p' − p_j − r̂_j·dmd)/σ_p)²`, then sample from the softmax of the scores.
   - The Gaussian transition sd is the moment-matched mixture sd: noise variance plus jump variance, multiplied by 1.35, floored at σ_p ≥ 0.15 and σ_r ≥ 0.0025 (`_pf_transition_scale_numba`, L3336).
3. **Output.** The 64 paths are histogrammed per bin. That histogram is `pf_prob_ffbsi`.

**Takeaway.** Ruby's FFBSi is backward sampling with a Gaussian transition on a coarse snapshot grid. Our discrete-state Viterbi or forward-backward can do the same thing exactly and more cheaply. Four tricks are worth copying:
- use the moment-matched jump-mixture variance in the backward step;
- inflate the backward kernel ×1.35 and floor it, so it is not too sharp;
- let the likelihood power depend on the run length, with a floor;
- share one correlated shock across all particles.

### 2nd place (Bilzard/tatamikenn): AnchorCNN and DP, now (C)

**Grid** (`gr2tvt_data.py`):
- Rows are typewell levels: T = 512 rows of 0.5 ft, covering ±128 ft (L28-36).
- Columns are MD bins. The dzl family uses 32 ft columns, with H = 320 evaluation columns plus 16 prefix columns (336). The r16 family uses 16 ft columns, 640 + 32 (672).
- The notebook overrides `gd.COLW/H` and `ad.PS_COL/ANCHOR_KW` for each family.
- GR is normalised with global constants: (GR − 88)/30.

**Channels.** There are 9 at deploy, because the notebook sets `ad.PRE_PS_GR=True` and `ad.Z_DIP=True`:
- 0: the GR difference map, h_n − t_n
- 1: column GR
- 2: fraction of valid GR in the column
- 3: typewell coverage
- 4: the known-prefix path as a Gaussian line, σ = 4 rows (`known_path_map`, model L58)
- 5: the known-prefix flag
- 6: the difference against the well's own pre-PS GR-vs-TVT profile
- 7: that profile's coverage
- 8: dZ/dMD, normalised by 0.044

**Model** (`GR2TVTAnchorNet`, model L463-624):
- The trunk is timm efficientnet_b0 with `features_only`, out_indices (1,2,3,4) and `conv_stem.stride=(1,1)`. `make_trunk` asserts reductions [4, 8, 16, 32].
- Each stage gets a 1×1 projection to d = 64, a bilinear resize to (T/4, M/fuse_div), and the stages are summed.
- The decoder is two blocks of 3×3 conv + BN + GELU, an upsample to (T/4, M), then `up_conv`.

**Heads** (all zero-initialised):
- `cls_head` (Conv to 2n+1 channels): move logits for each (state, column). There are T/4 = 128 states of 2 ft each.
- `b_head`: a sigmoid within-bin offset.
- an auxiliary head.
- optionally `dzl`: predicts the per-column change in layer thickness and FiLM-modulates h (`dzl_film`).

**Loss** (`anchor_loss`, L788-823):
- Teacher-forced CE on `cls_logits[b, :, bin_gt(k), k]`. The target is `bin_gt(k+1) − bin_gt(k) + n`.
- Moves outside the vocabulary are dropped, and their rate is logged as `oov`.
- An optional soft target splits the label linearly between floor(d) and floor(d)+1.
- Plus a Huber loss on the within-bin offset b at the GT bin.
- The `dzl` auxiliary loss is L1 (`dzl_loss`).

**Decode** (`dp_expected_level`, L747-785):
```
probs = softmax(cls, dim=moves)               # [B, V, Tq, M]
alpha = onehot(start_level)                   # point mass at the anchor (level 0)
for k in range(start_col, M):
    alpha'(s) = sum_v alpha(s-(v-n)) * probs[v, s-(v-n), k]   # padded-index gather
    alpha = alpha' / sum(alpha')
    e_bnd[k+1] = sum_s alpha(s) * ((s + b[s,k+1])*2ft - 128)
pred_col = 0.5*(e_bnd[:-1] + e_bnd[1:])
```
- There is no emission term and no backward pass, so the readout at column k uses only columns ≤ k.
- `rollout_paths` and the `RefSurface` reranker in `anchor_deploy.py` are unused alternatives; the module docstring (L18-21) says so.
- `HistoryHead` is a GRU conditioned on the previous move. It needs `hist_dim > 0`, which the deployed `ANCHOR_KW` does not set.

**Inference:**
- For each family: 15 checkpoints × 8 MD phases (0..56 ft).
- Each checkpoint is loaded, run, then freed with `del MODEL` and `cuda.empty_cache`.
- Predictions are averaged within each family, then blended 0.5·dzl + 0.5·r16.
- Wells that cannot be built fall back to the last known TVT.

### 14th place (keithtyser): `tucker_unet.py` and `train_unet.py`

**Grid** (`CompleteWellGrid`, tucker L89-122):
- columns are blocks of 16 rows;
- 32 history columns and 640 future columns;
- 512 candidate rows at a 0.5 ft step (±128 ft).

**Image** (`build_image`, L1275-1445). The channels, in order:
- horizontal GR in 2-3 views: raw, median-7 smoothed and Savitzky-Golay 51;
- the typewell views at each candidate TVT, and their difference;
- abs(smoothed difference), and a Cauchy score `-log1p((diff/1.5)^2)`;
- the history line (Gaussian, σ = 0.75);
- optionally, 4 learned cosine-match maps;
- the prior line (σ = 3), from a linear extrapolation of the surface slope;
- history, position and type-valid masks;
- 8 or 10 geometry channels: z_rel/128, dz/dmd, x, y, sin and cos of azimuth, md, prior, plus sin and cos of inclination;
- row and column coordinates.

**Network:**
- A GroupNorm + SiLU residual U-Net with widths (32, 64, 128, 256, 384) and a dilated depthwise context block.
- `TemporalRowAttention` (optional; 96 channels, 4 heads): at the bottleneck, each candidate row attends over all compressed MD columns. Its output is scaled by 0.25.
- `MultiheadCosineMatch`: two dilated 1-D CNNs (dilations 1, 2, 4). They give 4 heads of 8-dim L2-normalised embeddings, and the cosines between them form the cost volume.
- **Every add-on branch is zero-initialised**, so turning it on reproduces the parent model exactly at step 0. This is asserted with state-dict SHA256 hashes.
- A learned temperature, exp(log_T), clamped to [0.25, 4].

**Readout:**
- softmax over candidate rows in each column, then the expectation;
- then, optionally, `CosineTrajectoryRefiner`: 4 bidirectional GRU iterations that sample 9 logits at row scales 1, 2, 4 and 8.

**Loss** (`complete_well_loss`, tucker L1849-2191). Everything is weighted by row count, and history columns get × 0.25:
- soft CE against a Gaussian label, σ = 1 or 2 bins;
- 0.1 × MSE((pred − y)/10);
- 0.1 × SmoothL1 on the column-to-column slope;
- optional future-only level and linear-trend terms;
- a shifted-path rank loss: the true path must outrank fixed vertical shifts of it;
- an auxiliary dense SDF (weight 2.5, scale 40 ft, clipped at ±3).

**Synthetic data** (`train_unet.py` L2170-2319):
- `transform_future_path`: multiplies the future offset by U(0.65, 1.45), flips its sign with p = 0.25, and adds piecewise-linear knot noise. That is 4-8 knots with N(0, 6 ft) values, the first pinned to 0, clipped to the grid. Z is recomputed so TVT+Z stays fixed.
- `synthesize_horizontal_gr`: the typewell at the new TVT plus the real residual. The residual is rolled to a random start, reversed with p = 0.5 and scaled by U(0.55, 1.2). Then N(0, 1.5) is added and the whole curve is scaled by U(0.95, 1.05).
- External FORCE GR templates are optional.
- Schedule: the first 10 epochs (`pretrain_epochs`) are 100% synthetic; after that each sample is synthetic with p = 0.5 (L2845-2850).
- Pseudo-cuts move the visible boundary by {−1024 … +1536} rows (L169, L1971).

**Training:**
- AdamW, lr 3e-4, weight decay 1e-4, cosine schedule down to 5% of lr;
- batch size 2, 60 epochs, patience 12 after pretraining, gradient clip 1;
- bf16 autocast;
- `best.pt` stores `{model, epoch, pooled_rmse, grid, args}`.

**Promoted recipe** (`CANDIDATE_COORDINATE_RETAINED_RECIPE`, L896-936):
- long51, temporal96, inclination, multihead cosine, trajectory refiner and shifted-path rank loss;
- dropout 0.25, decode temperature 2.0;
- `joint_path_decoder=False`.

**Warm-start pattern worth copying** (`load_and_freeze_*`, L829-1766):
1. Load with `strict=False`.
2. **Assert that the missing keys are exactly the new module's prefix, and that there are no unexpected keys.**
3. Check every loaded tensor with `torch.equal`.
4. Hash the frozen base (`state_dict_sha256`, L1121) before and after training.

The checkpoint also stores `args`, and the recipe dicts are compared key by key. That comparison is what protects against a config mismatch at deploy, like the 5th-place `img_size` crash.

### Synthetic ROGII-2 pages: what can be reused, concretely

None of the three codebases does any of the following:
- render an image;
- draw more than one curve;
- model line style, colour, crossings or decoys.

That part must be written by us. What can be reused:

1. **Curve geometry x(y).** Port `TrendSampler._sample_diff_block_sequence` (Ruby L3831), but **fill the pool with dx/dy taken from real ROGII-2 GT polylines**:
   - use blocks of 256/512/1024 rows, joined linearly over 16 rows;
   - rescale by 14th's U(0.65, 1.45) and flip the sign with p = 0.25;
   - add Ruby's sparse Laplace steps (p = 0.05, at most 3) to imitate wrap-around and scale jumps;
   - add 14th's knot noise for low-frequency drift.

   This gives realistic curvature statistics at no cost. Use `_path_stats` and `_score_bootstrap_path` (L3796-3868) as the single realism gate: max, std, d-std, dd-std and sign-change rate compared against real curves.

2. **Crossings.** Draw K = 2-8 curves per track this way, then **force crossings**. Pick pairs and set x_b(y) = x_a(y) + δ(y), where δ changes sign once inside a window. Shape the sign change with a smoothstep, as in `_sample_persistent_tvt_step` (L4326).
```
for each track: K ~ empirical; xs = [bootstrap_path(L) + x0_k for k in K]
for (a,b) in sample_pairs(p_cross=0.7):
    y0 ~ U(window); w ~ U(20,200) rows; D ~ U(3,40) px
    xs[b] = xs[a] + D*(1 - 2*smoothstep((y-y0)/w))        # crosses at y0
decoys (8th place): with p=0.25 add xs[k] + U(3,15) px drawn in grid/text colour, labelled background
```

3. **Rendering** (we write this). For each curve:
   - draw a width of 1-4 px;
   - draw a dash pattern: solid, dashed or dotted, with a period of 6-30 px;
   - pick a colour from the train palette;
   - pick a z-order.

   Then:
   - Rasterise with anti-aliasing. Apply occlusion at crossings, so the upper curve hides the lower one.
   - For about 40% of pages, map the image to binary or to a palette of 2-8 colours by thresholding or quantising. This is the image analogue of Ruby's `GR_trf` affine/smooth/sharpen step.

4. **Noise and blanks.**
   - Reuse Ruby's `nan_mode='shift'` idea: take **real masks and shift them cyclically**. Concretely, take real scan-dropout and gap patterns from train images and roll them, instead of inventing gaps.
   - The `TVT_bias_v2` idea of "evaluate the source at a jittered position" maps to a small smooth x-jitter of the drawn stroke against its label (≤ 1 px). That teaches the model the τ = 4 tolerance instead of pixel-exact edges.

5. **Schedule.**
   - 14th used 10 synthetic-only epochs, then p = 0.5.
   - In Ruby, about 85% of samples (z_shift, p = 0.85) have a resimulated path throughout training.

### Multi-curve banded Viterbi: concrete design from the code read

The state is s = (x bin, slope bin v), with v ∈ {−V..V} px per row step. It is the discrete analogue of Ruby's (pos, rate) particle and of 2nd place's state-dependent move head.
```
# per curve c, rows y0..y1 at stride r (decimate 4-8 rows, cf. 21st)
# E[y,x] = -min(log p_mask(x,y), cap)            # capped emission (23rd), or -log1p
# transition: v' = v + a, a in {-A..A};  x' = x + v'*r
# cost(a) = lam_a*a^2 (or Student-t log(1+a^2/nu)); cost(v') = lam_v*v'^2   # stiff priors (2287)
# jump mixture (Ruby): with prob p_j allow x' = x + U(-J..J) at cost -log p_j  -> wrap/scale steps
init: delta[y0, x0+-2, v from local orientation] = 0, else +inf
for y in rows:
    for v' in -V..V:
        best[x,v'] = min_a delta[y-r, x - v'*r, v'-a] + cost(a)        # padded-shift gather, as in dp_expected_level
    delta[y] = best + E[y] + cost(v'); store argmin a (int8)
backtrack -> x_c(y); mark ownership; suppress E near x_c(y) except within +-N rows of a detected crossing
```
**Vectorisation.** Use the same padded-gather trick as `dp_expected_level` (L775-781), where `idx = arange(Tq) + 2n − arange(V)` builds every source state at once. In numba this is a shift-and-min per (v', a). The cost is about rows/r × X × (2V+1) × (2A+1). For example, 280k/4 × 850 × 9 × 3 ≈ 1.6×10⁹ operations, which numba can handle.

**Variants:**
- **Forward-backward.** Use logsumexp with 14th's numerics (fp32, guard rows that are all −inf).
  - Read out the **mode**, or the mean within ±3 px of the mode.
  - Never read out the global mean. Both 2nd place and Ruby averaged; under PQ that creates phantom curves.
- **Sampling candidate paths for B7.** Use Ruby's backward kernel inflation: × 1.35 with floors.
- **Learned transition (B2).** Port `anchor_loss` as is.
  - At every GT polyline point (y-strip k, x bin), take the CE over Δx ∈ ±n bins to the next strip, plus a Huber loss on the within-bin offset.
  - `dp_expected_level`'s P(Δx | x, k) then replaces the hand-tuned cost(a), and the U-Net mask is added as an emission.
  - 2nd place has no emission term because its evidence is in the input image. We can use both.

### Offline weight loading: concrete snippet (2nd + 14th patterns)
```python
# build time (with internet): timm.create_model(name, pretrained=True) -> torch.save(m.state_dict(), "enc.pt")
# Kaggle dataset: src/*.py, wheels/timm-1.0.27-py3-none-any.whl, enc.pt, ckpts/*.pt (state_dict + args)
import importlib.util, subprocess, sys, glob, os, torch
if importlib.util.find_spec("timm") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                    *glob.glob(f"{DS}/wheels/*.whl")], check=True)
sys.path.insert(0, f"{DS}/src"); os.environ["HF_HUB_OFFLINE"] = "1"
ck = torch.load(p, map_location="cpu"); sd = ck.get("model", ck)       # 2nd-place unwrapping
m = build_model(pretrained=False, **ck["args_model"])                   # same kwargs as training
miss, unexp = m.load_state_dict(sd, strict=False)
assert not unexp and set(miss) <= EXPECTED_NEW_KEYS, (miss, unexp)      # 14th contract
# per checkpoint: load -> predict -> del m; torch.cuda.empty_cache()     # 2nd-place memory pattern
```
2nd place infers the head configuration from the state-dict keys (`dzl_kwargs_from_sd`, `anchor_deploy.py` L148-156). That works, but storing `args` in the checkpoint, as 14th does, is safer.

### Corrections made to the earlier sections

1. **Ruby PF:**
   - momentum is 0.9995 in the config, not 0.998;
   - heavy-tail jumps are switched off;
   - pos is TVT + Z, not TVT.
2. **Ruby augmentation:**
   - the probabilities are now stated exactly;
   - the "GR affine" is applied to the typewell;
   - `prior_corrupt_2d` is off; only `PF_rotate_shift` (p = 0.1) is on.
3. **2nd place:**
   - the DP is now (C), not (W);
   - the r16 family uses 11 move classes (±5), not 21;
   - the DP is a forward filter only;
   - the 9 deployed channels come from the notebook flags `PRE_PS_GR`/`Z_DIP`.
4. **14th place.** `BandedJointPathDecoder` is an optional screen, not part of the promoted model.
5. **Coverage gaps.** The gap bullets at the top are closed, and the risk note on plan item #6 is updated.
6. **Ruby's "simulator".** It resimulates well paths and GR; it does not synthesise images or pages. So the synthetic-page plan (B5 and plan #5) must be built from scratch, reusing only the path and noise generators listed above.

### Effect on the ranked plan

The order is unchanged.
- **#6 (AnchorCNN head + DP).** The risk drops from med-high to medium. `anchor_loss` plus `dp_expected_level` is about 75 lines and ports directly to (y-strip, x) with an added mask emission. Decode with Viterbi or the mode, not with the filtered mean.
- **#5 (synthetic pages).** The risk stays med-high. No top solution has an image renderer. The cheapest reusable piece is Ruby's diff-block bootstrap fed with real GT curve derivatives, plus forced crossings and decoys.
- **#1 (Viterbi).** Borrow the (x, slope) state, a jump-mixture transition, and Ruby's backward-kernel inflation for sampling.

### Pass 3: remaining files read in full

| File | Lines read |
|---|---:|
| Ruby `seq_NN_data_prep.py` L1-2411 | 2,411 |
| Ruby `seq_NN_data_prep.py` L2813-3093 | 281 |
| Ruby `seq_NN_data_prep.py` L3999-4103 (FFBSi argument list) | 105 |
| Ruby `seq_NN_cfg.py` L1-94 and L561-3046 | 2,580 |
| `w5833946_submit-reproduce/submit-reproduce.ipynb` (27 cells) | 148 |
| 14th `joint_path_decoder.py` | 528 |
| 14th `trajectory_refiner.py` | 303 |
| 14th: the other 17 helper modules in `src/rogii_research/` | 3,723 |

The 17 helper modules are:
- `__init__` 9, `data` 68, `affine_logit_decoder` 179, `complete_path_modes` 352
- `cumulative_residual_state` 291, `force_gr` 243, `formation_coordinate_adapter` 75, `matcher_coordinate_bias` 121
- `candidate_coordinate_fourier_adapter` 140, `candidate_energy_fno` 230, `prefix_self_match` 233, `q3d_conditioner` 138
- `row_context_head_router` 152, `supervised_cosine_sidecar` 292, `whole_well_hyperfilm` 91, `whole_well_legal_summary` 334
- `shifted_path_rank_loss` 132 and `polynomial_path_rank_loss` 132

Ruby `seq_NN_data_prep.py` has now been read in full, apart from the cosmetic exceptions below.

**Caveats:**
- In `seq_NN_cfg.py` L2251-2700 (the `_validate_seq_train_cfgs` validator), I hid the `raise ValueError(...)` lines and read only the check conditions.
- In the 14th-place helpers, blank lines were dropped from the display.
- 14th's `features/` stacking scripts (`abs_frame_row_xgb.py` 648, `build_gate_features.py` 269, `fit_gate_v2.py` 199) were **not** read. They are gate and XGB stacking code, not helper modules of the U-Net.

#### New findings and corrections

**1. Ruby's PF does not run per row in 0803. It runs on merged 64-row blocks** (`_merge_suffix_query_blocks`, data_prep L2813-2914; cfg `PF_heatmap_suffix_merge_k = 64`, `suffix_merge_likelihood_mode = "block"`, `obs_power_alpha = 1.05`, `adjust_dynamics = False`).

How a block step works:
- The PF state advances once per block, using the MD of the block's first row (`state_mode = "start"`).
- Every row's GR inside the block is still scored (`obs_likelihood_mode = 1`). Each row is evaluated at `tvt + rate·ΔMD_row`, so each block is a straight line through 64 rows.
- The block's total likelihood power is (Σ row powers)^1.05, spread back over the rows. A full block of 64 rows therefore gets about 64^1.05 ≈ 78 rows' worth of evidence.
- The noise values in the config (`rate_noise 0.0009`, `pos_noise 0.0025`, `momentum 0.9995`) apply **per block**. They are not rescaled, because `adjust_dynamics` is False. The rescaling code is in `_effective_pf_cache_cfg_for_merge` (L2962-2989): momentum^k, rate noise × sqrt(Σ m^2i), pos noise × √k.
- FFBSi snapshots are therefore taken per block.
- Block results are expanded back to 32-row model bins by `_expand_merged_prob_to_bins`. The mean path between block anchors is linearly interpolated (`_row_path_from_merged_steps`).

*Lesson for us:* decimate the DP state to a stride (we planned 4-8 rows), but **score every row in the stride against a locally straight segment**. Ruby's "piecewise-linear emission" is exactly the (x, slope) state applied over a stride.

**2. Seed ensemble** (`_build_pf_heatmap_item`, L1349-1824):
- 128 seeds are allocated to the 5 parameter profiles by largest-remainder rounding (`_profile_indices_for_seed_count`, L222).
- The heatmap uses `seed_prob_weight_mode = "likelihood"`. The path uses likelihood weights within each profile: exp((LL − max)/6.0), with `lik_scale = 6`. Each profile is then weighted by its prior weight (`_profile_seed_ensemble_weights`, L2276).
- The visible-prefix rows are overwritten with a one-hot at the known TVT (`_paint_fixed_path_density`).
- The heatmaps are stored as float16 in `.npz`, with a config SHA1 digest. The cache is rebuilt when the config digest, the well count or any requested file differs (`ensure_pf_heatmap_cache`).

**3. Typewell calibration** (`_gr_calibration_seen_blend`, L1029). The typewell GR inside the range of TVTs visible in the prefix is replaced by 0.75 × the prefix's own GR-vs-TVT profile + 0.25 × raw. The profile uses rows within ±100 ft of tvt0, binned to 0.25 ft. The same 0.75 setting is `PF_heatmap_seen_blend_weight`.
- Our analogue would be self-calibration from the visible part of a curve. ROGII-2 has no such prefix, so this does not transfer.

**4. `run_particle_filter` (L285-365)** is the older pure-numpy reference PF. It is the source of `0.998 / 0.002 / 0.005`, resampling at ESS < 0.5, init sd 3.0, and the 32-seed likelihood ensemble with scale 5. The production kernel uses the cfg values given in pass 2. So the original doc's "0.998" was the reference PF, not the production kernel.

**5. Ruby 0803_V2 model config** (`seq_NN_cfg.py`):
- **Channels.** The 16 default `unet_static_channels` (L759-830) plus `pf_particle_density_prob`, `pf_prob_ffbsi`, `geo_tvt_abs_diff` and `geo_tvt_rel` (`make_seq_requested_ablation_cfgs`, L3018-3036). That is 20 channels, and it confirms the earlier "16–20".
- **Losses.** `alignment` (soft CE, Gaussian σ = 1.25 bins) has weight 0.0667. `regression` (Huber, δ = 1.0) has weight 0.0167. `GR_penalty` has weight 0.0167 and is clipped at 25.
- **Training.** 200 epochs, `min_epochs` 170, early-stopping patience 50. AdamW, lr 2e-4 → 1e-6/2 = 5e-7 (cosine), weight decay 0.02. Batch 16, gradient clip 10, EMA 0.99, bf16.
- **Post-processing.** Savitzky-Golay filter (window 577 bins, order 1) blended at 0.726.
- **Grid.** `downsample = 32`, `prefix_len = 1024`, `target_len = 10000`, so num_bins = 346. The typewell axis is ±100 ft with 400 bins (0.5 ft each).

**6. Submit notebook (corrects pass 1).**
- **Inference.** Each of the 7 families is copied into a scratch directory and run as `!python seq_NN_main.py --submit-mode` with `cfg.amp_dtype = 'float32'` patched into `cfg.pkl`. The notebook then deletes the files and goes to the next family. This is the subprocess isolation.
- **Gate.** The ensemble is **gated per well** on neighbour-well statistics from the 0801_V2 run:
  - `geo_nbr_distance` < 2459;
  - `geo_nbr_distance_q10` < 1426;
  - `geo_nbr_path_alignment` > 0.96;
  - `geo_radial_extrap_score` < 1.45;
  - `geo_prefix_weight_ratio` < 0.315.
- **Combos.** Wells that pass ("xy-safe") use 0719_V1 at 0.25, 0801_V1 at 0.25 and 0724_V1, 0801_V2, 0803_V2 at 1.0 each. Other wells use the "GR-only" combo: 0719_V1 at 1.0, 0729_V3 at 0.5, 0801_V1 at 1.0. **0802_V2 is inferred but appears in neither combo**, so only 6 of the 7 families contribute.

**7. 14th place `BandedJointPathDecoder` exact constants** (`joint_path_decoder.py`):
- Band ±16 ft, which is ±32 states at 0.5 ft.
- Transition log-score −0.5·((Δ − c)/σ)², **normalised per source state** over the band.
- c = (prior-line step) + 4·tanh(r). σ = 2 + 6·sigmoid(s), so 2-8 ft. Both come from a zero-initialised `JointPathTransitionHead`: Conv1d over the bottleneck row-mean plus the visible prefix slope and level.
- The initial anchor is Gaussian around the last history value plus c₀.
- The recurrence runs in float32 with masking that is safe for invalid states. The posterior is renormalised per column.
- `target_nll` = (log Z − score of the nearest-state true path)/length, weight 0.25. Samples with a target off the grid are skipped.
- This is the cleanest ready-made differentiable banded forward-backward for our case: swap candidate TVT for x, and columns for y-strips.

**8. 14th place refiners and auxiliaries** (none of these change inference rules):
- **`CosineTrajectoryRefiner`:**
  - 4 iterations; each one samples 9 log-prob offsets around the current path at pooled row scales 1, 2, 4 and 8, plus decoded features (`grid_sample`) and 10 motion features.
  - A biGRU with 64 channels runs along the columns. The step is ≤ 8·tanh ft, clamped to the valid rows.
  - This is a learned "snap to ridge" for a single path. For us it would be a per-curve sub-pixel refiner (plan item 8).
- **`CompletePathModeHead`:** 3 modes with residuals of ±16 ft. The loss regresses the best mode, plus CE for a score head. This is a winner-take-all multi-hypothesis head; the 35th place reported that such heads collapsed.
- **`affine_logit_decoder`:** scans a bank of level × trend corrections (−48 to 48 ft, 325 pairs) against the logits. It takes a softmax at T = 0.25 over the bank and applies half of the result.
- **Rank losses:**
  - `shifted_path_rank_loss`: softplus(0.25 + mean log p(path + s) − mean log p(path)) for s ∈ {±4, 8, 16, 32} ft, weight 0.1.
  - `polynomial_path_rank_loss`: the same, but adds slope and Legendre-quadratic deformations of ±2/4/8 ft.

  **These directly apply to us** as a "hard-negative parallel decoy" loss. The true curve's mean log-probability must beat the same curve shifted by ±3..15 px. This targets the decoy and near-parallel errors that PQ punishes, and it adds no parameters.
- **FiLM-style adapters:** `whole_well_hyperfilm` (a 256-d summary goes through an MLP into bounded FiLM with scale 0.1), `q3d_conditioner`, and `row_context_head_router` (bounded per-column gains on the 4 cosine heads). All are zero-start. They are not relevant beyond the zero-start pattern.
- **Other helpers:**
  - `supervised_cosine_sidecar`: 4 GR channels (robust z, Gaussian 4 ft and 16 ft derivatives, 32 ft high-pass), dilated encoders, and a temperature-0.07 localisation CE.
  - `prefix_self_match`: a non-negative straight-through scalar.
  - `force_gr`: an audited LAS loader with a SHA256 manifest.
  - `candidate_energy_fno`: 4 FNO blocks, 64 modes, width 128.

#### Effect on the plan

The order is still unchanged. Two concrete additions:
- **In #1 (Viterbi):** score every row inside the decimation stride against the straight segment implied by the (x, slope) state. This follows Ruby's 64-row block likelihood.
- **In #2/#6 training:** add 14th's shifted-path rank loss, with x shifts of ±3, 6, 10 and 15 px, as a cheap anti-decoy term.

The 14th `BandedJointPathDecoder` can be copied almost verbatim when we reach plan #10 (CRF training).

#### Pass 3b: 14th-place stacking scripts and Ruby's config validator

**What was read**

| File | Lines |
|---|---:|
| `features/abs_frame_row_xgb.py` | 648 |
| `features/build_gate_features.py` | 269 |
| `features/fit_gate_v2.py` | 199 |
| Ruby `seq_NN_cfg.py` L2251-2700, including every `raise ValueError` line | 450 |

**14th-place stacking**
- `abs_frame_row_xgb.py` adds a residual correction per row. It is a GPU XGB with lossguide trees: 127 leaves, `min_child_weight` 80, eta 0.025, up to 3,000 rounds with early stopping at 200.
- The incumbent U-Net path is passed as the `base_margin`, so the trees only learn a correction to it. There are 143 legal features:
  - well geometry: dogleg, azimuth/inclination rates, tortuosity;
  - typewell statistics;
  - slopes of the visible prefix and a fitted surface plane;
  - the 6 ensemble members and their spread;
  - typewell GR sampled at the incumbent path ± {2, 4, 8, 16} ft.
- The correction is smoothed (window 1, 31, 101 or 301) and scaled by α, clipped to [−1, 2]. Both are chosen per outer fold.
- `build_gate_features.py` turns those row features into one row per well: mean, std, q10/q50/q90, first, last and 10 decile means.
- `fit_gate_v2.py` is a per-well "use XGB or not" classifier. It is a depth-2 XGB with 320 trees, weighted by the absolute SSE gain. The threshold is cross-fitted on inner folds, and a gate weight is then fitted with a nested leave-one-fold-out linear blend.

**For ROGII-2:** the reusable idea is a cross-fitted per-image gate that chooses between two decoders, for example greedy linking and Viterbi, using image-level summary statistics. This is exactly B7. Its caveat stands: gains are modest unless the features are discriminative.

**Ruby validator.** L2251-2700 is input validation only: range, type and length checks on every simulation, augmentation and model knob. There is no hidden behaviour. One message is worth recording: `prior_corrupt_2d corrupt_metric_channels=True is not implemented` (cfg L2576).

Nothing here changes the plan.

---

## Pass 4: remaining repos

Scope: 23_daxiongshu, 29_pavel, 207_dragoshh, 65_monim, x_chinozor and the eight kernel folders (03, 25, 53, 301, connortynan, tuckerarrants, tatamikenn inference, x_vignesha1). Notebooks were read as extracted cell source; all four kernel notebooks have no outputs.

**Coverage. Two gaps remain, so the read-fully rule is NOT yet met for:**
- `29_pavel_github/submissions/aug4_5.19`. About 1.7k of 126k py lines were read: README, the two audit reports, `run_e272_pipeline.py`, `pf_core/native_pair_field_pf.py`, `probability_fields.py` and `mega_runtime/synthetic_corrector.py`. Only 29 of its 681 files are duplicates. The rest needs about 12 module-sized passes.
- `23_daxiongshu_github`. The core is read in full: `rogii/alignment.py`, `dp.py`, `sequence.py`, `train_v20.py` and the write-up. Only about 500 of the 1,866 lines of `v20/infer.py` were read. Not read: `limited_query_cv/*` (about 31k lines), `run4/weights-dataset/source/rogii` extras (about 5k; `sdf_alignment.py`, `cost_volume_tcn.py` and `particle.py` are worth reading), the READMEs, `protocol/**` and `data.py`/`folds.py`.

Every other repo listed was read in full, apart from the generated, vendored and duplicate files listed in the coverage table at the end.

**Headline: none of these repos does any image, multi-curve, crossing or recall work.** All of them are 1-D single-path pipelines. What transfers is decoder detail, augmentation ideas, and deploy and RAM discipline.

### 23rd place: daxiongshu (C, core read in full)
- **Model** (`rogii/alignment.py:625-689`):
  - a 2-D U-Net with a (5,9) stem and residual GroupNorm-SiLU blocks using **anisotropic (3,7) convs**;
  - widths base×[1,2,4,6,8,8] over 5 downsamplings;
  - a **zero-initialised 1×1 head**.
  - The v20 deploy uses base 8, with 6/12/16 variants (`v20/infer.py:1137-1166`).
- **Inputs** (19 channels, `:595-618`):
  - mismatch maps;
  - a **hint channel**: the visible GT path rendered as a Gaussian with σ = 3 (`:574-576`);
  - masks and broadcast geometry.
- **Loss** (`:361-412`): hard-label CE + MSE(expectation)/40 + 1e-3·|Δ²| smoothness + an optional 5× ordinal CDF loss.
- **Decoder.** The readout is a temperature-scaled posterior mean (T 0.5-1.5 per family) over 85 checkpoints (`v20/infer.py:23-62, 1199-1219`). Viterbi only runs as a ±24 ft **residual** around the network path (`residual_viterbi`, `:666-727`):
  - max_jump 2;
  - emission min(z², 9);
  - a 0.01·offset² pull toward the network path;
  - a hard anchor at the start.
- **Synthetic data** (`:35-353, 415-573`): a forward model that perturbs the real path and re-renders it, with six hardness profiles, endpoint-excursion amplification (`:205-240`), and the **cycle distractor** (`:289-353`). The cycle distractor copies the true band to a parallel wrong offset 12-48 ft away, at strength 0.72-0.97 over a long stretch, with labels unchanged.
- **Inference:**
  - 4 deterministic mask-TTA views seeded by well id (`:1012-1022`) plus a shift view;
  - 2-GPU thread sharding (`:1798-1848`);
  - fp16 posteriors (`c016/kernel/infer.py:1338`).
- **For ROGII-2:**
  - (1) Cycle-distractor augmentation: copy a stroke to a 3-15 px parallel offset at 70-97% intensity. This targets decoy and crossing identity errors directly.
  - (2) Hint channel, so a stage-2 model can search for curves that stage 1 missed.
  - (3) Use long kernels along y.
  - (4) The narrow-band residual Viterbi is a template for plan #8.
  - (5) Mask-TTA views for dashed and broken curves.

### 29th place: pavel (C; experiments and common code read in full, final submission partial)
- **Final entry.** A 15-stage frozen stack (5.0075 OOF) with a per-well Ridge "ticket" blend (`reproducibility/lineages/aug5_diverse_adaptive_5p007514.md`).
- **The reusable core is the July family.**
  - **PairModel** (`SS/jul25_pairwise_summary_tcn_v1/.../pairwise_simple_jul22/model.py`, where SS = `reproducibility/source_snapshots`):
    - predicts the Δ between two keypoints as 193 bins;
    - has a 1-D sequence branch plus an 18-channel 2-D correspondence raster (L1168-1227);
    - its **structured head builds the Δ distribution by FFT cross-correlating the two endpoint state posteriors** (L1006-1025, L1553-1592);
    - **hard-negative loss** (L2098-2158): softplus(margin + logsumexp(top-k logits beyond an exclusion radius) − positive logit);
    - the readout is the median (L2173-2184).
  - **Decoders:**
    - weighted least-squares graph integration over 19 gaps, plus a lattice median over 96 edge subsets (`decoder.py:20-127`);
    - **banded forward-backward/Viterbi with int16 backpointers**, transition σ ∝ √Δ, and an anchor prior (`SS/jul22_pf_bidirectional_evidence_v1/pf_best_jul22/bidirectional/grid.py:77-307`);
    - tie correction: windowed shift posterior, then a precision-weighted Huber low-dimensional fit (`local_tie_correction.py:148-339, 670-791`).
- **Final submission PF** (`aug4_5.19/.../pf_on_top_of_nn_jul26/pf_core/native_pair_field_pf.py:24-315`):
  - NN energy fields, multi-gap pairwise factors and ring-buffer history;
  - **mode-preserving resampling**: each position bin is guaranteed children (L219-281), so alternative hypotheses survive.
- **Synthetic data:**
  - perturb the truth with endpoint + curvature + wave errors (±32/16/8), then classify candidate shifts with Gaussian-label CE, σ = 2 (`learned_tie_matcher.py:417-436, 657-763`);
  - a smooth-warp corrector with **zero-initialised, tanh-bounded heads** that predicts −warp (`aug4_5.19/.../mega_runtime/synthetic_corrector.py:122-219`).
- **Training:**
  - AdamW, with EMA 0.99 from epoch 8;
  - only channel dropout 0.04 is active. The gain, noise and blackout augmentation code exists but is off in every deployed config.
- **RAM and runtime:**
  - serial subprocess stages with `chunk_wells=10` and streamed outputs; peak RSS 8.3 GiB;
  - load → predict → del for each member;
  - runtime projected from 20 wells ×10 + 25%;
  - the accelerator id must be exactly `NvidiaTeslaT4`; a wrong id is silently ignored and gives a P100;
  - clamp workers to `cpu_count`;
  - Numba cache in `/kaggle/working`.
- **Numerics:** the release is T4-locked with two array-identical runs, and FP64 is targeted at a few stages only; broad FP64 or CPU was rejected.
- **For ROGII-2:**
  - the `grid.py` Viterbi template (plan #1);
  - a hard-negative anti-decoy loss;
  - FFT-correlated Δx transitions (plan #6);
  - the synthetic error recipe for the refiner (plan #7);
  - mode-preserving multi-hypothesis tracing at crossings;
  - the RAM and runtime checklist above.

### 207 dragoshh (C, full read)
- **What it is.** A tabular and 1-D stack with a raw-patch transformer corrector: adaLN-zero, RoPE, `--prior-res` zero-initialised residual, recycling (`flowtraj/rawpatch.py:202-289, 713-748`). The drift-HMM corrector after it gave the biggest gain.
- **Drift-HMM corrector** (`driftinf/deploy_infer.py:49-125`):
  - Laplace transition;
  - windowed-correlation emission;
  - **confidence from forward-only vs backward-only disagreement**, w = 1/(1 + d/2) (L113-123).
- **Trellis** (`trellis_port.py:357-441`):
  - Student-t emission with ν = 4;
  - exact 0/1-changepoint search by cumsum;
  - 8 bootstrap draws.
- **Training:**
  - ramped EMA min(d, (1+t)/(10+t)) (`flowtraj/train.py:222-245`);
  - random boundary-crop augmentation;
  - negative result: acting directly on a noisy event detector hurt (`seqnet_tube_rich.py:277-282`).
- **Deploy:** packaged locally with per-member contracts and an OOF re-check; CPU fallback on OOM; `cpu_guard.py` caps threads; float64 for large coordinates.
- **For ROGII-2:**
  - fwd/bwd disagreement as a per-curve swap and confidence flag;
  - zero-init or gate-biased refiners;
  - the deploy discipline above.

### 65 monim (C, full read; NN training code is not in the repo)
- **Decoders:**
  - **`dp_rate_ens`** (notebook cell 27): (position, slope-bin) Viterbi with 25 bins, slope change of at most ±2 bins at cost κ·dr², a **Bresenham remainder carry** for sub-grid slopes, int16 backpointers, averaged over κ ∈ {0.25, 0.5, 1}. **This is a near-direct port for plan #1.**
  - **Segment beam** (`stride_defs.py:195-450`): 24 paths per position with a **diversity floor of 10 per family**, and paths never merge. Failures came from early pruning, so the fix was a wider beam.
  - **`dcorr` emission** (cell 4 L317-331): corr(diff(obs), diff(ref)), clipped.
  - **mixpf** (`mixpf_pipe.py:612-654`): a disagreement-gated second stage that restarts from shifted starts and re-ranks.
- **Nets:** Keras 1-D nets with a **zero-initialised** tanh-rate head. `warplookup` is two-stage: a rough path, then re-sample around it, then a second zero-initialised head (`warplookup_defs.py:307-349`).
- **Process:**
  - SHA-checked modules, each run in its own namespace;
  - per-model del/clear_session;
  - per-member failure budgets (abort above 20%);
  - admission rule: RMSE × corr with the blend < blend RMSE. Seed averaging made members worth less.
- **For ROGII-2:**
  - port `dp_rate_ens`;
  - keep a diversity floor in any beam, so both branches of a crossing survive;
  - a re-seed-on-disagreement template for recall.

### x chinozor (C, full read; bronze, about 496th)
- **What it is.** A GBDT + likelihood-PF selector + bi-GRU stack with no 2-D model, so it is an exception to §0.
- **Key data point** (`selector_diag.py`):
  - the best single seed scores 6.60, but the softmax pick scores 10.94;
  - **the midpoint of two modes 6 ft apart is worse than either mode**, which supports the "no posterior mean at crossings" rule;
  - all 5 learned rescorers failed their pass bars.
- **Tricks:**
  - Gram-matrix exact RMSE of any convex mix (`selector_xwc.py:189-191`);
  - content-based weights preflight that fails loudly. Kaggle's mount moved to `/kaggle/input/datasets/<user>/<slug>` in 2026 (`build_notebook.py:168-234`);
  - fail-open with counters. A wrong `usecols` silently failed every test well; it was caught only by a test on the real test schema (`donor_leg.py:42-52`);
  - strict submission validator;
  - column-wise low-RAM loading (`eval/repr_pregate.py:130-213`).

### Kernel folders (C)
- **03 tereka:** an orchestrator only. The HMM, PF, NN and SDF code are in external datasets.
  - Final model: 5 GroupKFold splits × 5 folds × {CNN, LSTM} per-row softmax gates over 5 candidates (L143-269, L1772-1935, L2728-2861).
  - Deploy: one subprocess per GPU and per NN family; `release_cuda_cache` after each stage (L27-32, L2092-2195, L2500-2702).
- **25 gufanmingmie:** the embedded L24 blobs are two subprocess wrappers, not model code.
  - DCT band fusion and a 1/16 smoothstep end taper (L428-480).
  - Deterministic-env block (L119-146).
  - Not transferable apart from the env block.
- **53 ywkim22:** L403-9336 is an embedded base85 archive and JSON bundle (not read).
  - Log-space forward-backward with a look-ahead Huber emission and a posterior-median readout (L9656-9731).
  - **Gaussian + Laplace mixture transition** (L10971-11022).
  - **Phase-dispersion confidence**: disagreement across 4 phase offsets (L11442-11492).
  - Z-normalised median-abs cost (L10903-10917).
- **301 hujile:** PF/beam/GBDT. `guarded_contact_override` (nbL1502-1549) is a leak. Nothing for ROGII-2.
- **connortynan:**
  - Fisher-z correlation emission (L346-348);
  - an SDF U-Net whose **input channels include the HMM posterior and its sd** (L528-533, L588-590);
  - weights found by glob.
- **tuckerarrants synth generator:**
  - the deployed mode is `clean` (match_corr ≈ 0.976, vs real ≈ 0.64), and match_corr is printed, not asserted (nbL37-86, 613-642);
  - event probabilities: fault 0.33, unconformity 0.33, bed thickness 0.5, dip-break 0.35, repeat 0.12, pinch 0;
  - per-event RNG streams, guards with at most 6 redraws, per-fold leak asserts.
- **tatamikenn 2nd-place inference:** confirms the pass-2 description.
  - Per-checkpoint load → 8 phases → del/empty_cache (nbL175-190).
  - r16 runs at batch 4 to fit a 16 GB T4.
  - Well order is fixed by `sorted()`, because the shared RNG makes results order-dependent.
- **x_vignesha1:**
  - Diffusion members (wwdiff, omnidiff + TILT) whose **sampler budget is keyed to the hidden test size** (nbL2436-2452).
  - Checkpoints sharded over 2 GPUs.
  - Each family runs as a subprocess serve script.
  - nbL1533-2190 is a near-copy of hujile.

(nbL = line in the cell source extracted from the notebook.)

### Corrections to earlier sections
1. **23rd (§a, B1, B9).**
   - `dp.py` Viterbi is a non-neural baseline. The deployed decoder is the posterior mean plus a ±24 ft residual Viterbi with max_jump 2.
   - B9's "Gaussian-label CE + Huber" is wrong for 23rd (it is from 1st place). 23rd used hard CE + MSE(expectation) + curvature + an optional CDF loss.
   - "1.77M params" is the base-12 configuration; the deploy uses base 8.
2. **29th ("Other code").**
   - The PF is (U, rate) with AR(1) momentum 0.999, not constant velocity.
   - The final main PF is `pf_on_top_of_nn_jul26/.../native_pair_field_pf.py`, not `pf_best_jul22/pf/core.py`.
   - The core of the solution is the pairwise Δ net with graph LS and lattice-median integration.
   - B6's "perturbed-GT band raster" is really two mechanisms: a shift classifier and a 15-coefficient smooth-correction head.
   - 29th is not evidence for intensity augmentation (only channel dropout 0.04 was active).
3. **B10 "float64 or CPU for decisions (29th)".**
   - Pavel rejected broad FP64 and CPU. He locked to the target GPU, required array-identical repeat runs, and used FP64 only for targeted stages.
   - Lesson: hard routing amplifies tiny drift, so check parity with paired scores and log both sides of every discrete gate.
4. **3rd place.** The "Cauchy emission, exact forward-backward" description cannot be verified from this file, so it is now (W). The final model is the 5×5×{CNN, LSTM} gate ensemble.
5. **25.** Only orchestration wrappers are embedded, not the model source.
6. **26th Tucker.** match_corr ≈ 0.64 is the real data's value. The deployed `clean` mode is about 0.976, and the check is not a gate.
7. **dragoshh.** `export_onnx.py` uses `export_params=False`, so it exports Netron graphs only, not CPU ONNX inference. The shipped components were the drift HMM, the raw-patch corrector and the gate.
8. **monim.** The ranker ranks PF paths, not segment-beam paths. The SHA checks also cover the .py modules.
9. **x_vignesha1.** The bf16→fp16 fallback lives in the external `omni_serve.py`.
10. **§0.** chinozor (bronze) did not use a 2-D cost image.

### Effect on the ranked plan (order unchanged: #1 and #3 now, then #2 and #4)
- **#1 Viterbi.** Port monim's `dp_rate_ens`: slope bins, Bresenham carry, int16 backpointers, a κ ensemble. Also:
  - take pavel's `grid.py` transition σ ∝ √Δrows, plus an anchor prior;
  - use a Gaussian + Laplace mixture transition for wrap jumps;
  - use log1p or z-normalised emissions;
  - add **forward/backward and y-phase disagreement as a per-curve confidence**, to fall back to greedy linking and to flag swaps;
  - optionally add a post-decode "tie snap" (windowed shift posterior → Huber line fit).
- **New #1b (medium): mode-preserving multi-hypothesis tracing.** A beam or PF with a diversity floor per position bin (pavel L219-281, monim floor), emitting K candidates per curve. This targets crossings, and its candidates feed #9.
- **#3 / #5.** Add cycle-distractor (parallel decoy stroke) augmentation as the first cheap test. Tucker's rules: per-event RNG, guarded redraws, leak asserts, a logged realism statistic, and geometry harder than real with signal cleaner than real.
- **#2 / #6.** Add a hard-negative anti-decoy loss. Use long-y anisotropic kernels. In #6, consider FFT-correlated Δx transitions.
- **#7.** Add the hint channel (found curves rendered as Gaussians), with the stage-1 posterior and sd as inputs. Train on synthetic endpoint, curvature and wave corruptions. Use zero-init, tanh-bounded heads. Risk drops slightly.
- **#8.** Move up slightly, with templates from the 23rd residual Viterbi and monim's warplookup.
- **#9.** Stays high-risk; chinozor's selection loss and failed rescorers confirm it.
- **Process / RAM:**
  - one subprocess per stage and family, with load → predict → del per checkpoint;
  - chunking and streaming;
  - thread caps and `cpu_count` clamping;
  - accelerator id `NvidiaTeslaT4`;
  - a content-based weights preflight; note the 2026 `/kaggle/input/datasets/<user>/<slug>` mount path;
  - fail-open with counters, plus a test on the real test schema;
  - strict validator;
  - runtime projected from a sample ×N + 25% and keyed to the hidden test size;
  - per-item (not per-cohort) RNG seeds.

### Coverage table (lines read / skipped)
| Repo | Read | Skipped (reason) |
|---|---|---|
| 23 daxiongshu | ≈2.6k (core plus diffs) | Identical copies across c016/run4/weights-dataset. **Unread: ≈43k** of pipeline, protocol and extras (gap). ≈25k generated JSON; PNG/SVG. |
| 29 pavel, non-aug4 | ≈32.5k + ≈9k diffed | 78 snapshot files identical to aug4; 31 snapshot-to-snapshot duplicates; ≈15k generated JSON configs and manifests. |
| 29 pavel, aug4_5.19 | ≈1.7k | 29 md5 duplicates. **Unread: ≈124.8k (gap).** JSON manifests. |
| 207 dragoshh | ≈17.5k | `hard_wells_78.json` 400 (generated); vendored uplot; PNGs; LICENSE. |
| 65 monim | ≈10.5k | 20 .h5 weights; LightGBM dumps (5,861 + 5,867 + 7,767); 14 PNGs. |
| x chinozor | ≈14k | LICENSE 202; folds CSV 774 (generated); notebook base64 blobs (decoded and identical to `src/`). |
| 03 / 25 / connortynan / tucker / tatamikenn / 301 | all (2,868 / 779+508 decoded / 788 / 679 / 229 / 2,323) | kernel-metadata.json only. |
| 53 ywkim22 | 2,944 | L403-9336 (8,934 lines): embedded base85 archive and JSON bundle. |
| x_vignesha1 | 1,943 + 20 differing lines | 658 lines: near-copy of hujile. |

## Pass 5b: daxiongshu full read

Scope: every gap Pass 4 listed for `23_daxiongshu_github`. Nine parallel readers covered it, and each read every line of its files. Paths are relative to the repo. `LQ` = `limited_query_cv/`, `R` = `run4/weights-dataset/source/rogii/`.

### Coverage

**Read: about 52.8k lines.**

| Group | Lines |
|---|---:|
| `v20/infer.py` L500-1866, `rogii/data.py`, `rogii/folds.py`, all READMEs, `c016/records/SOURCE_REVIEW.md`, requirements, `R/{sdf_alignment, cost_volume_tcn, particle, calibrated_cost_volume, aux_surface_graph, physics_path_ranker}.py` | 4,792 |
| 11 other `R/` extras, the c016-vs-root alignment.py diff (about 70 lines), protocol/ outside LQ (COOKBOOK, README, slides, 8 SVGs read as text, two .py) | about 5,370 |
| `protocol/LQ/**` (md, py, 16 run SOURCE_REVIEWs) | 5,975 |
| `c016/pipeline/LQ` | 12,256 |
| `run4/pipeline/LQ` | 24,373 |

**Skipped (every skip has a reason; none is a gap).**
- Byte-identical md5 copies:
  - `data.py` ×3 (159 each) and `folds.py` ×3 (47 each);
  - `dp.py`, `sequence.py` and `__init__.py` (already read);
  - `alignment.py` in run4/pipeline and weights-dataset (749 each). Both equal the c016 copy, which was read through the diff;
  - the `run4/pipeline/LQ` copies of `cache_v5_run3_v20_components.py` (197), `evaluate_v5_run6_local_residual_clean.py` (339), `evaluate_v5_run6_protected_mode_bank.py` (790) and `train_v5_run6_local_v20_residual.py` (945). These equal the c016 copies;
  - `weights-dataset/source/LQ/` copies of `cache_v5_run5_anchor_posterior` (496), `transform_v5_batch3_highcap_structural` (122), `v5_batch3_highcap_path` (105), `v5_batch3_residual_path` (308) and `v5_batch3_run2_surface` (638);
  - `cache_alignment_oof_predictions.py` ×2 (229) and the `create_stratified_folds.py` copy (152);
  - `protocol/LQ/runs/v5_batch2_run_025/SOURCE_REVIEW.md` (30), which equals the `c016/records` copy.
- Generated or binary:
  - JSON policies, ledgers and manifests (about 25k);
  - PNGs;
  - SVG path geometry (all SVG text labels were read);
  - base64 images in the slides, which are copies of the SVGs;
  - `.git/`.

**Follow-up read (same pass, see "Pass 5b addendum" below):** the deployed kernels, reproduce scripts, root `evaluate_*`/helper scripts, `deploy/kaggle/*` and `run4/pipeline/evaluate_alignment.py` (11,399 lines) are now read too. No unread source remains in `23_daxiongshu_github`.

### Lineage (READMEs, protocol)

| Stage | OOF | Public LB |
|---|---:|---:|
| v20 | 6.1895 | 6.263 |
| C016 | 6.1273 | 6.127 |
| Run4 | 6.0665 | 5.962 |

- The best LB, 5.899, came from a 50/50 blend with the public hengck23 cnn-sdf kernel (`README.md:45-58`).
- v20 loads 85 checkpoints, but only 80 contribute, because long_base12 has weight 0 (`README.md:62-65`).
- **C016** adds two zero-init residual U-Nets on top of v20 and D570. D570 is the D209 local residual at a tuned amplitude.
  - A 65-bin (±32 ft) local residual: 23 channels, base 12.
  - A 15-parent posterior-fusion net: 40 channels, base 16.
  - The development pipeline adds a bounded ridge, a GR-consistency mode-bank selector and a final 0.5 shrink, but the **deployed** kernel uses neither the ridge nor the mode bank (see addendum).
  - The deployed posterior scale is 0.05 (`c016/pipeline/LQ/repair_v5_run25_c016_posterior_interpolation.py:213-218`).
- **Run4** routes 18 candidate corrections per well (12 structural, 6 surface; 409 features).
  - Routers: XGB surface ×0.625 and ExtraTrees structural ×1.25, with production scale ×0.60 (`run4/pipeline/LQ/prepare_v5_batch3_run4_sr_deployment.py`).
  - The fresh confirmation failed, and promotion needed a user-authorised waiver (`promote_v5_batch3_run4_boosted_router.py:91-119`).
- **Error anatomy** (`protocol/LQ/runs/v5_batch2_run_005`, `run_009`). These are oracle corrections of v20's error:

  | Per-well correction | RMSE |
  |---|---:|
  | constant | 4.22 |
  | affine | 3.07 |
  | quadratic | 2.47 |
  | cubic | 2.09 |

  The remaining error is low-frequency per-well bias, not wiggle.

### Per-file findings

**`v20/infer.py` L500-1866 (deploy)**
- **Readout (L1200-1218).** Each model's softmax(logits/T) expectation is computed first. The expectations are then averaged within a family; probabilities are not averaged.
- **Families.** 17 families (L1261-1514), with grid-equality asserts at L1284, L1348 and L1362.
- **Adaptive family gate (L1532-1574).** w = base + (bonus + extra·disagreement)·excursion·confidence, where disagreement = RMS(fam − other)/excursion.
- **Additive corrections (L1599-1662).** About 10 are added after the readout:
  - spatial, gr_path, ordinal, ANCC and residual Viterbi;
  - sensitivity deltas: masked − unmasked, base12/16 − base8, and shifted − original.

  So TTA enters as a weighted delta, not as an average. The mask-sensitivity weight is **negative** (−0.05; see addendum).
- **`residual_viterbi` (L666-727).**
  - Transition 0.5·Δ², max_jump 2, int16 backpointers, run on every 12th row.
  - Offsets −24..24 ft.
  - Emission min(z², 9), set to 36 where there is no support, plus 0.01·offset².
  - Row 0 is 36 everywhere except at the anchor.
- **`gr_path_correction` (L730-770).** A 25×37 bias × slope grid. Utility = Pearson − 0.01(b² + s²). At least 80% support is required.
- **Robust affine (L639-663).** IRLS with gain clipped to [0.2, 3], scale = max(1.4826·MAD, 3) and weights min(1, 2.5s/|r|).
- **Mask TTA (L999-1032).**
  - Seed = int(well, 16) ^ (0x9E3779B9·(view+1)).
  - Each view masks 2 spans of 8-32 columns.
  - Channels 0-3 are set to 0 and channel 8 to 1.
- **RAM.** Each GPU shard loads all 85 checkpoints at once (L1138-1176). That is only viable for tiny nets.
- **Process (L1687-1866).**
  - A preflight checks that all 92 files exist.
  - Wells are split across 2 GPUs as `ids[i::n]`.
  - Output is merged with `validate="one_to_one"`, and the run raises on NaN.
- **Head.** The v20 U-Net head is default-initialised (L1035-1095).

**`rogii/data.py` and `folds.py`**
- `data.py`:
  - an import-time assert keeps inference columns and train-only columns apart (L35-48);
  - files are read with `usecols`;
  - test TVT is filled with the anchor and used only for the hint channel (L145-147);
  - well ids are `sorted()`.
- `folds.py`: GroupKFold or JSON folds. It validates the well set, the value range and that no fold is empty.

**Extras (`R/`)**
- **`sdf_alignment.py`**
  - **MiT-B0 path (L118-234).** A zero-init 1×1 adapter maps 21 channels to 3. It starts as an identity onto the typewell plane, the horizontal plane and the hint. Four scales are projected to 64 channels each, with a full-resolution input skip and a zero-init head.
  - **`LearnedMetricAlignmentUNet` (L237-412).**
    - Siamese 1-D encoders produce a cosine cost volume.
    - logits = decoder + exp(s)·cost + 4·hint.
    - It warm-starts from v20, and the weights of the new cost input start at zero.
  - **Metric loss (L415-474).** CE + 0.5·CE(cost/0.1) taken over all states in each column (a hard-negative term) + 0.25·SDF MSE.
  - **SDF (L477-595).**
    - Target: clip(Δ/40, ±3).
    - Smooth-L1 with β 0.08, weighted by 0.15 + exp(−|d|/24).
    - Plus 0.35·CE on −|f|/0.035.
    - Decoded with softmax(−|f|/T).
- **`cost_volume_tcn.py`**
  - Gated depthwise blocks with kernels 9/7/5, then dilations 1-32 in the encoder and 1-128 in the TCN (width 128).
  - The docstring (L177-181) says "short receptive fields confuse repeated motifs".
  - The head is zero-initialised, so at the start output = 2·cost + 4·hint (L250-280).
- **`calibrated_cost_volume.py`.** Output = residual + learned cost − |mismatch| + 4·hint. TCN or BiGRU (hidden 96, 2 layers), both with zero-init heads.
- **`particle.py`.** A numba particle filter.
  - 384 particles × 16 seeds; state is (pos, rate) with rate momentum 0.998.
  - z² clamped at 600.
  - Systematic resampling when ESS < 0.5N, with roughening 0.1 / 0.001.
  - Seeds are blended by softmax(logL/5).
  - **No mode preservation.**
- **`physics_path_ranker.py`.** 75 parametric candidates: datum × slope × bend over the basis [1−e^(−d/100), p, 4p(1−p)]. 46 engineered features feed a dilated 1-D conv ranker.
- **`surface_derivative.py`**
  - Input: the flattened cost volume (3·states + 12 channels), fed to a TCN, Transformer or BiGRU.
  - Zero-init heads:
    - state;
    - slope distribution (61 bins, −1.5..1.5);
    - dip sign;
    - changepoint (|curvature| > 0.15; BCE with pos_weight 8 and bias initialised to −3).
  - The path is the integrated expected slope, reset at the anchor (L386-423).
  - Loss: 8·path + 0.5·slopeCE + 1.5·slopeHuber + 0.15·sign + 0.05·changepoint + 0.1·state + 0.002·curvature.
- **`structured.py` (L19-118).** A numba log-space forward-backward pass.
  - Gaussian step transition in a band of ±(⌈4σ/step⌉ + 1).
  - The band centre follows the known drift.
  - Anchor prior; emission = logits/T with T = 1.5; posterior-mean readout.
- **`residual_alignment.py`.** A stage-2 refiner.
  - Inputs include a σ = 3 hint and the ensemble std /20 as a channel.
  - Training error grows with progress p: 0.55·N·p + 0.45·Hann-smoothed·p (L60-109).
  - Loss: CE + (E/16)² + 1e-3·|Δ²|.
- **`raw_alignment.py`.** 3 channels at 256×768. The known path is drawn with `cv2.line`, thickness 5, anti-aliased (L171-181).
- **`pretrained_alignment.py`.** ResNet18, Swin-T and SegFormer U-Nets. The hint is also injected into the fused decoder by a 1×1 conv (L170-176).
- **Others.**
  - `alignment_attention.py`: bottleneck multi-head self-attention whose output scale starts at zero, so the block starts as a no-op.
  - `alignment_convnext.py`: (5,11) depthwise kernels and layer-scale 1e-6.
  - `surface_alignment.py`: a drift-removed axis U = TVT + Z, plus a derivative channel that is robust to GR gain.
  - `sequence_adapter.py`: 1-D correctors bounded by 32·tanh.
  - `aux_surface_graph`, `tabular` and `trajectory` are specific to ROGII-1.
- **c016 vs root `alignment.py` diff.**
  - The coordinate shift is applied after augmentation; doing it earlier counts Z twice (L482-488).
  - Float targets are kept so slope heads avoid one-bin jitter (L666-669).

**`run4/pipeline/LQ/cache_v5_run5_anchor_posterior.py` (a second non-neural decoder)**
- A forward-backward HMM over offsets of ±50 ft at 0.5 ft (201 states), run on every 16th row.
- Emission −0.5·min(z², 80), with a penalty outside the range. Row 0 is hard-anchored.
- The transition is `gaussian_filter1d` with σ = q·√ΔMD/step, q ∈ {0.2, 0.35, 0.6}. This costs O(S) per row and needs no backpointers.
- Probabilities are renormalised at each row, with a uniform fallback.
- Readouts: mean, trimmed mean (CDF 0.1-0.9) or MAP, plus the posterior std.
- Runs in a ThreadPool; SciPy releases the GIL.

**`run4/pipeline/LQ/v5_batch3_residual_path.py` (with `highcap_path` and `datum_pool`)**
- **GPU particle sampler (L127-183).**
  - Band ±16 ft at 0.25 ft, 4,096 particles, T = 1.5.
  - Each particle draws its own momentum strength from U(0, 8).
  - Moves of −1, 0 or +1 are drawn by Gumbel-max from −cost/T − m·(move − v)², where v is an exponential average of past moves with β = 0.99.
  - Paths are stored as int16.
- **Emission.** min(|z|, 8).
- **Post-processing.**
  - Paths are smoothed with σ = 128 rows, relative to the anchor to avoid TF32 precision loss.
  - They fade in over 128 rows and are re-scored on the raw cost.
- **`_distinct_top` (L206-222).** Greedy non-maximum suppression over whole paths. A path is kept only if its largest gap to every kept path exceeds 0.5 ft.
- **Pooling.** A softmax over the kept paths with log w = −loss²/τ − rms²/(2·bw²).
- **highcap.** 8,192 particles, of which 3,000 are kept.

**`c016/pipeline/LQ`**
- **`train_v5_run6_local_v20_residual.py`**
  - The residual input is the wide alignment image resampled into a ±32 band that follows the prior path (L180-206).
  - Extra planes: an offset ramp, prior/120, slope, and component disagreement as std/40 (L245-266).
  - **Synthetic prior (L115-177).** truth + Hann-smoothed noise (width 33-129) × progress^U(0.55, 1.4) × U(4, 24) ft. The first repeat is real; later repeats use the synthetic prior with p = 0.5.
  - **Loss.** CE (with hard_alpha up-weighting, at most 4×) + 0.5·Huber(β 0.5)/8 + 0.01·|Δpred − Δtruth|.
  - **Training.** Zero-init head (L724-726); AdamW at 3e-4, 16 epochs, batch 2, gradient clip 5.
  - **`fixed_batch_gate` (L442-545).** Must overfit 2 wells to below 0.2× the initial RMSE.
- **`train_v5_run6_protected_posterior_fusion.py`**
  - Input: a posterior volume of 15 parents × 65 offsets × 704 rows, stored in fp16.
  - Planes (L115-125): per-parent log-p clipped to [−16, 0] and divided by 8, the log of the mean, and the cross-parent std of log-p.
  - The correction is anchored to 0 at row 0 and clipped to ±64.
- **`build_v5_run2_protected_view_bank.py` (L122-139, 285-338).** Each family yields 6 temperature means, 5 CDF-quantile paths and the argmax path, 360 views in all.
- **`evaluate_v5_run6_protected_mode_bank.py` (the key file).**
  - **Candidates.** 256: 8 views per parent, Gaussian-smoothed at σ 32 or 128, zeroed at the anchor and clipped to ±64.
  - **Label-free selection (L362-468).** Each well picks one candidate by a GR-consistency score, which uses no labels.
    - Metrics: MAE, Huber (δ 1.5) and −Pearson, plus the same on first differences.
    - Settings: smoothing σ ∈ {0, 4, 12, 32, 64} × stride ∈ {8, 16, 32}.
    - Penalty: 2× the off-support fraction.
    - That gives 75 selectors.
  - **Negative control (L382-383).** Each selector is also run on GR rolled by n/2.
- **Selectors (`evaluate_v5_run6_recurrent_clean`, `protected_posterior_clean`).**
  - They keep sufficient statistics (Σe², Σe·c, Σc²) for pooled, per-well, toe-quartile and endpoint error, so a scale sweep costs almost nothing.
  - Candidates are ranked by mean rank over those 4 metrics.
  - A candidate is eligible only if no selector fold regresses. The gate rejects a planted candidate that wins pooled but regresses on one fold.
- **`evaluate_v5_run8_clean_multimodel_ridge.py` (L194-252).** An exact box-constrained QP, solved by enumerating all 3^k active sets, with weights in [0, 0.5].
- **Leaks the author found.**
  - A parent trained on stratified folds was mapped onto the original folds. It was quarantined and rebuilt in `rebuild_*` and `finalize_*`.
  - Posterior interpolation used a validity mask derived from the target. Fixing it moved OOF from 6.1246 to 6.1273.
- **Promotion gates (`evaluate_v5_run25_c016_promotion.py:333-364`).**
  - Strong: pooled gain ≥ 0.03, at least 4/5 folds improve, every grouping gain ≥ 0, maximum regression ≤ 0.01.
  - Small: bootstrap (2,000 draws, seed 20260725) with P(gain > 0) ≥ 0.8 and q10 ≥ −0.005.
  - Veto: F4 gain ≥ 0.

**`run4/pipeline/LQ` (training experiments)**
- **`purece_continuation.py`**
  - `hard_tail_objective` (L50-91): each column is weighted 1 + α·clamp(|parent − truth|/8, 0, 4).
  - A zero-init extra stem grows the input from 19 to 21 channels. A gate requires logit parity within 1e-6 (L94-249).
- **`frozen_residual_rawstate.py` (L175-219).** logits = frozen parent (run under no_grad) + a zero-init residual U-Net.
- **`absolute_state_continuation.py`.** A zero-init stem and embedding. The new branch trains alone for 2 epochs at 3e-4, then the whole model at 1e-4 (L771-775). If CUDA parity fails, it is rechecked on CPU.
- **`pretrained_categorical_segformer.py` and `trajectory_categorical_segformer.py`.**
  - ImageNet MiT-B0 on 3 non-photo planes; encoder lr 5e-5, decoder lr 3e-4.
  - 8 pure-synthetic epochs, then 50% synthetic.
  - The trajectory variant broadcasts a 1-D dilated stream (dilations 1, 4, 16, 64) over the 2-D map.
- **`recurrent_residual.py`.**
  - A BiGRU refiner with a direct head bounded by 64·tanh(x/16), plus a difference head.
  - **Sparse least-squares fusion (L509-553).** Solves (I + 0.35·D1ᵀD1 + 0.08·D2ᵀD2)·p = direct + 0.35·D1ᵀ·diff, with the anchor held fixed inside the solve.
- **`physics_prior_residual.py`.** Training corruptions are a linear bend (endpoint ±28, bend ±18), a 4-knot piecewise curve (±11), or a mix. All are clipped to ±32 with the prefix held at 0.
- **Training hygiene.**
  - `persistent_workers=False`, because stale workers froze the epoch-0 augmentation (`categorical_expansion.py:92-94`).
  - Per-item RNG seed = seed + epoch·len + idx.
  - Training aborts on any non-finite gradient.
- **Routers and stacks (`develop_*_router`, `promote_*`, `train_v5_batch3_*`).**
  - Exact mix SSE from per-well Gram matrices: sse₀ + 2·cross·w + wᵀGw.
  - Nested SLSQP with capped weights.
  - A single-direction router with an amplitude cap and a utility threshold.
  - Per-row routing regressed; per-well routing won.

**`protocol/**` (CV Protocol v5, run by an LLM agent)**
- **Nesting.** 5 outer × 4 inner roles need 15 trainings and deploy 5 checkpoints. Test prediction is the mean of the 5; there is no full refit.
- **Blend weights.** Chosen from {0 … 0.20}: the median over 3 groupings, rounded down.
- **Public LB.** Monitoring only.
- **Folds.** Built without targets and balanced by cluster (`build_v5_batch5/6_*_boundary.py`).
- **Required controls.**
  - Exact no-op at zero weight.
  - Outputs bit-identical when the hidden truth is reversed or set to NaN.
  - Recovery of a planted signal, checked against a circular-shift control.
  - Fold purge.
  - Overfit one fixed batch.
- **Run log `runs/v5_batch2_run_006/SOURCE_REVIEW.md` (1,384 lines).**
  - A732: the posterior mean averages modes; argmax helped.
  - A770: a ±64 / 0.5 ft local grid beat ±120 / 1 ft by +0.070.
  - A800: real GR noise has RMS 12.8 and ACF(1) 0.72. The synthetic noise was too clean, so they switched to block-bootstrap/AR noise.
  - A680: a frozen parent plus a zero-init residual gave +0.066. Unfreezing the parent (A670) destroyed the gains.
  - A910-920: a confidence gate tuned on the same fold gave +0.54 on F0 but −0.07 under clean CV.
  - A420 and the b5 bank: residual Viterbi gave −0.016 under clean CV.
  - About 60 meta-families each gained only hundredths of a foot.
- **`KA_E80_C016_SOURCE_REVIEW.md`.** The public dott1718 kernel scored CV 6.05 but LB 8.22.

### Transfers to ROGII-2 (new in this pass)

1. **Mode-preserving candidates through path suppression** (`v5_batch3_residual_path.py:127-222`). This is the concrete template for #1b.
   - A particle sampler where each particle has its own random momentum strength. Momentum carries a particle straight through an X-crossing.
   - Greedy non-maximum suppression over whole paths (largest gap > tol px) gives K distinct curves.
   - Paths that run close to curves already found are suppressed, so the remaining paths are recall candidates.
   - RAM: about 16 MB for 8k particles × 1k rows in int16.
2. **Cheap decoders for #1 and #8.**
   - A Gaussian-blur forward-backward pass with σ ∝ √Δy (the run5 anchor posterior). It also gives a posterior std per row.
   - `structured.py`, where the band centre follows the drift.
   - At crossings, read out with MAP or a trimmed mean, never the plain mean (A732).
3. **Band-following refiner for #8.**
   - Resample the image into a ±K px strip along each traced curve (`local_v20_residual.py:180-206`).
   - Predict a categorical offset with a zero-init head, trained with CE + Huber + 0.01·|Δ|.
   - Neighbouring curves fall outside the strip, so they cannot cause a swap.
4. **Synthetic parent error for #7.**
   - Use Hann-smoothed drift that grows from the anchor, plus bend and piecewise shapes, clipped.
   - The first repeat is real; later repeats are synthetic with p = 0.5.
   - No stage-1 OOF is needed.
5. **Disagreement as an input channel.** Feed the std across the ensemble or parents (path std/40, or log-p std). The same quantity can serve as a per-curve confidence or swap flag.
6. **Label-free re-ranking of K candidates** against image evidence: Huber, plus correlation of first differences, plus an off-support penalty. Always run it against shifted evidence as a negative control. This applies to #9 and to any swap fixer.
7. **Adding hint, found-curve or edge channels to a trained net.**
   - Use a zero-init extra stem, or a frozen parent plus a zero-init residual.
   - Gate on logit parity within 1e-6.
   - Train the new branch for 2 epochs, then train everything at lr/3.
   - For Experiment 4:
     - a zero-init 1×1 N→3 adapter that starts as an identity;
     - feed the hint into the decoder as well;
     - set encoder lr to decoder lr/6.
8. **Hard-example CE weight.** Weight each pixel 1 + α·clamp(|parent error|/8, 0, 4), so crossings and missed curves count more.
9. **Hard-negative column CE.** CE(cost/0.1) over all states as an anti-decoy term.
10. **Slope-then-integrate head plus changepoint head** (`surface_derivative.py`).
    - A path integrated from slopes cannot fragment.
    - The changepoint head is a template for detecting curve ends and crossings.
    - Only practical on a narrow strip, because of RAM.
11. **Bridging gaps.** Solve the sparse least-squares fusion of predicted x and dx/dy with both fragment ends pinned inside the solve (`recurrent_residual.py:509-553`).
12. **Noise realism (A800).** Fit synthetic background and stroke noise to the statistics of real residuals. Their synthetic data was far too clean.
13. **Colourless images.**
    - Add a derivative or edge channel next to intensity; it does not depend on gain.
    - Calibrate the intensity scale on each image as the median of per-row slopes (`calibrated_separable_residual.py`).
14. **Process.**
    - **Tests:**
      - inputs must be bit-identical when GT is reversed or blanked, which is critical for hint channels drawn from GT;
      - masks must never come from GT;
      - stage-2 OOF must use the same folds as stage 1;
      - overfit 2 samples before any long Kaggle run.
    - **Training hygiene:** `persistent_workers=False`, per-item RNG, and write-once outputs with sha256 manifests.
    - **Selection rules:**
      - choose settings on folds other than the held one;
      - no candidate may regress on any fold;
      - rank by mean rank over metrics that include endpoint and tail error (for us, curve ends);
      - cap blend weights at 0.2;
      - require a cluster bootstrap with P > 0.8 and q10 ≥ −0.005.
    - **Blend sweeps:** Gram and sufficient statistics make them exact without keeping prediction arrays in RAM.
15. **Anti-lessons.**
    - Meta-routers and stacking gained only hundredths.
    - Hard routers do not transfer: the oracle route reached 5.21, but the clean router gained only +0.07.
    - Gates tuned on the same fold are badly optimistic.
    - Put the effort into the core model and decoder.
16. **Kaggle RAM.**
    - Loading every checkpoint at once only works for tiny nets, so keep load → predict → del.
    - Store fp16 band volumes (±32 bins) instead of full heatmaps.
    - Use batch 2 and prefetch_factor 1.
    - Run `del` and `gc` after each fold.

### Corrections to Pass 4

1. **Deploy.** v20 is not just "posterior mean + residual Viterbi".
   - Per-model expectations are averaged within each family.
   - Families are combined through the excursion/disagreement gate.
   - About 10 additive corrections follow. Mask TTA enters as a weighted delta with weight −0.05, i.e. it extrapolates away from the masked view.
   - The residual Viterbi transition is 0.5·Δ², on every 12th row.
   - The final submissions were C016 and Run4 (see Lineage). The best LB came from a blend with a public SDF kernel.
2. **Checkpoints.** 85 are loaded and 80 contribute.
3. **Zero-init.** The v20 head is default-initialised. Zero-init is used in every later model: residual nets, extra stems, embeddings, the SegFormer, TCN and SDF heads, and the attention scale.
4. **Loss.** Hard CE + MSE/40 + curvature + CDF is the v20 loss only.
   - The later residual nets use CE + Huber/8 + 0.01·|Δ|.
   - The continuation nets use pure CE or hard-tail CE.
5. **Pretrained encoders were used.** There are MiT-B0 SegFormer variants and ResNet18 and Swin-T backbones. A SegFormer was among the Run4 router candidates.
6. **Two more decoders.** `structured.py` (forward-backward) and the run5 Gaussian-blur anchor posterior. There is also a momentum particle sampler with path suppression. `particle.py` itself has no mode preservation.
7. **Viterbi did not transfer.** Standalone and residual Viterbi variants (A420 and the b5 bank) were rejected under clean CV (−0.016). The v20 ±24 ft residual Viterbi survives only as a small additive term.
8. **Temperature.** "T 0.5-1.5" is the v20 family setting. The nested selectors chose 1.5-2.0.
9. **Multipliers.** C016 is built at half amplitude. Run4's clean bank uses D570 + 2·(C016 − D570) as its historical view (`v5_batch3_run4_clean_bank.py:153`).

### Plan changes

- **#1b.** This plan now has a concrete template: momentum Gumbel particles, path suppression and suppression of curves already found. Its recall role is upgraded, and it moves ahead of #2.
- **#1.**
  - Add a Gaussian-blur forward-backward variant that reports posterior-std confidence.
  - Use a MAP readout at crossings.
  - Note 23rd's evidence that Viterbi post-processing on its own gains little.
- **#7 and #8.**
  - Use the band-resampled categorical refiner with a zero-init head.
  - Train it on synthetic parent error, with the disagreement channel as an input.
  - Risk is lower.
- **#4 / Experiment 4.**
  - Use the zero-init N→3 adapter.
  - Feed the hint into the decoder.
  - Set encoder lr to decoder lr/6.
- **#3 and #5.** Add a noise-realism check that compares synthetic noise with real residual statistics.
- **New cheap tests.**
  - Hard-example CE weighting.
  - Hard-negative column CE.
  - An edge channel for colourless images.
- **Process, adopt now.**
  - The GT-invariance and overfit-2 gates.
  - Selection that allows no regression on any fold.
  - Blend sweeps from Gram statistics.
  - `persistent_workers=False`.
- **Deprioritise** meta-routers and stacking.

### Pass 5b addendum: deployed kernels, reproduce and evaluate scripts

Read line by line by the coordinating reader (not delegated). Total **11,399 lines**.

| File | Lines | How read |
|---|---:|---|
| `c016/kernel/infer.py` | 2,458 | every line |
| `run4/kernel/infer.py` | 2,935 | the 511-line diff vs the C016 kernel; all other lines are identical to lines read above |
| `reproduce.py` | 634 | every line |
| `c016/reproduce_c016.py` | 341 | every line |
| `run4/reproduce_run4.py` | 459 | the diff vs `reproduce_c016.py`; the rest is identical |
| root `evaluate_*.py` (14 files) | 3,449 | every line |
| `compare_alignment_scales.py`, `overfit_alignment_batch.py`, `cache_single_alignment_predictions.py` | 488 | every line |
| `deploy/kaggle/{prepare_spatial_deployment, stage_post_v16_deployment}.py` | 221 | every line |
| `run4/pipeline/evaluate_alignment.py` | 414 | the 138-line diff vs the root `evaluate_alignment.py`; the rest is identical |

**What C016 actually deploys** (`c016/kernel/infer.py:78-87, 2021-2227`). The deploy is simpler than the development pipeline described above.
- **v20 first.** The full v20 stack (L1587-2020) produces `v20_prediction`.
- **Local residual, per outer fold o = 0..4:**
  - a bag (mean) of 2 local-residual U-Nets (23 channels, base 12, epoch 16, seeds 20260831 and 20261043);
  - temperature T_o = (2, 2, 1.5, 1.5, 1.5);
  - D209 = v20 + 0.2·(bag − v20);
  - D570 = v20 + A_o·(D209 − v20), with A_o = (1, 1, 1, 1, 2).
- **Posterior fusion on outer 3 only.** The posterior-fusion net (40 channels, base 16, epoch 20) runs only on outer fold 3. Its input is a fp16 (15, 65, 704) posterior volume built from the 15 parents of fold 3. It is added at 0.5 × 0.5 × 0.2 = **0.05** (L2215-2223).
- **Final output.** The mean of the 5 outer predictions (L2224).
- **Not deployed.** There is no mode bank and no ridge. `reproduce_c016.py:139` also reports a `mode_bank_production_weight`.
- **Residual image** (L1119-1219):
  - the wide image is resampled to a ±32 ft band around the v20 path;
  - added planes: offset ramp, prior/120, slope/20, and the std/40 of the 9 component paths.

**v20 deploy constants** (`c016/kernel/infer.py:24-77`; the "Conservative final-selection hedge: stop at the 6.189485 accepted stack").
- **Family weights.** wide_supervised 0.50, split 0.35 original / 0.10 seed3 / 0.10 base6 / 0.45 stratified. The original part is itself 50/50 with GR-window-25 TTA. The other 8 families share the remaining 0.50.
- **Shape terms.** Tail expansion 0.06. Surface Savitzky-Golay window 1601. Surface extrapolation weight 0.03, clip 24, fitted on the last 1000 visible rows.
- **Adaptive gate** (L1889-1931). bonus 0.55; excursion gate (exc − 40)/10; disagreement extra 0.10, threshold 0.15, width 0.20.
- **Corrections.** spatial (analog 0.05 within 1500 ft, local 0.075 within 600 ft, geometry 0.01), GR calibration 0.45, ordinal 0.15 (T 0.5, σ 32), ANCC 0.01, residual-GR Viterbi 0.15.
- **TTA and residual deltas.** **mask sensitivity −0.05** (applied to 3 families); base12, base16 and long-synthetic residuals 0.05 each. feature-shift sensitivity, base12-mask and long_base12 are all 0 in the final kernel, although the earlier deploy manifest had −0.025 and 0.05 (`deploy/kaggle/stage_post_v16_deployment.py:100-111`).
- **Parameter counts** (`stage_post_v16_deployment.py:91-92`): base 8/6/12/16 = 1.77M / 1.00M / 3.97M / 7.06M.
- **Scores.** Post-v16 additions took OOF from 6.299 to 6.166.

**What Run4 deploys** (`run4/kernel/infer.py`, diff L93-143, L1454-1842, L2680-2697).
- **Per outer fold**, starting from that fold's C016 prediction:
  - the **highcap particle sampler runs at inference time** (8,192 particles). Its paths reduce to 12 structural candidates;
  - 6 cross-well BUDA surfaces are fitted from training wells outside that fold;
  - 409 features feed an XGB surface router and an ExtraTrees structural router;
  - `run4_select_route` picks one candidate per router:
    - surface: cap 0.30, threshold 0.20, routed at 0.625;
    - structural: cap 0.20, threshold 0.01, routed at 1.25;
  - prediction = clean + 0.60·(base_w + route)·corrections.
- **Final output.** The mean of the 5 outer predictions.
- **Recipe-shape guard.** The kernel refuses to run if the recipe shape changes: status, scale 0.6, 5 outer folds, 18 candidates, 409 features.
- **GPU cap.** `ROGII_MAX_GPUS`.

**Training and evaluation scripts**
- **`evaluate_alignment.py` (the v20 trainer):**
  - **excursion oversampling**: from repeat 1 onward, wells above the 0.8 quantile of tail excursion are drawn `factor`× more often (L48-79);
  - cut at the anchor on repeat 0 or with p = 0.35, otherwise uniform in [0.14n, 0.42n];
  - synthetic hardness ramps as h·(e+1)/E;
  - AMP, AdamW at 2e-4, cosine schedule, clip 5;
  - validation every 2 epochs, keeping the best checkpoint.
- **run4 variant** adds `coordinate_kind=surface_delta` (de-drifted target), dropout, label smoothing, and a `--development-only` mode that never loads F4 labels.
- **`overfit_alignment_batch.py`:** the fixed-batch memorisation check. It reports **mean-RMSE vs mode-RMSE** and class accuracy on both the train batch and a holdout batch.
- **Nested audits** (`evaluate_{ancc_surface_transfer, residual_gr_dp, mask_sensitivity_tta, width12_addition, ordinal_alignment, gr_path_calibration, spatial_confidence, final_corrections, stratified_addition}.py`):
  - every additive term is audited under 3 groupings (original, stratified, independent);
  - leave-one-fold-out weight selection;
  - a "binary" variant keeps the fixed weight only if the training folds' SSE improves;
  - closed-form SSE(w) = e·e + 2w·e·c + w²·c·c (`evaluate_width12_addition.py:131-135`).
- **`evaluate_spatial_confidence.py`:** a cross-fitted CatBoost per-well multiplier.
  - target clipped to [−2, 4], prediction clipped to [0, 2];
  - sample weight = correction energy capped at its 95th percentile;
  - depth 4, l2 100.
- **`evaluate_residual_gr_dp.py`:** the numba version of the deployed residual Viterbi. It is compiled once before the thread pool (L200).
- **Reproducibility** (`reproduce.py`, `reproduce_*.py`):
  - sha256 manifests for source, weights and recipe;
  - zero-weight checkpoints staged as runtime-only symlinks so the frozen kernel still runs;
  - OOF re-scored exactly (1e-12 tolerance; 1e-6 for float32 archives);
  - Run4 "deploy-parity" OOF = run4_recorded + c016_legal − c016_recorded.

**New transfers to ROGII-2**
1. **Negative-weight mask-TTA extrapolation.**
   - Prediction += −0.05·(mean of masked views − unmasked).
   - Masking makes the model more conservative, so stepping a little the other way sharpened it.
   - It is cheap to test on our dashed and broken curves: compare the traced x with and without random ink dropout and extrapolate slightly.
   - Tune the weight only with nested CV.
2. **Oversample hard images.** Draw the top 20% hardest training images (for us: most crossings or the largest x excursions) `factor`× more often after the first pass, with the first repeat uniform. This targets crossings and recall without changing the loss.
3. **The memorisation check should also report mean-vs-mode RMSE.** It tells early whether the posterior is multi-modal, which for us means crossings.
4. **A particle sampler at inference is affordable.** Run4 runs 8,192 particles × 5 folds per well inside the Kaggle kernel. This supports #1b as a deploy-time component, not only an offline one.
5. **Deploy discipline:**
   - a recipe-shape guard and a sha manifest;
   - zero-weight members kept only as runtime-compatibility symlinks;
   - a `MAX_GPUS` env cap;
   - an exact OOF re-score before submitting.

**Corrections to the Pass 5b text above.** These are applied in place in the C016 lineage bullet and in correction 1.
- C016's ridge and mode bank are development-only. The deploy is the local-residual bag × amplitude, plus the 0.05 posterior on outer 3, averaged over 5 folds.
- The mask-TTA delta has weight −0.05, not a positive weight.
- The particle sampler is part of the Run4 deploy, not only of the development stack.

## Pass 5: pavel aug4_5.19 full read

Scope: `29_pavel_github/submissions/aug4_5.19/`.

The tree has 681 .py files plus 13 .json, 3 .md, 1 .cpp and 1 .cu. Of these, 29 are byte-identical duplicates (md5). That leaves **657 unique source files with 181,271 lines**. Pass 4's "126k" was an undercount.

The read was done in 12 chunks of about 15k lines each, split by sorted path. Every line was read apart from the files listed under Skipped. Per-chunk notes with file:line references are in §5.A.

### Coverage
| Chunk | Paths | Read / total |
|---|---|---|
| 00 | top-level `fit_*`/`diagnose_*`/`validate_*` scripts, `checks/`, `common/`, aug2 `native_pair` (start) | 14,208 / 14,620 (README and the 2 audits were read in Pass 4) |
| 01 | aug2 `native_pair` (rest), `e272_selector`, `late_heads` | 15,266 / 15,266 |
| 02 | `late_heads/well_curve.py`, `mega_runtime/` (start) | 15,482 / 15,482 |
| 03 | `mega_runtime` (rest), `mega_semantic`, `nn_raft_like_jul28` (start) | 15,486 / 15,486 |
| 04 | `nn_raft_like_jul28` (rest), `quarter_pf`, `release_meta` (start) | 14,949 / 15,268 (`pf_on_top_of_nn_jul23/native_pair_field_pf.py` was read in Pass 4) |
| 05 | `release_meta`, `frontier_transformer` | 15,198 / 15,198 |
| 06 | `release_meta/route2_core`..., `pf_on_top_of_nn_jul26/pairwise_core` (start) | 14,939 / 14,939 |
| 07 | `pairwise_core` (config ... submission_inference) | 15,030 / 15,030 |
| 08 | `pairwise_core` (rest), `pf_core`, `extension_core`, `ranker_core` (start) | 14,798 / 15,319 (`native_pair_field_pf.py` and `probability_fields.py` were read in Pass 4) |
| 09 | `ranker_core` (rest), `tabular_5043_src` (start) | 15,369 / 15,369 |
| 10 | `tabular_5043_src` (rest), `track1_runtime` (start) | 15,275 / 15,275 |
| 11 | `track1_runtime` (rest), `weighted_ensemble_jul29`, the last top-level scripts | 14,019 / 14,019 |
| **Total** | | **180,019 new + about 1.25k from Pass 4 = 181,271 (100%)** |

**Skipped:**
- **29 md5 duplicates.** They are copies under:
  - `weighted_ensemble_jul29/kaggle/ensemble_model/{transformer,providers/raft_repo}`;
  - `quarter_pf/common`;
  - the `pf_baseline_core/extension` and `extension_core` copies of `quarter_pf/pf_best_jul22/extension/{config,maps,metrics}.py`.
  
  Also skipped:
  - two duplicate copies of `prefix_registration.py`;
  - `mega_semantic/pf_bank.py`, which is identical to `mega_runtime/pf_bank.py`;
  - seven `__init__.py` files.
- **13 generated JSON files (4,368 lines):**
  - `release_manifest.json` (2,272) and `source_manifest.json` (1,249);
  - `quarter_pf/artifact_manifest.json` (185) and `model/pairwise_config.json` (278);
  - `pf/pipeline.json` (89), `fit_manifest.json` (42), `clean_k9_model/recipe.json` (38), `deployment.json` (15) and `quarter_jitter_contract.json` (8);
  - `checks/final_release_summary.json` (116), `final_5043_graph_numeric_replay.json` (50), `official_submission.json` (14) and `sealed_release.json` (12).
- **Caveat.** In chunk 06, a few very long import lines were truncated on display.

### What the final system actually is (corrects Pass 4's "PF + per-well Ridge blend")
`run_e272_pipeline.py:51-134` runs:

1. **The pairwise Δ net.** It feeds two things:
   - about 40 graph-LS decodes (mean/median/mode × edge subsets × smoothness; `mega_runtime/decode.py:33-66`);
   - several PF families.
2. **A RAFT-style multi-hypothesis aligner** (`nn_raft_like_jul28/model.py`).
   - It keeps 8 modes, initialised from KMeans clusters of the training paths.
   - Each mode is refined by a ConvGRU for 8 iterations over a 4-level correlation pyramid (±4 taps).
   - Training: winner-take-all loss, a soft selection head, and CE on the correlation volume.
3. **A 32-path pool.** It is made of KMeans cluster medians of the PF and RAFT paths, with the pair path's high-frequency detail transplanted onto them (gain 0.75).
4. **The E272 router.**
   - Output = (1−f)·simplex/top-k aggregate + f·softmax(−risk/T)·paths, with f between 0.1 and 0.5.
   - risk comes from LightGBM lambdarank (or CatBoost YetiRank) on QC features.
   - The simplex weights are fitted by SLSQP from per-fold residual Gram matrices (`pool_submission_inference.py:1311-1325`, `refit_full_decoder_oof.py`).
5. **A deep cascade of damped corrections** (`track1_runtime/`, `tabular_5043_src/`, `release_meta/final_stack_5043.py`, `route2*.py`).
   - Each step is control + a·innovation, with a ≈ 0.1-0.35. Some step sizes are predicted by RF/ET models.
   - Steps are gated by hardness or confidence.
   - The last step is a Savitzky-Golay filter with window 257 and order 3.

The final stack scores 5.043 OOF, against 8.07 for the PF-on-pair-net branch on its own. Ridge appears only in caps and as one evidence head. The 5.409 "frontier" figure is flagged in the code itself as an all-fold crossfit exception, so it is optimistic.

### Module digest (algorithms and constants)

**Pair-net training through the decoder**
- Sources: `native_pair/train_screen.py:851-1098`, `nested_oof.py:406-591` and `train_evidence.py`.
- path = edges @ Pᵀ. P is the weighted-LS projection over gaps 1..32 with weights exp(−g/32)·g^−0.25 and ridge 0.008 (`native_pair/decoder.py:76-127`). Alternatively, `torch.linalg.solve` with smoothness 0.03 and anchor 100.
- The path loss has a DCT low-frequency term, an endpoint term and penalties on the first and second differences.
- The path-loss weight is set so its gradient is about 0.5× the edge-loss gradient (cap 100).
- Two regularisers: additivity Δ_LR = Δ_LM + Δ_MR (`train_screen.py:614-645`), and invariance to crop and context (`:266-317`).

**Hard-negative loss**
- Defaults: top-1 logit, 8-bin exclusion, margin 1 (`pairwise_core/model.py:2098-2158`). It is also used in `frontier_transformer/path_mode_ranker.py`.
- It is **absent** from `pairwise_simple_jul22/model.py`. That model's loss is SmoothL1 on the expectation + 0.1·Gaussian CE (σ 3, 193 bins).

**Correspondence raster** (`pairwise_core/model.py:1226-1285, 1323-1499`; `mega_semantic/faithful_pair.py`)
- A 97×97×18 outer-product map of the two windows: differences, |differences|, products, local-normalised values, gradients, offset and validity.
- A depthwise 2-D CNN runs on it, followed by a softmax per column.
- Then up to 16 steps of message passing: unary + 0.5·log(support pooled over ±4 states in columns x±1).

**Particle filter** (`pf_bank.py:139-196`, `cuda_pair_field_pf_kernel.cu:276-299, 404-487`)
- Resampling is quantile-bin reserved: particles are sorted by position into 4 or 8 bins, and each bin is guaranteed 1 or 4 children.
- 64 seeds are weighted by log-evidence. The result is shrunk 15% toward the anchor.
- Each particle carries a history ring, so pair factors can look back gaps 1..96. The deployed setting is gap 16 only, at weight 0-0.1.
- Fields are stored in bf16/fp16. The pair factor is clip(log p_nn − a·log p_prior, ±4).
- Where there is no reference, the likelihood is support·L + (1−support).
- In `clean_k9`, `prior_correction` is a repulsion term, +0.5·pc·r².

**Decoders**
- Forward filter with FFT convolution, plus fixed-lag smoothing over 384 rows (`pf_core/decoders.py`).
- Banded Viterbi (`late_heads/coherent_gr.py:6718-6786`):
  - emission: clip(z, ±4)² + 0.25·(∇z)²;
  - off-support cost: 16;
  - transition: t·Δ² with t ∈ {0.32, 1.28, 5.12}, each kept as a separate candidate;
  - |jump| ≤ 4.
- Slope-coupled transition (Δ − slope·gap/window)²/σ² (`screen_joint_tilt_decoder.py:75-154`).
- A (shift, velocity) second-order DP.
- Corridor transitions that sample 9 points along each step (`native_corridor_observation_chain.py:94-157`).
- Forward-backward posterior mean with per-node entropy.
- ICM over long-range pair factors.
- Block-candidate Viterbi with switch cost 0.25 + 0.1·|Δ|/16 (`route1_models.py:1027-1057`).
- Segment mosaic DP: 8 segments, with switch cost = the distance between candidates at the boundary.

**Candidate generation**
- Guide-tube re-decode: evidence − 0.5((s−guide)/σ)² for σ ∈ {4, 8, 16, 32} (`generate_submission_stage_guides.py:311-325`).
- 31 slope-offset hypotheses (±60, step 4) scored by a shared TCN.
  - Trained on deliberately corrupted base traces (`path_mode_ranker.py:3709-3814`).
  - Soft target softmax(−MSE/2σ²) with σ 3, plus CRPS and recentre consistency.
- Deliberately weak members for diversity: the rank-2 mode and the pointwise q25.

**Ranker and QC features**
- Every feature appears three times: raw, within-pool rank, and robust z ((x−median)/MAD, clipped ±20).
- **Nudge/offset probe** (`ranker_core/features.py:164-312`). Shift a candidate by ±2/4/8 (or ±6 including tilt) and re-score. If a nudge improves the score, the candidate is probably wrong.
- Pool density: k-th neighbour distance and radius counts.
- Worst-segment score: q75 over 8 segments.
- NCC at 3 scales, forward and reversed: peak, margin, entropy and width.
- Per-segment LGBM rankers whose stitched result is Gaussian-smoothed with σ 6/4/3 (`screen_nested_segment_marginal_ranker.py:81-306`).
- Directional-utility labels: cosine and optimal-shrink gain against the current residual.

**Label-free self-calibration**
- **Fake boundary.** Move the cut 25-400 rows earlier and re-run. The now-known part gives an error that weights the modes, and the spread across re-runs gates them (`nn_raft_like_jul28/self_calibrate.py`, `nested_stability_aggregate.py`, `nested_consensus_aggregate.py`).
- **Pseudo-prefix injection.** Inject slope, bow, stretch, step or sine errors into the known region. Each well keeps the decoder variant that undoes them; if fewer than 50% improve, fall back to identity (`late_heads/coherent_pseudocut.py`, `geometry_router.py`).
- **False-shift gate.** Turn a decoder off when it shifts known ground (`coherent_gr.py:6822-6867`).
- **Cycle-ratio router.** Compare the RMS of medium-gap (6-18) residuals with the RMS of short-gap (≤4) residuals between the edges and the path's own differences. Above the 70th percentile, switch to the fallback (`fit_track1_shallow.py:1203-1228`, `track1_inference.py:400-431`).

**Emission and appearance**
- Box-filter rolling correlation and affine RMSE in O(N), rank-normalised over widths 33-513 and weighted by reliability × support.
- Gaussian-window NCC and derivative-NCC, z-scored over the shift axis.
- Prefix self-calibration: an IRLS affine fit plus a 49-quantile map, and a truncated quadratic capped at 16.
- The PF reference blends the typewell with the well's own prefix (0.25-0.75).
- MAD-normalised lag-1/4/16 differences, which make the match gain- and offset-invariant.
- Multi-scale band-pass channels.

**Augmentation**
- A smooth random `grid_sample` warp applied to the cost volume and its label together (`screen_raw_tie_context_nn.py:538-562`).
- Re-cuts at 0.5, 0.65 and 0.8 of the known length (`data_bank.py:261-305`).
- Synthetic warped trajectories (`pairs.py:892-1010`).
- In the curve transformer:
  - Fourier dropout and band removal;
  - low-frequency gain drift;
  - monotone cumsum-exp warp;
  - span mask;
  - mixup, SUMix and cutmix;
  - template re-rendering.
- 4% point and channel dropout.

**Process**
- Develop on folds 0-1. A change is kept only if the pooled gain is ≥ 0.05 and no fold is worse by more than 0.05. Each kept recipe is frozen by sha256 and confirmed once on folds 2-4.
- Closed-form α sweep: SSE(α) = base + 2α⟨r,d⟩ + α²‖d‖².
- Per-fold Gram statistics are kept instead of full paths, which saves RAM.
- Three experiments were later marked invalid in the code: `well_residual_curve_v1` (dev and confirm data merged, a leak), `current_local_correlation_v1` and `segment_candidate_ranker_v2`.

**Kaggle**
- One subprocess per provider, each with 1 BLAS thread; `del` and `empty_cache` between providers.
- 10 wells per chunk, fp16 npz caches, and a prewarmed ProcessPool of at most 6 workers.
- Runtime guard: measured throughput scaled to 200 wells, ×1.35, + 120 s.
- TF32 off, deterministic algorithms on, and CPU-vs-CUDA PF parity tests.
- The Kaggle-vs-local drift came from **KMeans pooling**, not from the network. He tried quantising inputs, canonical ordering and Hungarian matching to fix it (`diagnose_*.py`).

### Transferable to ROGII-2 (ranked)
1. **Aggregate members late.** Decode each member separately and aggregate whole paths (median or central member). Averaging heatmaps first creates a phantom middle path at crossings.
2. **Slope-aware Viterbi.** Use a (position, velocity) state or a (Δ − local slope)² transition. Keep a κ ladder {0.32, 1.28, 5.12} as separate candidates. This targets identity swaps at X-crossings and complements monim's `dp_rate_ens`.
3. **Fragment-link scorer.** Build a correspondence raster (A's end window × B's start window, 18 channels) and score it with a small 2-D CNN trained with the hard-negative loss against neighbouring curves.
4. **Segment-wise identity DP stitching over a candidate pool.** The pool holds tracer modes, guide-tube re-decodes and weak members. The switch cost is the distance between candidates at the boundary. This targets fragmentation, crossings and recall.
5. **Label-free per-image QC.** Signals: the nudge probe (±2/4/8 px), a fake-boundary retrace of a confident segment, the cycle ratio and pool density. Use them to gate swaps and extra-curve proposals.
6. **Train offset and link heads through a differentiable LS integrator.** Multi-gap Δ with an LS projection, a path loss with a low-frequency term, and the additivity regulariser. This targets fragmentation and drift.
7. **Colourless images.** Self-calibrate appearance from the curve's own confident segments (IRLS affine plus a quantile map). Use gain-invariant lag-difference or NCC emissions, and a neutral likelihood support·L + (1−support) so gaps do not kill tracks.
8. **A RAFT-like K-mode refiner per curve.** 8 modes, a correlation pyramid, winner-take-all loss, and a late selection.
9. **Process and RAM.**
   - Use the dev/confirm gate.
   - Use closed-form α sweeps and Gram statistics.
   - Use fp16 caches, 1-thread subprocesses and chunks of 10.
   - Keep KMeans and other order-dependent pooling out of the deploy path, or seed it and order it canonically.

### Corrections to earlier statements
1. **Pass 4, 29th "Final entry ... per-well Ridge ticket blend".** This is wrong. The final entry is a RAFT + PF + pair-LS pool of 32 paths, an LGBM-risk/simplex router, and a damped correction cascade ending in savgol-257.
2. **"Mode-preserving resampling".** This is quantile-bin reserved resampling. The PF is one candidate family, not the main decoder. The deployed pair factor is gap 16 only, at weight ≤ 0.1.
3. **Hard-negative loss.** In aug4 it is in `pairwise_core/model.py` and `path_mode_ranker.py`, but not in the `pairwise_simple_jul22` PairModel. Re-check Pass 4's attribution to the jul25 snapshot.
4. **Graph LS** is also used as a training loss, not only as a post-hoc decoder.
5. **`clean_k9` PF `prior_correction`** is a repulsion term.
6. **`pairwise_core/submission_inference.py`** does LS integration, then a Huber tie correction (short and long wells split at 4,500 ft), then a fold mean. It has no PF.
7. **Size of aug4.** It is 181k unique lines, not 126k. The Pass 4 coverage gap for aug4 is now closed.

### Plan changes
- **#1 Viterbi.** Add a slope-state (or slope-coupled transition) variant, the κ ladder as separate candidates, a false-shift/nudge gate, and forward-backward entropy as per-row confidence.
- **#1b.** Widen it into a candidate pool, then do segment-wise identity-DP stitching (new, medium). Aggregate late; never average heatmaps at crossings.
- **New #10 (medium, cheap): a label-free per-image QC router.** It uses the nudge probe, fake-boundary retrace, cycle ratio and pool density to gate linking and extra-curve proposals.
- **#6/#7.**
  - Train link and offset heads through a differentiable LS integrator with the additivity regulariser.
  - Use a correspondence-raster CNN with hard-negative loss as the link scorer.
  - Keep the RAFT-like K-mode refiner as an option for #7.
- **Colourless.** Before any colour-specific model, add self-calibrated appearance and gain-invariant emissions.
- **Process.** Adopt the dev/confirm gate and sha-frozen recipes. Keep KMeans out of the deploy path.

### 5.A Per-chunk notes (from the chunk reads; file:line references)

#### Chunk 00

#### chunk00 notes: pavel 29th, submissions/aug4_5.19 (fit scripts, diagnostics, native_pair package)

##### 1. Diagnostics / reproducibility scripts (analyze_*, compare_*, diagnose_*, evaluate_*, build_*)
- Purpose: prove local (CPU/GPU) and Kaggle T4 runs give the same numbers, and find where they drift.
  compare_local_kaggle.py:98-112 runs a paired well bootstrap of the RMSE delta (10k resamples, CI95). The gate is a 0.02 RMSE loss (l.214-219).
  compare_t4_repeat.py checks that two runs on the same T4 give byte-identical output.
- **Main finding: the drift came from KMeans path pooling, not the network.** The pooling step resamples each candidate path to a 32-point signature and runs KMeans (10 clusters on 83 PF paths, 22 on RAFT paths; n_init=5, seed = SEED + well_id + offset). It takes the per-cluster median path, then adds 0.75*detail_delta.
  Refs: diagnose_clustering_stability.py:498-545, diagnose_pf_substitutions.py:284-292.
  Tiny float differences in the candidates flip KMeans labels, and that changes the pooled set. Fixes tried:
  - quantize the signatures before KMeans (q 0.001..16): diagnose_cluster_quantized_order.py:346-369
  - use a fixed-RNG init: diagnose_clustering_stability.py:519-528
  - put cluster medians in a canonical order: diagnose_clustering_stability.py:492
  - fit only on "stable" candidates (cross-run RMS <= threshold), then predict for all: diagnose_stable_pf_clustering.py:521-540
  - Hungarian-match restarts against a reference: diagnose_kmeans_reference_pairing.py:696-713
  - swap the unstable PF member (c105) for a sibling: diagnose_pf_substitutions.py:253-257
- diagnose_pair_member_outputs / _transition_cpu: runs the pair net with deterministic algorithms, TF32 off, and fp64 on CPU. Gaps (16,32,64) for c115 and (16) for c105.
- evaluate_tabular_shrink_reliability.py: a frozen dev/confirmation protocol. The dev folds (0,1) select a shrink scale (0..1) under two limits: dev RMSE may get at most 0.005 worse, and the local-vs-T4 gap at most 0.01 worse (l.185-199). The choice is frozen with a sha256 freeze file, then confirmed once on folds 2-4 (l.242-296).
  evaluate_endpoint_removal_reliability: removing the endpoint stage was rejected because the honest OOF got worse.
- build_package.py: tars the repo and scans it for forbidden private-test tokens (l.17, 55-62). The manifest records: no fold averaging, all NN models refit on 773 wells, tf32=false.
- **ROGII-2 transfer:**
  - Any clustering or argmax pooling of candidate curves (for example, de-duplicating traced polylines) is a source of non-determinism between machines. Quantize the inputs, use a fixed init with canonical ordering, or use Hungarian matching.
  - Use a paired per-image bootstrap to decide whether a local-vs-Kaggle or A/B difference is real.

##### 2. fit_*_all_data.py: second-stage heads, all refit once on the full OOF
Common pattern: build a candidate set → label each candidate by how far it is from the truth → learn a ranker or gain model → accept a candidate only above an OOF-fitted threshold, with a cap per policy.
- fit_route1_all_data.py:
  - XGB predicts log-MSE per candidate on 242 c242 + 48 raft + 58 pf paths (l.148-160).
  - Posterior = softmax over the top-k with a temperature; the prediction is reference + alpha*(posterior blend - reference) (l.163-182). Specs: (top-k, temp, alpha) = (2, 0.01, 0.5), (242, 0.2, 0.75), (8, 0.2, 0.5) (l.188-191).
  - A SequenceResidual net is trained on target minus stack, with loss MSE + 0.1*derivative-MSE (l.383-390).
  - A DCT-16 coefficient regressor models the residual (l.405-423).
  - A cross-bank "latent" scorer uses centered-log labels (l.426-463).
- fit_route2_all_data.py:
  - A catalogue of discrete "actions" (path perturbations). StandardScaler→PCA(25 whiten)→kNN(5/7) predicts per-action gain in arcsinh(gain/2) (l.711-723).
  - Primary/secondary thresholds come from a quantile grid that maximises total gain, then worst-fold gain, then coverage (l.734-780).
  - fit_threshold is used everywhere, with the threshold shifted down by 0.25*std (l.850-851).
  - RAFT confidence = z(top-1 minus top-2 logit margin) - 0.75*z(log error) (l.913-915).
- fit_route2_endpoint_all_data.py:
  - **ListwiseActionNet** loss = CE(softmax(3*target_gain), log_softmax(3*score)) + 0.5*smoothL1 (l.142-152). Snapshots at epochs 3 and 15 are averaged.
  - GP-like kernel ridge via eigendecomposition (l.164-182).
  - Policies are applied in priority order, each with a threshold and a cap on the number of wells (l.292-303).
- fit_route2_postpivot: CatBoost family classifier, kNN gain, PLS(5)+kNN residual, ExtraTrees. Priority/caps at l.380-381.
  fit_route2_spatial: kNN gain on spatial features with max 3 actions.
- fit_tabular_selected_all_data.py:
  - LGBM lambdarank over candidate groups. Labels are rank buckets (relevance16/32, l.345-362), and wells are weighted by difficulty or difficulty^2 (l.473-475).
  - transfer utility = -cos(correction, residual) (l.518-521). Segment heads predict rank, utility and optimal alpha (l.616-646).
- fit_tabular_base: convex simplex weights over the PF bank with an L2 pull to a uniform prior (penalty 10, SLSQP; l.71-112). CatBoost node classifiers (25 classes, sqrt class weights).
- fit_5231_linear / fit_track1_shallow: ridge fitted on sufficient statistics (gram, cross) with inner fold-CV over alpha, sign and clip-limit (5231:362-421). Modifiers are flat, progress, late = smoothstep((p-0.35)/0.5), and uncertainty (shallow:1256-1266). Coefficients are clipped to ±0.1.
- **Cycle router** (fit_track1_shallow.py:1203-1228). It compares the pairwise edge predictions with the state differences of the decoded lattice: cycle = edge - (state[r] - state[l]). It then computes the RMS of that residual for medium gaps (6-18) divided by the RMS for short gaps (≤4). A well above the 70th percentile of this ratio is routed to a different decode, with a gain of 0.5 and an off-band weight floor of 0.04.
- fit_native_selftest: simplex blend weights, bucketed by suffix length (median split, ridge 0.001).
  fit_population_surface: kNN over (x,y) of tvt+z with 256 nodes per well.
- **ROGII-2 transfer:**
  - (a) Score candidate tracings with a learned ranker. The label is the per-candidate error; use listwise CE with a softmax target over candidates. Do not hand-tune the score.
  - (b) "Gated corrections": every post-fix (crossing swap, gap bridge, extension) is accepted only when its confidence is above a threshold fitted OOF to maximise net gain, with a per-image cap.
  - (c) The cycle-consistency residual (direct long-gap prediction vs the sum of short-gap ones) is a cheap reliability and identity-swap detector.

##### 3. native_pair package (the pairwise delta net, keypoint domain)
- config.py: all switches.
  - Data: grid 384 keypoints, window 97, train_gaps 1..32 (powers of 2), boundary_pair_probability 0.05.
  - Model: offset_bins 193 over ±96, soft_label_sigma 3, softmax_loss_weight 0.1, regression_scale 20.
  - Training extras: subdivision_consistency (triplets), fixed_gap_moment, boundary_context_consistency.
  - Augmentation: synthetic_state warp (slope 0.03-0.5, stretch, curvature, sinusoidal warp).
  - Path loss: low-frequency modes, quartile and endpoint terms, teacher blend.
- data_bank.py:
  - Each well is resampled to 384 keypoints with 11 channels (l.17-29). Normalisation is a robust IQR z-score clipped to ±8 (l.44-59).
  - **Artificial boundaries** (l.261-305) clone each well with the cut moved to 0.5, 0.65 or 0.8 of the prefix, or into the suffix. This multiplies the training data, and artificial copies are excluded from evaluation.
  - Typewell reference: GR binned at 1.25 ft, then robust affine calibration of the typewell GR to the visible GR with IRLS-Huber (l.62-76, 495-511). Prefix-to-typewell shift search uses a ±48 grid with a quadratic penalty (l.546-567). Prefix context includes tail slopes over 8..2048 rows.
- prefix_registration.py:30-112:
  - Gradient-correlation shift likelihood: logits = -8*(1-corr) - 0.5*(s/σ)², with a penalty for partial support.
  - Soft-argmax gives the mean and variance. Three window widths (128, 256, 384 ft) are fused by inverse variance.
  - **Transfer:** robust, uncertainty-aware estimation of a local offset between two signals.
- decoder.py:
  - Closed-form LS integration of edge deltas over all gaps. Weights are exp(-gap/32)*gap^-0.25, ridge 0.008.
  - The **projection operator is precomputed once** (l.76-96), so decoding is a single matmul, edges @ Pᵀ (l.111-127).
  - Sparse native and hybrid variants: l.130-281.
- model.py:
  - PairModel: a dilated residual Conv1d (dilations 1,2,4,8, k=5) over the concatenated endpoint windows [L, R, R-L, |R-L|, plus shifted differences at shifts ±2..16] (pairs.py:1116-1156). Pooling = centre + mean + max.
  - **CorrespondenceMap** (l.1226-1285): an 18-channel 2-D outer raster of left×right window features (values, differences, abs differences, products, local-normalised, gradients, xyz distance, relative offset, validity). It goes through depthwise 2-D conv blocks, i.e. a RAFT-style cost volume.
  - Structured typewell head (l.1611-1650): per-endpoint state softmax, then FFT cross-correlation gives the delta logits (already known). Variants: raster alignment, plus **message passing** (l.1493-1516): state logits += 0.5*log(avg-pooled neighbour-row probability). This is a cheap soft-DP smoothing along the path.
  - Learned gate between the direct and structured heads, using entropy and peak statistics (l.1685-1752).
  - Output: softmax over 193 bins. Loss = smoothL1(expected) + 0.1*CE against a Gaussian soft label with σ=3 (l.1891-1903). Point estimate = median of the distribution (l.2231-2242). The predicted std is exposed (l.2250).
  - Hard-negative loss (l.2156-2216): softplus(margin + logsumexp(top-k negatives at |d|≥8) - positive) — already known.
  - Antisymmetry option: average f(L,R) with flip(f(R,L)) (l.1108-1115).
- pairs.py:
  - sample_pairs picks a random gap, with 5% of pairs anchored at the boundary (l.33-84). Budgeted graph pairs subsample long gaps to 512 edges.
  - The typewell window match turns a prefix slope prior into a pattern-matched state likelihood (l.1275-1332).
  - synthetic_state_window (l.924-1010) replaces GR with typewell GR sampled along a random warped trajectory. This is synthetic supervision for the matcher.
- nested_oof.py:
  - Each outer fold gets its own inner fold, which picks the epoch count; the model is then refit on the outer training folds (l.53-82, 735-753).
  - **Path loss** (l.406-591): sample a non-overlapping lattice with a random residue per gap, predict expected edges, apply the precomputed projection to get states, and take the loss against the true states. The **gradient balancing** adaptive weight is ‖∇edge‖/‖∇path‖, clamped at 100 (l.540-562). BatchNorm is frozen during this phase.
- evaluation.py: pair RMSE by gap, path RMSE by horizon quartile, short/long split at 4500 ft.

##### Most transferable to ROGII-2 (specific)
1. **Multi-gap offset prediction + LS integration** (decoder.py, plus the path loss in nested_oof). For each curve, predict the x-offset between rows y and y+g for g in {1,2,4,..,32}. Solve one weighted least-squares problem with a precomputed projection matrix. Long gaps tie the solution together, so one bad local edge cannot cause drift or fragmentation. Train end-to-end through the projection with gradient balancing.
2. **Cycle-consistency detector.** Compare the direct long-gap prediction with the sum of short-gap ones, using the ratio of medium-gap to short-gap residual RMS. A high value flags an identity swap or wrong branch at a crossing. Route those cases to a fallback decoder.
3. **Correspondence cost volume** between two row windows (18 engineered channels, then 2-D conv). This is a feature design for deciding which curve continues where at crossings, especially in colourless images where only shape and slope are available.
4. **Soft-DP message passing** over per-row state logits (model.py:1493-1516). A cheap differentiable smoothness prior inside the network, before Viterbi.
5. **Gated, capped post-corrections** with OOF-fitted thresholds, plus listwise CE ranking of candidate curves (fit_route2*). Apply this to recall: propose extra or extended curves and accept them only when the predicted gain is above the threshold.
6. **Artificial re-cuts and synthetic warps as augmentation:** re-crop images with different visible extents, and synthesise warped curve trajectories (pairs.py:924-1010).
7. **Determinism:** avoid KMeans-label-dependent pooling, or quantize its inputs and use a canonical order. Lock TF32 and use deterministic algorithms.
8. Smaller items:
   - Median of the softmax distribution as the point estimate, Gaussian soft labels with σ=3 bins, and the predicted std used as edge confidence.
   - Antisymmetric averaging of f(L,R) with f(R,L).

##### Corrections / additions to the known context
- In this package the decoder is a weighted multi-gap LS with a closed-form projection (not only "graph LS"). The weights are exp(-gap/32)*gap^-0.25 with ridge 0.008.
- A training-time path loss backpropagates through the LS projection. It was not just used post hoc.
- Candidate pooling before Ridge/stacking is KMeans cluster medians (10 PF + 22 RAFT = 32 paths) + 0.75*detail_delta. This was the main source of non-determinism between machines.
- The final stack is not just a Ridge per-well blend. It includes:
  - XGB/LGBM candidate scorers and lambdarank;
  - kNN/PCA action-gain policies with OOF thresholds and caps;
  - a cycle router;
  - savgol-257 suffix smoothing (audit_tabular_runtime_ablation.py:55);
  - an endpoint correction ramp = 1.25*smoothstep(dist/0.2)*clip(±8).

LINES READ: 14208 of 14620 (I skipped README.md 156, CURRENT_5P043_LINEAGE_RUNTIME_AUDIT.md 170 and NUMERICAL_RELIABILITY_REPORT.md 86, which were allowed to be skipped as covered elsewhere). Every other file was read in full. train_screen.py is imported by nested_oof but is not in this chunk.

#### Chunk 01

#### chunk01 notes: pavel ROGII-1 29th place, aug4_5.19/package_src/repo

All paths are relative to package_src/repo/.

##### 1. native_pair/train_screen.py (pair delta-net trainer, 1196 lines)
- The pair model predicts Δ = state(right) − state(left) for (left,right) node pairs. It is trained with many auxiliary losses:
  - **End-to-end path loss through the LS integrator** (L851-1098). Predicted edge deltas for the full edge template of a well (`budgeted_graph_pairs`, or a random non-overlapping lattice via `nonoverlap_lattice_template`) are multiplied by a fixed projection matrix `edge_projection(...)` (the least-squares graph solve). This gives node states. The loss is then on the integrated path (`path_state_objective` L53-121), so the net is trained *through* the decoder.
  - Path objective terms: smooth-L1 on residual/20; optional tail weight (0.25+pos)^p, which weights later nodes more; a low-frequency loss that projects the residual onto the first K cosine (DCT) modes; quartile-point and endpoint terms.
  - **Gradient balancing** (L1060-1082). The path weight is set adaptively to w·‖∇edge‖/‖∇path‖ at the outputs, clamped to a max. This stops the path loss from swamping the per-edge loss.
  - **Teacher path blend** (L448-452, 1004-1053). A frozen copy of the initial checkpoint is the teacher. The path loss is mixed between the target and the teacher's integrated path, which preserves behaviour while fine-tuning.
  - Activation checkpointing per forward chunk (L917-925) to fit a whole well's edges in memory.
- **Subdivision (additivity) consistency** (L614-645, 774-808): for each pair (L,R) with midpoint M, penalise smoothL1((Δ_LR − Δ_LM − Δ_MR)/scale). This is self-supervised path additivity.
- **Fixed-gap moment loss** (L246-263, 581-613): for every edge of one gap in a well, penalise the *mean* residual per well, i.e. per-well bias.
- **Coherent bias loss** (L228-243): per-well endpoint bias = Σ gap·r / Σ gap², taken toward 0.
- **Boundary-context consistency** (L266-317, 809-840): the same physical interval is seen from the original well and from an "artificial boundary" copy. Their residuals should be equal, which gives invariance to the context/crop position.
- Other details:
  - Wells per batch are grouped (`assign_grouped_wells` L195-225), so per-well losses have several pairs to work with.
  - Well sampling ∝ length^power (L400-406).
  - Short/long span roles split at suffix span 4500.
  - EMA weights are used for evaluation.
  - Staged training: the structured unary/hard-negative pretrain is frozen after N epochs (L135-192, 496-517).
  - Training uses bf16 autocast and gradient clipping, with early stopping by patience on the path RMSE of the selection fold.
- **Correction to known context:** the delta net is not only trained per edge. It is also fine-tuned end-to-end through the LS graph projection (a differentiable integrator) with gradient-norm balancing, plus subdivision and context-consistency regularisers.

##### 2. Candidate pool + selector (build_e272_candidates.py, e272_selector/*, e272_submission.py)
- build_e272_candidates.py:
  - Pool = KMeans cluster **medians** of the PF paths (10 clusters) and RAFT paths (22 clusters), giving 32 candidates (L33-51, 94-112).
  - Signature = path resampled to 32 points.
  - High-frequency "detail" from the pairwise-delta path is transplanted onto each median: median + 0.75·(detail − blur(detail) − (median − blur(median))) with blur σ = 0.04·256 nodes (L54-68).
  - So: low frequency comes from the robust ensemble, high frequency from the sharpest model.
- features.py:
  - Per-candidate features (L390-549): render the observed signal along the candidate path (`render_gr`, an interp of the typewell); compare at 4 Gaussian scales (0, 2, 6, 16); compute correlation, standardized MSE/MAE, prefix-calibrated affine residual, per-candidate affine fit gain and derivative correlation.
  - Geometry features: deviation from the median path, slopes, curvature, and nearest-neighbour distances among candidates (crowding).
  - Every feature is also given as a **within-well rank** (L543-549).
- neural_screen.py (PosteriorModel L3044-3255):
  - Each candidate is a token made of a summary MLP, a 1D dilated CNN over [obs, rendered, diff, |diff|, product] (5 channels), a path MLP and a slot embedding.
  - **Set-transformer blocks** (SetBlock L3018-3041, MHA over the 32 candidates) are followed by a softmax over candidates.
  - Loss (L3450-3493) = MSE of the **weighted-mean path** vs target (/8) + 0.12·CE to a soft target (top-2 = 0.5/0.5, or softmax(−rmse²/25)). Rows are weighted by length.
  - Optional prior logit input, and slot dropout (element or candidate mode) to stop it memorising slot identity.
- screen_lgbm.py: LGBM regressors on relative log-RMSE, log-RMSE, listwise targets, and a lambdarank ranker. Aggregation is top-k mean or softmax with a temperature (L4725-4790).
- calibrate_role1.py:
  - Pooled RMSE of a convex blend is computed from per-well Gram sufficient statistics (L658-691). Any weight vector can be scored in O(K²) without touching paths.
  - Calibration grid: temperature, family scale (`raft_scale`) and slot-0 blend.
- cluster_density_role1.py:
  - **density_transform**: w·density^e, where density = Σ Gaussian kernel of pairwise path distances. A consensus/mode boost; selected bandwidth 0.5, exponent 2.0 (used in submission L5185-5190).
  - Also tried: diffusion of weights and connected-component cluster mass.
- directional_teacher.py: builds a teacher target by Frank-Wolfe-like steps on the simplex toward the target, with a bounded step (L1182-1289).
- e272_submission.py:
  - Long cascade: 6 nets → transform → regime split by well length (thresholds 4188/5405 rows) → density → geometry nets.
  - Then rank-penalty updates: `apply_penalty` = log prior − β·rank(evidence), then renormalise. The evidence includes neighbour-well typewell stacking, prefix shift/affine alignment, self-GR, and the implied surface.
  - Then Ridge "e192/e224/e227" evidence on 262 features plus posterior geometry features (kernel neighbour mass, distance to the mixture).
  - Final step: simplex-projected stacking (`project_simplex` L5759-5768).
  - Final prediction = weights @ paths (L5904-5907).
- **Correction to known context:** "Ridge per-well blend" is in fact a candidate-posterior selector: a set-transformer plus LGBM rankers over a 32-path KMeans-median pool, with rank-penalty evidence fusion and density/consensus reweighting. Ridge is only one evidence head inside that.
- evaluate_parity.py / export_raft_raw.py: Kaggle-vs-local parity checks (bootstrap 95% CI on paired per-well differences), deterministic torch flags, and the RAFT candidate export.
- Feature modules — ROGII-1-specific physics: neighbour typewells by xy, prefix shift/affine search, implied surface, prefix self-GR.
  - neighbor_typewell_*.py: shift alignment by correlation search with a penalty, then nanmedian stacking of aligned neighbour curves.
  - prefix_typewell_shift/affine_features.py: grid search over shift and scale with a quadratic penalty (shift pen 0.02, scale pen 0.03).
  - prefix_self_gr_features.py: self-rendering, with a coverage mask from `distance_transform_edt`.
  - implied_surface_features.py: robust 3-sigma refit slope.
  - geometry_features.py: ridge priors.

##### 3. late_heads/* (post-hoc residual "direction" heads, all with the same protocol)
- **Protocol** (every head):
  1. Generate a catalogue of target-free correction directions d per well.
  2. Load targets only afterwards (freeze file + sha256 of dependencies).
  3. Score parent + s·clip(d) with closed-form SSE = base + 2s·cross + s²·norm (coherent_gr L7001-7025, final_smoothing L7930-7970). Pick by pooled RMSE.
  4. Accept only if gain ≥ 0.05 and no fold regresses by more than 0.05 (dev folds 0,1 only; the confirmation fold is unopened).
- coherent_gr.py — **banded Viterbi offset decoder** (`decode` L6718-6745, numba):
  - States = offsets −24..24 ft (step 1 or 0.5); max state jump 4 ft per node.
  - Transition cost = t·Δoffset², t ∈ {0.32, 1.28, 5.12}; prior 0.252·off² at the start, 0.002·off² per node.
  - Emission (L6765-6786) = clipped (±4σ) standardized residual² of the affine-calibrated typewell signal along base+offset, optionally + 0.25 or 1·gradient residual², or Huber. Out of support costs 16.
  - Calibration (L6789-6819) is fitted three ways: prefix, suffix or hybrid.
  - **False-shift gate** (L6822-6867): run the same decoder on the known prefix window, where the truth is known. If it "hallucinates" a shift (RMS > 2/4/8) the correction is disabled. Credible = falseshift ≤ 4 and cost_gain ≥ 0.05.
- coherent_pseudocut.py / geometry_router.py / lateral_prefix.py — **synthetic pseudo-cut self-calibration**:
  - Take known windows before the cut (`pseudo_windows` L7200-7208: length clip(suffix/4, 384..1024), up to 2 windows).
  - Corrupt the truth with known perturbations:
    - coherent_pseudocut: slope ±8/16, sin bow ±8, late quadratic.
    - geometry_router L8103-8128: stretch 1-2%, smoothstep late/step segments, mid bump, 2- and 3-phase sines.
  - Run every decoder variant and pick, **per well**, the decoder/strength/clip that best undoes the synthetic error (mean / q75 / worst ratio; top-1 or top-3 averaged, L7223-7292). Apply it to the real suffix only if it improved ≥50% (loose) or ≥75% (strict) of cases.
  - geometry_router combines 36 typewell decoders + 48 lateral-self decoders as the action set, with an identity abstention.
- lateral_prefix.py / lateral_self_highres.py — the reference built from the well's own known part:
  - Split the prefix into monotone up/down runs (sign of the smoothed slope, threshold 0.003, median filter 9, min run 24 rows).
  - Bin the signal per 0.25 ft of depth, take a median per bin → a reference map per direction.
  - Viterbi over state=depth, where the emission picks the direction channel from the sign of the transition (L11020-11083).
  - `pseudo_evidence` cross-validates the gamma between two pseudo-cuts (L11122-11170).
- lateral_self_knn.py: kNN (cKDTree) in a multi-scale descriptor space (level, shape, joint) plus depth/scale. The match is soft-weighted; confidence = exp(−d)·exp(−spread); pseudo-holdout reliability gates it (L11284-11404).
- gr_tools.py:
  - Shift posterior over ±48 (step 3) from local NCC at windows 5/11/21, robust and gradient scores. Hybrid = 0.45/0.25/0.20/0.10 of standardized scores.
  - Decoded three ways: MAP, posterior mean, Viterbi (smoothness 0.075).
  - Confidence = (1 − entropy/log K)·multiscale agreement exp(−std(argmax across windows)/12).
  - Ridge on these directions with a progress basis (global, linear, 3 tents).
- retained_edge.py: LGBM predicts **edge residuals** for gaps 1..64 plus 24 anchor edges from the boundary. They are integrated by weighted LS (weight e^(−gap/τ)/√gap, anchor weight a, L12688-12698). This is the same graph-LS trick, applied to residuals.
- retained_node.py: per-node LGBM residual with a shape bank (smoothing, ramp500, late1500, mean-only, shape-only) and top-k% utility gating.
- final_smoothing.py / smoothing_utility.py / carrier_utility.py:
  - Smoothing catalogue: Gaussian, Savitzky-Golay, DCT-truncation, robust IRLS polynomial, prefix-joined smoothing with a cosine taper, and PCA projection onto target-shape PCs.
  - LGBM ranker + utility/alpha/gain/risk regressors choose which carrier direction to add. Utility = cosine(−residual, d); alpha* = clip(−cross/‖d‖²); gain = ‖Δsse‖/sse.
- highres_benefit.py / lateral_self_benefit.py: LGBM predicts the per-carrier projection coefficient clip(⟨r,d⟩/‖d‖², 0, 1), sample-weighted by energy; then a top-k% keep and shrinkage.
- native_selftest.py: each well picks a linear extrapolator by holdout on its own prefix. Blending is a simplex-QP (projected gradient), binned by self-test diagnostics.
- pseudocut_basis.py: ExtraTrees predicts the residual curve at 9 or 17 nodes from prefix pseudo-cut features.
- semantic_*.py: per-node LGBM on residual/32, weighted by (0.5 + progress); source-CV chooses the blend.

##### 4. Transferable to ROGII-2 (scanned multi-curve tracing)
1. **Self-supervised decoder calibration per image (pseudo-cut trick).**
   - On image segments where we are confident of the trace (high-confidence regions, or synthetic renders), inject known perturbations into the trace: shifts, slope, bump, stretch, a step at a crossing.
   - Run our Viterbi/link variants and choose per image the variant and strength that recover the truth. Abstain (identity) if fewer than 50% of cases improve.
   - Fits colourless or odd-style images where global hyperparameters fail. Source: coherent_pseudocut L7223-7292, geometry_router L8103-8128.
2. **False-shift / hallucination gate.**
   - Run the decoder where the answer is known, e.g. a region whose identity is clean. If it moves the trace by more than X px, disable that decoder for this image.
   - Directly reduces identity swaps caused by an over-eager tracker. Source: coherent_gr L6822-6867.
3. **Train the per-row model through the decoder.**
   - Our "pair deltas" correspond to per-row x-increments or links. Integrate them with a fixed LS projection matrix (differentiable) and put a path loss on the integrated curve, plus low-frequency DCT and endpoint terms.
   - Use gradient-norm balancing between the edge loss and the path loss.
   - Fights fragmentation and drift. Source: train_screen L851-1098, L53-121.
4. **Additivity consistency loss**: f(a,c) = f(a,b) + f(b,c). It is cheap and self-supervised, usable on unlabeled scans for any pairwise/offset head. Source: train_screen L614-645, 774-808.
5. **Crop-position invariance**: the same interval seen in two different crops/contexts should give equal residuals. Applies to our tiled U-Net seams. Source: train_screen L266-317, 809-840.
6. **Banded Viterbi with robust clipped emission + gradient term.**
   - Emission = clip(z, ±4)² + 0.25·(gradient z)²; out-of-image cost 16; quadratic transition with max jump; tiny drift prior.
   - Multiple transition strengths are kept as candidates rather than one choice.
   - This is our Exp 3 decoder recipe. Source: coherent_gr L6718-6786.
7. **Candidate-pool selector.**
   - Generate many full-curve hypotheses per curve: different decoders/nets, cluster medians.
   - Transplant high-frequency detail from the sharpest model onto the robust low-frequency median (build_e272 L54-68).
   - Score with a set-transformer over candidates, trained on the weighted-mean-path loss + soft top-2 CE.
   - Consensus density boost w·density².
   - For ROGII-2: per curve, choose among link/Viterbi hypotheses; density helps pick the consensus trace through crossings.
8. **Shift posterior from multi-window NCC.** Confidence = entropy × cross-scale argmax agreement. Use it to gate corrections near crossings or faint ink. Source: gr_tools L8597-8704.
9. **Monotone-run reference.** Curves go up and down; build separate references by direction and pick the emission channel from the transition sign. Probably low value for y-monotone curves. Source: lateral_self_highres L10955-11083.
10. **Closed-form scoring of s·direction catalogues.** SSE = base + 2s·cross + s²·‖d‖². It sweeps thousands of post-hoc corrections cheaply on OOF, with a strict gain ≥ 0.05 and no-fold-regression gate to avoid overfit. Good discipline for our linking-parameter sweeps (Exp 2).
11. **RAM:** keep per-well Gram sufficient statistics instead of paths (calibrate_role1 L658-691). Use activation checkpointing for whole-graph losses.

LINES READ: 15266 of 15266 (all 46 files; late_heads/__init__.py and e272_selector/__init__.py are 0-1 lines). No files skipped.

#### Chunk 02

#### chunk02 notes — pavel ROGII-1 (aug4_5.19) late_heads/well_curve.py + mega_runtime/*

Overall: mega_runtime is a large research harness. Most files are nested-CV "screen_*" / "infer_*" scripts
around a handful of real ideas. Every stage is role-clean: source roles must be "double excluded"
(outer fold and own fold), scored targets never opened, artefacts written via .temporary.npz then replace.

##### Data / representation (data.py, config.py)
- Each well's unknown suffix resampled to 384 fixed nodes (data.py:174, config.py:12); target = tvt - tvt[anchor]
  (anchored deltas). native_prediction interpolates node path back to native rows (data.py:278).
- Features per node: gr, md/x/y/z deltas, gradients, robust-normalised (IQR/1.349, clip ±8) (data.py:25-40,189).
- Typewell reference sampled on state grid anchor±256 (state_radius) after binning typewell at 1.25 ft
  (data.py:95,213); **reference calibrated to observed GR by robust affine IRLS fit on visible prefix**
  (data.py:54-63, 221-226: 4 Huber-like reweights, weight=min(1,1.5*scale/|r|)), then normalised by suffix GR
  median/robust scale. -> ROGII-2: per-image robust affine calibration of template intensity before matching.
- pseudo_fraction (data.py:130-153): build pseudo-cuts by moving the known/unknown cut forward 10..50% to
  create more training/meta-training examples (infer_pseudocuts.py runs p10..p50).

##### Pairwise evidence + graph decoding (model.py, decode.py, infer_role.py, pairs.py*)
- EvidenceModel (model.py:58-181): endpoint 1D dilated resnet on 97-wide windows at both nodes + 2D
  "correspondence" CNN on outer-product channels (diff, |diff|, product of raw/local-normalised GR and
  gradients, geometry, validity) -> 193-bin categorical over delta ∈[-96,96]; plus softplus-gated reference
  logits. Loss = soft-label CE (sigma 3) + 0.5 smoothL1(expected) + 0.15 endpoint (model.py:189-197).
- decode.py: weighted least squares on sparse incidence graph with multi-gap edges
  (gaps 1..96, config.py:17), weights = 1/max(var,4), optional 2nd-difference smoothness relative to z,
  anchor weight 100 (decode.py:33-66). Emits a **candidate bank** of ~40 paths: mean/median/mode × edge subsets
  (all/short≤24/local≤8/multiscale) × smoothness, physical extrapolation from prefix slope, blends, and
  parametric perturbations (ramp/arch/S-shape) around a center (decode.py:69-138).
  -> ROGII-2: decode a curve from many pairwise (multi-gap) relative-offset estimates by sparse WLS,
  weights from predictive variance; generate several decodes (mean/median/mode, local vs long edges) and pick/blend.
- infer_strong_pair.py: same, plus unary (absolute state) mean/median paths (infer_strong_pair.py:77-87).
- infer_faithful_pair.py graph_projection: dense LS with weights exp(-gap/18) precomputed once (infer_faithful_pair.py:23-34).

##### faithful_pair.py (pair model with structured FFT term) — confirms known context
- 98-channel pair window incl. shifted differences at ±2..16 (faithful_pair.py:377-395); 2D correspondence (18 ch).
- _structured_logits (231-258): per-endpoint attention over typewell state hidden (513 states) with learned
  Gaussian prior on centre -> softmax -> FFT cross-correlation of two endpoint posteriors -> delta logits.
  Final = direct head + softplus(scale)*structured. Loss: smoothL1(mean)+0.1 CE(sigma3)+0.1 unary CE.
- Pair sampling: 95% short gaps 1..24, 5% boundary left=0 (418-426). channel dropout 0.04 augment.

##### integrated_pair_path.py (end-to-end differentiable)
- Node encoder -> unary logits over 513 states (cosine attention vs reference + learned per-node Gaussian prior,
  centre 128*tanh, scale 8..64) and pair logits over 193 deltas for all multi-gap edges, with a soft penalty
  tying pair delta to unary delta (238-240). Pair means integrated by **fixed precomputed LS projection matrices**
  (local / all 1/sqrt(gap) / long) inside the network (56-64, 243-245) -> differentiable path.
- 6 candidates (3 pair-integrations, unary mean, prefix extrapolation, direct) softmax-gated per well, then a
  decoder predicts low-frequency correction (pooled to 16 nodes, upsampled) + 8 hypotheses with **min-over-
  hypotheses loss** (multiple-choice learning) (286-294, 333-339). Loss weights at 368-376.
  -> ROGII-2: differentiable "integrate local slopes via LS projection" layer; MCL hypotheses for ambiguous crossings.

##### candidate_posterior.py / coefficient_posterior.py / deterministic_ / marginal_ / nested_candidate_posterior.py
- Candidate grid around a center path: endpoint ±64 step4 × arch ±32 step4 × S-shape {±16,±8,0} = 33*17*5=2805
  (candidate_posterior.py:16-18,34-40). Features per candidate = rendered-typewell vs observed similarity at 4
  smoothing scales, 4 quarters, gradients, shift-robustness (±6,±12 shifts), geometry (60-168).
- LGBMRanker lambdarank, graded relevance 30*exp(-(rmse-best)/4) (220, 282-299); decode policies top-k mean or
  rank-exponential weighted mean; policy chosen by inner CV (308-320, 352-370). Oracle RMSE computed analytically
  from quadratic form (249-257).
- coefficient_posterior: directly regress the 3 basis coefficients (ridge/LGB L1/ExtraTrees) from summary of the
  candidate feature table, blend with ranker parent (blends .25..1).
- deterministic_candidate_posterior: brute-force choose (single feature, direction, top-k/exp policy) by CV SSE.
- marginal_candidate_posterior: ridge on per-candidate features predicting rank of SSE gradient; reweight a centred
  Gaussian prior via exp(-beta*evidence), beta per row-count tercile regime.
- nested_candidate_posterior.py: transformer over candidates -> log-prior + 3*tanh(score) softmax mixture,
  sigmoid gate toward base (init -1.5), plus low-dim correction basis (poly+sines); candidate dropout 0.08.
  -> ROGII-2: "generate many candidate curves + learned ranker/mixture" as a post-stage for each curve.

##### gr_path_posterior.py — HMM correction (forward-backward)
- States = corrections -72..72 step 2 around base path; emission = Huber(rendered typewell - observed GR) at
  3 smoothing scales (0,2,6 weights 1,.5,.25), +3 penalty outside typewell support, masked by validity
  (49-79); Gaussian transition with scale 2 or 4, magnitude prior N(0,64); mean (posterior expectation via
  forward-backward) or mode (Viterbi) decode (82-119), then gaussian smooth 1 and re-anchor.
  -> ROGII-2: posterior-mean (forward-backward) instead of Viterbi argmax gives smoother, less jumpy traces.
- joint_vertical.py: 2-D state (shift, tilt) per 33 tie points; tilt marginalised (logsumexp) or profiled,
  then Viterbi with transition expecting shift change = coupling*slope (140-171). Reference model includes a
  local registration shift estimated by gradient correlation over windows 128/256/384, weighted by 1/(var+16)
  (22-101).

##### direct_path.py / direct_path_distribution.py / infer_direct_path*
- Transformer (6 layers, 192 wide, 320 tokens) on suffix tokens with random Fourier features of x,y,
  mismatch-vs-reference token embedding tanh((gr - ref)/0.625) over 65 candidate offsets (direct_path.py:304-314);
  conv encoders of prefix/reference + scalar history slopes. Output q = tvt+z per token; zero-init head.
- Training augment: multiple cuts every 128 rows ±16 (64-68) and endpoint cropping 80-95% for 25% wells (209-229).
- Distribution variant adds categorical head over offsets; inference fuses 0.5*(regression+categorical expectation),
  and quartic polynomial projection of the path as extra candidate (infer_direct_path.py:14-17).

##### Misc harness files (read; little transferable)
- audit_prediction_pool.py: scan candidate artefacts, closed-form best blend weight per candidate via quadratic
  SSE in w (fold_quadratic, 29-46), gate both folds within +0.05.
- evaluate_role.py: sum-to-1 constrained ridge stacking via KKT system (15-22).
- diagnose_pf_bank.py: well-oracle vs row-oracle RMSE of candidate banks (upper bounds).
- extract_named_candidate.py, make_pf_center_role.py, infer_pseudocuts.py, infer_refiner.py, infer_pf_bank.py,
  infer_faithful_pf_bank.py (pair field at single gap 16 -> PF predict_modes), infer_integrated_pair_path.py,
  infer_synthetic_corrector.py: thin wrappers.
- late_heads/well_curve.py: Ridge on DCT descriptors (24+16 coeffs of path, GR, rendered-minus-observed, carrier
  deviations) predicting a 17/33-node correction, gaussian smoothed, clipped ±32, scaled by .1/.25/.5; gate
  gain>=0.05 & each fold >= -0.05. Historical recipe ridge1000_n33_s0.25.
- neural_candidate_path(_v2).py: per-node softmax weights over candidate bank via dilated 1D resnet
  (dilations to 64), bias init = log prior; v2 adds 3-coef basis + local correction multiplied by progress.
- node_path_booster/regressor: per-node LGBM/ridge on 64-node features predicting target/64, smoothed.

##### pairs.py / pf_bank.py / refiner.py / pf_coefficient_regressor.py
- pairs.py: pair sampling 90% short (1..24) up to 96, 8% boundary left=0 (21-34). _reference_logits (100-117):
  non-learned prior for delta = FFT cross-correlation of the two endpoints' Gaussian match maps exp(-0.5(gr-ref)^2)
  over typewell states; clamp ≥-12. path_pairs: subsample long-gap edges to a budget (130-149).
  -> ROGII-2: cheap analytic "template-match cross-correlation" prior for relative offset between two rows.
- pf_bank.py PF (CORRECTION/detail to known context): state u=tvt+z with rate (slope) and momentum 0.999/ft,
  process noise .005*sqrt(dmd), rate noise .002 (17-30, 249-260); likelihood = clipped Gaussian GR residual
  (clip 16) vs reference = typewell blended with prefix-observed curve (prefix_weight .25/.5) (221); pair-net
  log-prob at gap 16 added with weight {0,.03,.1} using particle history buffer (267-278). 64 particles × 64 seeds
  × 36 configs batched on GPU; ESS<0.5N resample. **Mode preservation = "binned" resampling**: particles sorted
  by u, split into 4/8 quantile bins, each bin guaranteed 1 or 4 offspring (golden-ratio offsets), rest systematic
  (139-196). Seeds combined by softmax(log evidence) (298-300); final shrink 15% toward anchor (301).
  GR noise sigma estimated from prefix residual vs typewell, clipped 10..60 (101-103).
  -> ROGII-2: per-curve tracker with quantile-bin-reserved resampling keeps alternative hypotheses alive at
  crossings; evidence-weighted multi-seed averaging.
- refiner.py PosteriorRefiner: dilated resnet over 32 nodes; softmax weights over candidate bank (prior logit +3 on
  center), + 5-basis (ramp, arch, S, sin, sin2) correction scaled (48,24,24,16,12), + local tanh*24*progress
  residual (141-209). Loss includes point, 1st-diff, 2nd-diff (curvature) error terms (212-217) + oracle-candidate CE.
  Pseudo-cut roles weighted 1, official 4 (107).
- pf_coefficient_regressor.py: LGBM per basis coefficient on sequence summaries (mean/std/first/last/quarters).
- node_path_regressor.py: per-node features (candidate nodes, gradients, summaries, raw, rendered ref, progress, prefix)
  ridge -> target/64, gaussian smooth, anchored, clip ±160.
- refiner_loss (refiner.py:212-221): point + .25 diff + .10 curvature + .25 endpoint + .03 CE routing to
  oracle-best candidate. -> ROGII-2: add derivative-matching loss terms when regressing curve x(y).
- run_neural_candidate_path(_v2).py: training loops; loss MSE + .25/.15 first-diff + .05/.03 second-diff error
  (+ v2 categorical soft label over candidates sigma 4); snapshot predictions at several epochs as extra
  candidates (SAVE_EPOCHS) -> later blended. 36-entry prior passed on CLI = PF-bank candidate prior.
- run_joint_vertical.py / run_vertical_tilt.py: ProcessPool wrappers (≤6 workers), corrections interpolated to nodes.
- screen_component2_delta.py: current + w*(new-old) swap of a component, w grid, gate pooled gain≥.05 and
  per-fold regression ≤.05.
- screen_current_action_stack.py: base + Σ c_a (action_a - base) grid over 3 actions; SSE in closed form via
  gram/cross (quadratic), development folds 0-1 only, then frozen.
- screen_direct_component_replacement.py: **reliability-gated blend** of a direct (transformer) path into parent:
  weight = clip(.15 + .10*(.67*tanh((PF_spread-3)/4) + .33*tanh((6-nearest_PF_to_direct)/4)),0,.5), plus
  -0.075*(vertical - parent) (36-52). I.e. trust the alternative more when PF ensemble is spread (uncertain) and
  when the alternative agrees with some PF hypothesis. -> ROGII-2: blend second-opinion tracer per curve with
  weight driven by ensemble spread + agreement-with-a-hypothesis.
- screen_direct_reliability.py: catalogue of such reliability recipes, + localisation of weight by progress p or p²
  (trust alternative more far from anchor) (107-122).
- screen_direct_guided_consensus.py: carrier = mix of direct and mean of k nearest PF candidates to direct
  (full or tail distance), blended .1-.2 into parent (66-84).
- screen_direct_parent_blend/upgrade/path, screen_faithful_pair, screen_integrated_pair_path (fixed benchmark
  per fold ~6.9-9.4 RMSE), screen_generator_blend, screen_gr_path_posterior: grid blend weight screens with fold
  guard (pooled ≥.05 better, no fold worse by >.05).
- screen_fixed_crossfit_ensemble.py: simplex-constrained (SLSQP) stacking weights via gram/cross, cross-fitted per fold.
- screen_nested_joint_posterior.py: joins PF bank + direct candidates; per-candidate observable features =
  quarter-wise clipped NLL of GR vs reference (typewell, 25%/50% prefix-blend) and kernel **density of candidate
  among candidates** (−log Σ exp(−d²/2h²), h=median dist ≥8) (37-89) -> then ranked reweighting of prior.
  -> ROGII-2: candidate "consensus density" feature for picking among multiple traced hypotheses.
- screen_nested_marginal_pf.py: reweight PF-bank prior weights: w ∝ prior*exp(-beta*rank_evidence) (smoothed),
  times exp(-density_strength*density) (prefer candidates in dense consensus), then mix with prior by
  application fraction; recipe grid (beta×smoothing×density×fraction) chosen by inner CV (85-129). Final =
  parent_mass*vertical + (1-parent_mass)*PF mix (132-138). Features: quarter NLLs, late-weighted NLL
  (weights .5,.75,1.25,1.5), family one-hots, prior, geometry dists to median/parent (29-75).
- screen_nested_neighbor_pf.py: **retrieval of spatial neighbours** — 8 nearest training wells by x,y at anchor,
  each neighbour's typewell aligned to this well's prefix GR by shift search ±80 (step 2) max correlation; keep top 6
  (89-142). Candidate scored by mean correlation (raw and derivative) of observed GR vs neighbour-rendered GR along
  the candidate, plus disagreement std (145-194). Retrieval excludes outer+held folds (leak-safe).
  -> ROGII-2: retrieval of similar training images/templates as extra scorers for candidate traces.
- screen_nested_pf_ranker.py: same PF record features; quadratic SSE for fraction grid (98-120) closed form.
- screen_nested_pf_stack.py: 4 "views" of candidate weights (prior, marginal-ranked, geometry-ranked,
  density-boosted); stack as base(geometry)+Σc_a(view_a−base) with ridge alpha, **projected per-well onto the
  simplex** (Euclidean projection, 158-165), then fraction-mixed with base. Closed-form normal eqs via per-well
  gram (131-150).
- screen_nested_segment_marginal_ranker.py (**most transferable**): candidates (PF bank + direct + parent) are
  ranked **per path segment** at 3 scales (4/8/16 segments) by one LGBMRanker (lambdarank, trunc 12, 300 trees,
  leaves 15, min_child 420). Segment features: |mismatch|, mismatch², gradient-mismatch, correlation of rendered vs
  observed, mismatch minus parent's, delta stats vs parent, distance to candidate median (consensus), position
  context (center, sin/cos, scale one-hot) (81-151). Label = rank of max positive marginal SSE gain of moving
  parent toward that candidate in this segment, alpha clipped [0,.5] (152-167). Decode: top-k / rank-exp weights per
  segment, stitch segments, then **gaussian-smooth the delta to parent (sigma 6/4/3 for 4/8/16 segs) and
  re-anchor** (265-306); final = parent + fraction*(policy-parent). Position weights 0.75→1.25 along path.
  -> ROGII-2: for each curve, generate several candidate traces (different decoders/thresholds), choose
  per-y-segment with a learned ranker using local image-evidence features, stitch + smooth the delta. Directly
  addresses fragmentation and identity swaps (segment-wise choice of correct hypothesis).
- screen_nested_segment_ranker.py: single-scale (8 segments) version; label = per-segment MSE rank; stitched delta
  smoothed sigma 3 (137-169).
- screen_nested_semantic_basis.py: per-action coefficient that varies smoothly along path (Legendre deg ≤3 in
  progress), ridge with order² penalty, magnitude limited (|coef path| ≤ limit) (21-78). i.e. position-dependent
  blend weights between candidate paths. -> ROGII-2: blend weights between decoders as smooth function of y.
- screen_nested_semantic_ranker.py: whole-path lambdarank over "semantic" candidate set with label = rank of
  marginal directional derivative (base−truth)·(cand−base) (89-113); features quarter NLL, density, geometry, well-level
  reliability features; closed-form fraction selection (219-256).
- screen_nested_semantic_reliability.py: well-level target-free reliability features: late vs early candidate
  spread, disagreements between specific candidate pairs, base curvature, endpoint slope (89-109).
- screen_nested_semantic_reliability.py (cont.): correction = base + Σ_k (features·coef_k clipped ±limit)*action_k,
  i.e. per-well blend weight = linear function of reliability features, fit in closed form via
  einsum'd normal equations (115-181).
- screen_nested_semantic_residual.py: **per-node LGBM residual "factory"** on 96 nodes: features = base path,
  its gradient & curvature, deviations of all candidates from base (+ quantile summaries), raw features, observed
  vs rendered reference & their diff, prefix scalars, NLL summary, progress polys (55-127). Target = smoothed
  (sigma 1.5) truth−base /32; progress weight 0.5→1.5 (149); predicted correction smoothed, re-anchored, clipped ±48.
- screen_nested_semantic_residual2/3.py: **iterated cross-fitted residual passes** (2–3 stages): each pass adds
  previous prediction as a new candidate and fits a new residual model on cross-fitted outputs; residual3 fixes
  strength 0.75 per pass (29-50). -> ROGII-2: stacked cross-fitted refinement passes over a curve,
  each pass sees disagreement between candidates as features.
- screen_nested_semantic_residual_hybrid.py: nodewise LGBM correction + smooth-basis (ramp + sin1..4) ridge
  correction from scalar summaries (mean/std/end-start of node features); blended (34-87, 231-234).
- screen_nested_semantic_residual_multires.py: 2 coarse passes at 96 nodes then a fine pass at 192 nodes (21-93).
- screen_nested_semantic_residual_tcn.py: same residual target with a depthwise dilated TCN (dilations 1..16,
  width 64, zero-init output, re-anchored); loss smoothL1(residual, beta .2) + .25*smoothL1(first-difference, beta .05);
  input gaussian noise .01 except last 40 epochs (131-172); strength grid with fold guard.

##### Corrections / additions to known context
- PF is not only "mode-preserving": the mechanism is u-sorted **quantile-bin reserved resampling** (b4q1/b4q4/b8q1),
  evidence-weighted seed averaging, and a 15% shrink toward anchor; pair-net enters PF only at gap 16 with tiny
  weight (0–0.1) (pf_bank.py).
- The "reference logits" prior in pairs.py (analytic FFT cross-corr of Gaussian match maps) exists separately from
  the learned structured term in faithful_pair.py; both used.
- The late pipeline is dominated by **candidate-bank + learned selection/reweighting** (lambdarank per well and per
  segment, density/consensus, reliability-gated blends, iterated cross-fitted residual passes), not a single Ridge blend.
- Every gain is gated: pooled ≥0.05 RMSE better AND no fold worse by >0.05; recipes chosen on dev folds 0–1 then frozen.

##### Top transfers for ROGII-2 (ranked)
1. Segment-wise candidate selection + smoothed stitching (screen_nested_segment_marginal_ranker.py:81-306): build K
   alternative traces per curve, rank per y-segment with local evidence (mask agreement, gradient mismatch, distance to
   consensus), stitch, gaussian-smooth the delta to a parent trace. Fixes fragments/identity swaps locally.
2. Multi-hypothesis tracker with quantile-bin reserved resampling (pf_bank.py:139-196) to keep the "other branch"
   alive through crossings; evidence-weighted seeds.
3. Pairwise-offset + sparse WLS integration with inverse-variance weights and multi-gap edges (decode.py:33-66):
   predict relative x-shift between rows y and y+g, integrate; robust to local dropouts (fragmentation).
4. Forward-backward posterior-mean decoding instead of Viterbi argmax (gr_path_posterior.py:82-119) + magnitude prior.
5. Consensus density feature among hypotheses (screen_nested_pf_ranker.py:66-69) and reliability-gated blending
   (screen_direct_component_replacement.py:36-52).
6. Differentiable LS-projection layer + min-over-hypotheses (MCL) loss (integrated_pair_path.py:56-64, 333-339).
7. Losses with first/second-difference terms (refiner.py:212-221; tcn 163-169) for smooth traces.
8. Robust affine (IRLS) calibration of template intensity to observed signal (data.py:54-63) — analogous to
   per-image colour/intensity normalisation for colourless scans.
RAM note: everything is per-well streamed; candidate tensors kept at 64–96 nodes; GPU PF batches 36 configs×64 seeds×64 particles.

LINES READ: 15482 of 15482 (all 74 files, every line; concatenated view 15556 incl. headers). No files skipped.

#### Chunk 03

#### chunk03 notes: pavel ROGII-1 (aug4_5.19) mega_runtime screens/train, mega_semantic, nn_raft_like_jul28

Line numbers below are approximate. I filtered blank lines, argparse lines and lone closing parens.

##### A. mega_runtime/screen_*.py and seal_*.py: about 25 post-hoc "screen" scripts (all share one pattern)
- **Pattern** (every screen): take a parent OOF path and one or more candidate paths, then pick a blend weight or strength from a small grid by pooled native-row SSE.
  - **Acceptance gate:** pooled improvement must be >= 0.05 RMSE, and no fold may get worse than parent + 0.05.
  - **SSE trick:** SSE is computed in closed form from quadratic stats, `base + 2w*err.delta + w^2*delta.delta` (e.g. screen_neural_candidate_path.py:35-50, screen_raw_pf_ranker.py quadratic_statistics). So the grid is evaluated without recomputing predictions.
  - **Fold protocol:** dev = folds 0,1; confirmation = folds 2-4. They are frozen, and code hashes are checked in seal_nested_semantic_residual2.py (dev gate, then confirm gate needing >=2/3 folds improved).
  - **Recorded scores** (seal_nested_semantic_residual.py): parent 7.006 -> ~6.77 RMSE. Dev improvement +0.244, confirmation +0.200.
- **screen_pf_convex.py:** per-fold Gram/cross stats. SLSQP simplex weights over 37 candidate paths, with a per-fold inequality constraint (each fold RMSE <= parent + 0.05). This is "convex stacking with a no-regression constraint".
- **screen_pf_observable.py:**
  - Scores each candidate by quarter-wise NLL of observed GR vs reference rendered along the path, clipped residual^2 <= 25, noise floor 10. It also uses a KDE density among candidates (bandwidth = median pairwise distance, >= 8).
  - Weights are `softmax(log prior - beta * robust_z(score) + dens)`.
  - Quarter weights (0.5, 0.75, 1.25, 1.5) emphasise later rows.
  - `robust_standardize` = median/MAD*1.4826, clip ±8.
- **screen_pf_marginal.py:**
  - Per-candidate features: geometry projections vs prior mix, energy, curvature, cosine, family one-hots, quarter NLL.
  - The label is the rank of the gradient of SSE w.r.t. weight at the prior. A Ridge (alpha 1000) is fit separately per length tercile.
  - The rank is turned into logit adjustments.
- **screen_pf_lambdarank.py, shape_union_posterior.py, strict_shape_union.py, screen_pseudocut_shape_ranker.py:**
  - LGBMRanker (lambdarank) over a candidate set. Relevance = `rint(30*exp(-(rmse-best)/4))`.
  - Decoding policies: top-k mean (k = 1..64) or rank-exp weights (scale 1..32), selected by inner CV.
  - **Shape candidates:** parent + c·[progress, arch = 4p(1-p), S = p(1-p)(2p-1)]. The grid is endpoints -48..48 step 8, arches -24..24 step 8, S in {-12, 0, 12}, giving 273 shapes.
  - **Raw PF paths** are projected onto the same 3-dim basis. The projection coefficients and residual are used as features.
- **screen_pseudocut_shape_ranker.py:**
  - Training groups come from *pseudo-cuts*: the visible prefix is extended by 0, 25 and 50% of the unknown part, multiplying the training data.
  - Features per candidate:
    - raw and calibrated (robust affine) reference mismatch stats: MSE, MAE, q75, q90;
    - prefix-reference mismatch;
    - multi-scale Gaussian-smoothed mismatch (σ 1, 2.5, 5);
    - correlation and gradient mismatch;
    - per-quarter errors;
    - path geometry.
  - 420 trees, num_leaves 31, min_child 300.
- **screen_segment_observable.py:**
  - Per-segment routing: within each of the SEGMENTS chunks, pick or soft-weight candidates by local mismatch, gradient mismatch, or combined (z + 0.5 z).
  - Then *Gaussian-smooth the delta vs parent (σ = 3) and re-anchor*, so there are no jumps at segment borders.
- **screen_shape_gr_refine.py:** softmax/top-k over the 273-shape grid using robust-z of MSE, -correlation, hybrid, or late-weighted MSE. It uses a valid mask and clip 25.
- **screen_progress_blend.py:** blend weight varies along the path through Legendre degree 0-2. It uses ridge shrinkage toward the current constant weights (0.35, 0.30).
- **screen_nested_semantic_ridge.py:**
  - Builds "semantic" aggregate paths (family means, median, q25/q75, nearest-4 consensus to the direct path after detrending the endpoints).
  - Ridge fits residual coefficients on (path - base). Alpha, coefficient clip and fraction are chosen by nested inner CV using closed-form SSE.
- **Small wrappers:** screen_residual_strength, screen_signed_component_delta, screen_vertical_tilt, screen_strong_pair, screen_prediction_blend, screen_node_path_regressor, screen_path_candidates and screen_policy_crossfit are trivial 1-D weight sweeps or simplex fits.

##### B. Model and training files (the interesting part)
- **train_evidence.py `coherent_path_loss` (~l.60-100): end-to-end training through a differentiable graph-LS integration.**
  - Pair net → mean and variance per edge (gaps ≤ 24).
  - Build the incidence matrix and weights 1/var (floor 4). Add smoothness 0.03·D2ᵀD2 plus an anchor weight of 100.
  - `torch.linalg.solve` gives the integrated path. The loss is point + 0.25·diff + 0.10·curvature + 0.25·endpoint.
  - It is added at path_loss_weight 0.5, 2 steps per epoch.
  - **Correction to known context:** the graph LS is not only post-hoc; it is also used as a training loss.
- **train_faithful_pair.py `path_step`:**
  - Same idea with a precomputed linear projection (weighted LS pseudo-inverse) over a random-residue lattice of GRAPH_GAPS (1..96). Edge weight is `exp(-gap/18)*gap`.
  - **Adaptive (GradNorm-like) weighting:** the path-loss weight is scaled so its gradient norm on the logits = 0.5 × the edge-loss gradient norm (clamped ≤ 100).
  - **Two stages:** 24 base epochs with EMA, then 6 path epochs.
  - **`path_objective`:** smooth-L1 with position weight 0.25 + p, plus the first 4 DCT low-frequency modes of the residual, plus quartile points, plus the endpoint.
- **mega_semantic/faithful_pair.py FaithfulPairModel: three branches.**
  - **1D branch:** 98-channel pair window. It includes right-minus-left differences at 9 shifts (±16, ±8, ±4, ±2, 0) for GR, gradient and local-normalised GR.
  - **2D correspondence branch:** a 97×97 pairwise tensor with 18 channels: GR diff/abs/product, locally normalised diff, gradient diff, geometry dz, offset/|offset| and valid. It is processed by a depthwise-separable dilated Conv2d at stride 3.
  - **Structured branch:** endpoint queries · reference-hidden gives state logits. A learned Gaussian prior on state (center = tanh(MLP(meta)), learnable width) is added. FFT cross-correlation of the two state posteriors gives delta logits.
  - **Output and loss:** output = direct + softplus(s)·structured. Loss = smooth-L1 on expected + 0.1 soft-CE (σ 3) + 0.1 unary state CE.
  - **Pair sampling:** 95% short gaps (1-24) and 5% at the boundary. Channel dropout is 4%.
- **strong_pair.py:** a similar endpoint-unary model with 513 states. Unary logits = scaled cosine plus a Gaussian prior (center 128·tanh, scale 8 + 56·sigmoid). Structured delta = sliding correlation of the softmaxes. Loss: SmoothL1 on expected + 0.10 CE + 0.02 unary.
- **mega_semantic/direct_path.py DirectPathModel:**
  - A 6-layer, 192-dim transformer over 320 suffix tokens.
  - **Each token gets a "cost-volume column":** `tanh((obsGR - refGR[offset])/0.625)` over 65 candidate offsets (±128 step 4), passed through an MLP to 64 dims.
  - It also gets random-Fourier xy features. Prefix, reference and scalar CNN encoders are added as global context.
  - **Augmentation:** pseudo-cuts every 128 rows (±16 cuts) plus 25% endpoint crops (retain 80-95%).
  - **Post-processing:** a quartic polynomial projection variant.
- **train_direct_path_distribution.py:** joint regression + categorical over offsets (soft labels σ 4). Loss = 0.5 reg + 0.5 categorical-expected + endpoint + 0.05 CE.
- **train_integrated_pair_path.py:** trains on 6 banks, the real cut plus pseudo-cuts p10..p50 (the visible prefix extended by 10-50%). This is a 6× data multiplier. Input point-dropout is 4%.
- **train_nested_candidate_posterior.py:** a net that mixes candidate paths plus a correction. Loss = path MSE (position-weighted) + 0.25 endpoint + 0.02·CE(best candidate) + 0.01 correction L2.
- **train_pf_tcn_consumer.py PFConsumer:** a TCN that outputs a global 3-coefficient shape basis plus 0.25 × avg-pooled (k = 17) local residual, multiplied by progress so the start is anchored. Loss = MSE + 0.05 derivative MSE. The nested version picks the epoch from {5..60} by inner CV.
- **vertical_tilt.py:**
  - Banded Viterbi over (shift ∈ -64..64 step 2) at 33 tie points.
  - Each tie scores shift×tilt (tilt -8..8) windows by amplitude NLL plus gradient correlation; tilt is marginalised or profiled.
  - **Transition:** Gaussian on (Δshift - coupling·slope·distance), σ = 2. This is a slope-coupled transition (correction: grid Viterbi carries a local slope in its transition).
- **train_refiner, train_strong_pair, train_synthetic_corrector:** standard AdamW + cosine + EMA. Determinism: TF32 off, cudnn deterministic.

##### C. nn_raft_like_jul28 (a RAFT for 1-D alignment, not covered in the known context)
- **data_pipeline.py:**
  - Robust gain/bias calibration of horizontal GR to typewell GR (IRLS with a 4·MAD keep rule, gain clipped 0.25-4).
  - Shared median/MAD normalisation.
  - **`_matching_channels`:** [signal, DoG(1,4), DoG(4,16), grad, grad²]. These are multi-scale band-pass channels, invariant to offset.
  - Prefix reference is binned from visible data.
  - **Initial modes:** KMeans with 8 clusters (n_init 30) on 17 control points of the training target paths.
- **model.py RaftSpline:**
  - **Matching encoder:** a shared dilated-res Conv1d (1..32) produces local descriptors (block 2) and long descriptors (final), L2-normalised.
  - **Correlation volume:** einsum (horizontal × depth) with a 4-level avg-pool pyramid. Lookup takes ±4 taps per level, giving 2 corr × 4 levels × 9 = 72 channels. Optional dual reference (typewell + prefix).
  - An aligned encoder resamples the reference along the current path at ±8.
  - **8 modes:** initialised from KMeans prototypes plus a learned delta (8·tanh). Each mode has its own embedding.
  - **ConvGRU loop** (8 updates): delta = 4·tanh, with confidence weighting. It is projected onto 17 linear-spline controls through a smoothness-regularised LS projection (0.2·D2ᵀD2).
  - **Selection head:** a cross-mode selector sees per-mode encodings plus the global mean and max over modes.
  - **Optional heads:** a local selector (per-position mode weights pooled to control resolution) and a direct refinement head (zero-initialised).
- **raft_loss:**
  - **Winner-take-all:** min over modes, as a sequence loss with decay 0.8.
  - **Specialist loss:** the mode assigned by the nearest prototype.
  - **Soft selection CE:** target = softmax(-mse/64).
  - Mixture-path MSE.
  - **Matching CE on the correlation volume** (temperature 0.08) at the target depth index, which directly supervises the descriptors.
  - Weights: oracle 0.7, specialist 0.1, selection 0.2, mean 1.0, match 0.03.
- **extract_boundary_stability.py:**
  - Re-runs the model with the boundary moved back by 25, 50, 75 and 100 rows.
  - For each mode it records error on the now-"known" rows (mse, tail, endpoint, bias), plus the continuation paths.
- **nested_consensus_aggregate.py:**
  - **Stability per candidate** = mean over other boundary groups of the min pairwise MSE to that group's candidates (cross-perturbation consensus).
  - **"Transfer"** = known-fit cost + penalty·distance (penalty 0.25, 1 or 4).
  - **Two-level softmax:** mode weights within a group, then group (source) weights with a prior on the actual boundary.
  - About 2.2k configurations are scored in closed form via the group Gram.
  - **Selection objective** chosen from pooled, mean + k·std or worst-fold.
- **nested_soft_ranker.py:** the same aggregation but with learned linear parameters (Adam, 250 steps, L2 toward a prior; regularisation picked by nested CV). nested_alignment_temperature.py adds temperature/top-k grids over the ranker scores.

##### Transferable to ROGII-2 (specific)
1. **Train through the decoder.** Make our link/graph integration differentiable and backprop path-level loss into the local predictor. The cheap version is linear LS projection with precomputed pseudo-inverse. Use adaptive gradient-norm balancing (path-gradient norm ≈ 0.5 × edge-gradient norm). Targets fragmentation: local scores become globally consistent.
2. **Multi-hypothesis per curve, RAFT style.** Use K modes per curve: column x(y) as spline controls, ConvGRU updates from a correlation/probability-volume lookup (pyramid ±4 taps). Train with a winner-take-all sequence loss + soft selection CE + direct CE on the volume. Targets crossings and identity swaps: alternative branches stay alive until the selector decides. KMeans prototype init comes from training curves.
3. **Cost-volume tokens.** Give each image row a token carrying `tanh(match score over candidate x offsets)` through an MLP. A transformer then regresses the curve x directly, a cheap global decoder that complements the Viterbi.
4. **Pairwise correspondence tensor for linking.** To decide whether two fragments are the same curve, build a W×W 2D tensor of differences, products and offsets between the two endpoint windows. Run a small depthwise Conv2d on it, plus shifted-difference channels at ±2..16 px. This is a direct design for our fragment-linking scorer.
5. **Consensus across perturbations.** Re-run on perturbed inputs (crops, shifted start rows, colour jitter or greyscale). Score each candidate curve by its min-distance to candidates from other runs, then soft-weight. Helps recall and robustness on colourless images.
6. **Segment-wise routing among candidate traces + Gaussian smoothing of the delta (σ ≈ 3).** This fixes local swaps without border jumps.
7. **Augmentation: pseudo-cuts and endpoint crops.** Multiply training samples by truncating the "known" context; channel and point dropout of 4%. Multi-scale DoG + gradient matching channels give a near colour/scale-invariant signal for colourless traces.
8. **Low-dim shape-basis corrections + a learned ranker.** Corrections use [linear, arch, S] terms, LambdaRank with exp(-Δrmse/4) relevance, and top-k / rank-exp decoding. A cheap refinement stage after tracing.
9. **Process.** Closed-form SSE grids, no-regression-per-fold gates (0.05), and dev/confirm fold split with frozen hashes. Worth copying to avoid overfitting LB/CV in our experiments.

##### Corrections to the known context
- Graph LS is also a training loss: coherent_path_loss, and path_step with an adaptive weight.
- There is a separate RAFT-like multi-mode model family (nn_raft_like_jul28) with consensus aggregation over pseudo-boundaries. The pipeline is not only pair-delta + PF.
- The pair models also have a learned Gaussian state prior and a 2D correspondence branch, beyond the FFT cross-correlation.
- grid/vertical Viterbi variants use a slope-coupled transition.

LINES READ: ~15,486 of 15,486. All files read; blank, argparse and closing-paren lines were filtered from output. synthetic_corrector.py was skimmed (first 40 lines only), as allowed. mega_semantic/train_direct_path.py and train_faithful_pair.py were checked by diff against their mega_runtime twins; they are near-duplicates (only determinism flags and resume-base differ). seal_nested_semantic_residual2.py was read through its diff against v1.

#### Chunk 04

#### chunk04 notes: pavel 29th ROGII-1 (aug4_5.19)
Base: package_src/repo/. Line refs are approximate; files are very vertically formatted.

##### nn_raft_like_jul28/ (RAFT-style multi-mode path net plus pseudo-boundary self-calibration)
- train.py: trains `RaftSpline` (K modes (default 8), 8 iterative updates, 17 spline controls). Loss weights: oracle 0.7, specialist 0.1, selection 0.2 (temperature 64), mean 1.0, match 0.03. **Augmentation: pseudo-boundaries.** Every training well is re-cut at `max(500, boundary - offset)` for a set of offsets, which multiplies the examples. `fit_initial_modes` seeds the mode prototypes from the data. Three checkpoints are kept: best rmse, best_oracle (min over modes), last. Eval reports oracle RMSE and selection accuracy (whether argmax weight is the best mode).
- rank_modes.py: a separate **ModeRanker**, a per-mode MLP with DeepSets context (concat of encoded, mean and max over modes). Per-mode features:
  - sampled reference at offsets ±{4,8,16}: mse, mae, corr;
  - 8-segment correlation;
  - learned match-correlation summaries, including a peak-at-centre fraction;
  - path shape samples, gradients and summary stats;
  - z-scored base logits.
  - Loss = 0.35·CE(argmin mode) + 0.65·soft-CE(softmax(-mse/64)) + 2.0·mixture-mean MSE.
  - Reported metrics: oracle, hard, mean@T, top-k oracle, top-k mean.
- self_calibrate.py: **re-run the model at fake boundaries 100..400 rows earlier.** The predictions over the known segment are scored against truth and turned into a per-mode error. This weights the real-boundary modes through softmax(-err/energy + b·z(logits)). Variants:
  - "continuation" transfer: (pseudo_err + 0.25·dist(actual mode, pseudo continuation)).min;
  - "temporal replay": use the pseudo-boundary forecast's continuation directly, weighted by its known-segment MSE (softmax(-mse/64));
  - "slope replay": extrapolate the residual slope over the last w ∈ {16..128} rows, apply it as a tanh-capped correction (max ±4..32), and add it to the forecast.
- nested_stability_aggregate.py (1605): nested CV selection on a cache of K48 RAFT actual modes plus pseudo-boundary modes (offsets 25/50/75/100).
  - Mode weights = softmax((b·z(logits) - known_err/energy)/T).
  - Offset aggregation policies: uniform, known{16,64,256}, stability{…}, both64. "Stability" = mean pairwise MSE between the predictions from different pseudo-offsets.
  - **Gate between direct and pseudo** = sigmoid(logit(base) + c·z(log1p conf) + s·z(log1p stab)).
  - Config chosen by inner-fold CV. Also computes oracle@k, effective modes = exp(entropy), and dispersion. A ridge calibration predicts each well's log-MSE from (dispersion, conf, entropy) and reports Spearman and decile tables.
- particle_filter.py: earlier numba PF.
  - State (position u = tvt + z, rate). rate ← 0.998·rate + 0.002·N; pos += rate·dMD + 0.005·N.
  - Gaussian GR likelihood: sigma = std(prefix residual) clipped to [10, 60]; residual² clipped at 600.
  - Systematic resampling when ESS < 0.5N, with jitter 0.1 / 0.001.
  - 16 seeds; paths combined with weights exp(logL/scale), scale ∈ {3,5,8,12}.
  - Post-processing: warmup = 1 - exp(-dMD/τ) and a "hold" shrink toward the anchor.
- submission_inference.py: production path. Runs the model on the actual boundary plus 4 pseudo-boundaries (25..100 rows earlier). Features per pseudo-boundary: known_mse, tail_mse, endpoint_mse (last 8 rows), bias. The ranker (from nested_soft_ranker / nested_alignment_temperature, not in my list) aggregates: mode temperature, source temperature, top-k per boundary, global top-k. Asserts the checkpoint is epoch 5 and the ranker was fit on 773 OOF wells.

##### quarter_pf/pf_best_jul22 (canonical PF + GR "extension")
- pf/core.py:
  - Deterministic xorshift RNG; paths are nested (the first K paths are the same for any K).
  - Schedules (const/linear/sqrt/quad/exp/logistic) let momentum, noise, sigma and prefix weight change with progress along the suffix.
  - GR reference = blend of the typewell grid and the **prefix-observed GR-vs-TVT map** (weight 0.25). Above the prefix's observed max TVT, the **NN-forecast extension** of that map is used instead, with weight 0.25.
  - Sigma modes: nonnull / public-fill-zero / robust MAD. Likelihood: Gaussian or Student-t, with power and residual² clip.
  - md_span_selector picks different sigma and pool temperature for short and long wells (threshold about 4840 ft).
- pf/config.py: defaults are 64 particles, 64 paths, pool temperature 10, sigma scale 3, momentum 0.999, process noise 0.005, grid 0.2. Also defines a big explicit search space.
- pf/metrics.py: evaluates every (path_count × temperature × hold) combination cheaply through an **error Gram matrix**: SSE of a weighted mean = wᵀGw, and hold blending is done analytically with cross terms. Avoids re-running the PF.
- extension/: forecasts the horizontal-well GR beyond the prefix in TVT coordinates.
  - Baseline: prefix-fitted ridge-affine map from typewell GR to horizontal GR (slope clipped to [0, 2], ridge 100).
  - A small CNN/TCN/transformer predicts the residual, normalised by the RMS of the past residual, SmoothL1, clipped at ±30. 9 input channels; ensemble of 2.
  - calibration.py has a closed-form prefix-sum affine/shift/trend calibration bank.

##### representations_bank_jul22/pairwise_simple_jul22 (the pair-delta net; details)
- data_bank.py:
  - The suffix is resampled to 384 keypoints, with 97-wide windows of 11 channels: gr, md/x/y/z deltas, gradients, valid flags.
  - **Artificial boundaries**: extra copies of each well with tvt_input truncated at given fractions.
  - Typewell is binned at 1.25 ft, with ±128 states around the anchor.
  - **Prefix registration**: grid-searches a shift of ±48 that matches the last 128 ft of prefix GR to the typewell, with a quadratic shift penalty, and builds an "aligned prefix reference".
  - Robust affine via IRLS-Huber (1.5·scale, 5 iterations).
- model.py: PairModel. Pair window encoders: 1D residual conv (dilations 1-8), and a "correspondence" **2D map** of 18 channels.
  - The 2D map is the outer product of the left/right endpoint windows: diffs, |diffs|, products of GR / local-normed GR / gradient, z diff, spatial distance, relative offset, validity.
  - It goes through depthwise-separable 2D conv blocks and is pooled as centre + mean + max.
  - "Structured typewell" branch: per-endpoint state logits over typewell states, built from a query·reference dot product, a correlation volume, or a **raster** (suffix × reference 2D map, 20 channels, axial 1×9/9×1 blocks). These are converted to delta logits by **FFT cross-correlation of the two endpoint posteriors** (confirms the known context). They are added to the head through softplus(scale).
  - Options: antisymmetry (flip/negate the reversed pair), gap-band heads, slope correction (tanh·48·gap).
  - Loss: SmoothL1 on the expected delta + 0.1·soft-label CE (σ 3 bins over 193 bins spanning ±96) + optional unary CE on the endpoint states.
  - **Correction:** I found no hard-negative loss in model.py. The loss is mean SmoothL1 plus Gaussian soft-label CE (hard negatives may live in a training file outside my list).
- pairs.py:
  - Pair sampling: gaps {1,2,4,8,16,32}, 5% boundary-anchored pairs, optional reversed pairs.
  - All-graph and budgeted pairs (gap 1 dense, longer gaps subsampled to a budget of 32).
  - pair_window = [L, R, R-L, |R-L|] + **shifted diffs**: R shifted by ±{2,4,8,16} minus L, on GR and gradient, both raw and local-normalised.
  - Augmentations: GR gain (lognormal), noise, blackout spans, channel dropout, reference blackout.
  - Analytic typewell delta-prior: Gaussian GR match → FFT correlation → log prior, used as an extra meta feature.
  - Window-match variant: compares 9-point patterns along the expected slope, with a support factor.

##### pf_on_top_of_nn_jul23 (deployed "pf_on_pairwise_nn_final_v1")
- submission_inference.py:
  - The pair net predicts log-softmax delta fields for gap 16 only, over all keypoints.
  - The analytic PF energy field (analytic_energy.py) is computed over states ±256 at step 0.2: per-row log-likelihood of GR against the prefix-blended typewell, with schedule applied.
  - generate_native_pair_field_paths (skimmed, covered) runs the PF with the pair factor at weight 0.1. 64 paths aggregated at pool temperature 3.
  - Runs 2 GPU shards in threads, then a manifest/sha check. OOF 8.07 vs plain PF 8.70.

##### release_meta (final meta-ensembles; OOF about 5.04-5.68)
- assemble.py:
  - Candidate cloud of 325 paths: PF83 + RAFT240 + pairwise + synthetic.
  - Per-candidate features (candidate_features.py): 32 nodes; relative, centred and GR-residual vs a robust-affine typewell; corr; quarter MAE; source one-hot.
  - LightGBM candidate ranker → top-4/16 means. PF risk ranker/regressor routes PF candidates.
  - "Hardness" scores per member: logistic + LGBM + stable feature, combined through rank percentiles.
  - Then a chain of corrections:
    - conditional beta (a linear model predicts per-well blend coefficients toward 5 action paths);
    - `project_well` physical smoothing: Legendre deg-4 fit of the surface u, blended 0.125, plus a prefix/suffix slope-match correction clipped ±4;
    - direct, pair and pseudocut TCN residuals on 32 nodes (scale 64);
    - reliability betas;
    - compact correction gated to the hardest tail;
    - hardness router.
  - The final prediction is a sum of the direction deltas with 0.25-0.5 shrinks.
- final_stack_5043.py:
  - Fixed linear stack of "direction" deltas between successive route stages (11 coefficients, clipped ±16).
  - Savitzky-Golay smoothing of u = tvt + z (window 257/513, order 3).
  - Endpoint sparse override: DCT low-pass to 8 modes, smoothstep ramp over the first 20% of MD, ×1.25, clip ±8, only when the action is spatial.
- final_5043.py: orchestrates route1/route2/tabular/endpoint (those modules are not in my list).
- diversity_k2.py: 0.569·headliner + 0.431·route2 endpoint (OOF 5.13).
- atlas_neighbor_dip.py: **spatial donor transfer**.
  - Donors must have heading cosine ≥ 0.95 and centre within 5000 ft.
  - Project the donor's (gaussian-smoothed, σ 64) surface q = tvt + z onto the shared heading axis. Align the offset to the query prefix by median residual.
  - Select by median distance ≤ 750, prefix RMSE ≤ 2, coverage ≥ 0.95.
  - Apply only the low-frequency (Legendre 3) delta, at strength 0.1.
- candidate_gr.py: rescores candidates by GR shape + 0.5·gradient + 2·outside-support, plus distance rank. Picks the best and moves 0.3 of the way toward it.
- export_transformer_full.py: transformer backbone plus 2 path rankers. 72 members built from slope-mode modifiers: base + slope·progress, with token/global/mixed softmax at T ∈ {0.25..4} and shrink 0.5/1.
- export_pf_nn_trans_segment.py: a probability transformer predicts endpoint and bend distributions. The PF is conditioned on these modes and soft-weighted (evidence/T=0.005 + log mode prior), alongside an observation-conditioned PF. Uses spawn ProcessPool with 6 workers and numba threads = 1.

##### Transferable to ROGII-2 (specific)
1. **Pseudo-boundary self-calibration (self_calibrate / nested_stability).** Our analogue: for each traced curve, hide a known segment (for example the top 10-20% of the traced y-range where confidence is high), re-trace it, and measure the error. Then use that to weight candidate traces or the linker's hypotheses for the same curve. "Stability" = disagreement between re-traces started from different hidden offsets. It is a label-free confidence signal for gating identity-swap-prone segments.
2. **Correspondence 2D map (outer-product features of two windows → small 2D CNN)** as a learned linker score for fragment pairs (end window of fragment A × start window of fragment B). Channels: colour/intensity diff, |diff|, product, local-normalised versions, gradient, geometric offset, validity. Directly targets fragmentation and crossings (decides whether two fragments are the same curve).
3. **FFT cross-correlation of two endpoint posteriors → delta distribution:** a cheap way to get a pairwise "x-shift" likelihood between rows for a Viterbi/linker without dense pairwise nets.
4. **Error-Gram trick (pf/metrics.py):** tune ensemble/aggregation weights and temperatures without re-running the decoder. Store per-candidate residuals once; SSE(w) = wᵀGw.
5. **ModeRanker loss:** 0.35·hard CE + 0.65·soft CE(-mse/64) + mixture MSE, with DeepSets (mean/max over candidates) context. Use it to rank K candidate traces per curve or per gap.
6. **Augmentations:** GR (intensity) lognormal gain, blackout spans on the signal, reference blackout. For colourless images: random channel gain plus blackout of curve segments to train recall through gaps.
7. **Physical smoothing post-step:** Savitzky-Golay (window 257, order 3) or a low-order Legendre blend at 0.125 on the coordinate that should be smooth (for us, x(y) per curve). Low-pass the corrections (DCT 8 modes) before applying them to avoid jitter.
8. **RAM:** pavel deletes models, calls empty_cache and gc after every stage, uses per-shard processes with numba threads = 1, and loads providers as compressed npz. Same pattern helps on Kaggle.
9. Antisymmetry for pair nets (score(A,B) = -score(B,A)): augment our linker with reversed-order pairs.

##### Corrections to known context
- Hard-negative loss: not present in pairwise_simple_jul22/model.py. Its loss is SmoothL1(expected) + 0.1·Gaussian soft-label CE (+ optional unary/endpoint terms). Hard negatives may be elsewhere.
- Deployed pf_on_top uses only one pair factor, gap 16, at weight 0.1 inside the PF, not a multi-gap graph. Its OOF was 8.07; the final meta-stack (release_meta) reaches about 5.04-5.19 OOF through many routes and linear "direction" stacks, not just a Ridge per-well blend (though conditional_beta is a per-well linear-beta model).

LINES READ: 14949 of 15268
Not read: pf_on_top_of_nn_jul23/native_pair_field_pf.py (319 lines). It is on the parent's "covered elsewhere, skim-only" list.

#### Chunk 05

#### chunk05 notes: pavel 29th ROGII-1, release_meta/* (aug4_5.19)

Scope: 27 files in package_src/repo/release_meta (+ frontier_transformer/). Mostly late-stage stacking (LightGBM/XGB heads on banks of candidate paths), the Transformer backbone + "path-mode ranker", and four particle-filter (PF) variants. Pipeline order: frontier.py (5.409) -> headliner.py (5.194 OOF). Every stage adds a gated, shrunk correction on top of the previous one.

##### 1. frontier.py (1151): stacking orchestrator, OOF 5.469 -> 5.412 -> 5.409
- Carrier bank: 7 "carrier" paths (host, old/new transformer, nn_delta_032, endpoint e224+k9, signed-zero PF, cloud) are turned into direction vectors relative to the base (L641-660). BenefitTCN (L236-253) = 1-D dilated residual TCN, dilations 1-8, 48 ch, plus a scalar MLP, with 7 sigmoid coefficient outputs. 2 seeds are averaged, then `0.5*top_fraction(.,0.40)` (L334): the correction is only applied to the top 40% most-confident wells and zeroed elsewhere. Main pattern: **apply corrections selectively, only where confidence is high, and shrink them**.
- Hardness features (L118-174): 53 features (logit entropy, top1-top2 margin, quantiles of distance to the cloud, share of candidates within 2/4/8/16 ft). 4 LightGBM "hardness fraction" models output P(hard).
- Path correction (L680-708): `4*h*(1-h)*base_path`, clipped to ±8. The correction peaks at hardness 0.5 and is suppressed when the case is either easy or hopeless.
- policy_routes (L337-356): per-well softmax over the router risk score at temperatures (0.1,0.3,0.5,1,2,4) builds a bank of "routes". strict_policy_bank gives 58 columns. Ridge "historical exposure" models are clipped to caps 0.15/0.35 (L394-399). K2 exposure (L839-847): only the top 60% of wells by |coef| receive 0.75×coef.
- PF heads (apply_pf_head L464-476): an LGBM benefit score goes through top_fraction 0.20, then shrinkage 0.25-1.0.
- atlas_corrections (L521-548): the nearest donor training well within a max centre distance has its path transferred, at strength 0.1 with 3 modes.
- semantic + smoothing applied last. The report (L1112-1117) says "user_authorized_all_fold_crossfit_exception", "confirmation_is_untouched_estimate: False". **The 5.409 OOF is therefore optimistic (selection leakage).**

##### 2. frontier_extensions.py (451): GR self-consistency ("host_prediction")
- candidate_cost (L174-212): split a candidate TVT path into monotone runs (sign_runs, gaussian smoothing σ=3, min 24 pts, L124-151). Each run renders GR as a function of TVT on a 1 ft grid. For pairs of runs going in **opposite** directions that overlap ≥12 ft, compute GR correlation (0.7 raw + 0.3 derivative). Idea: a correct path, when it crosses the same strata twice, must reproduce the same log, so the candidate's own signal acts as a check.
- reliability = overlap×coverage×separation (L236-249). Logit prior reweighting with strength by length (2/8/1) (L252-271).
- broad_translation (L310-339): linear blend per length-bin regime.
- ROGII-2 transfer: **self-consistency check — when a traced curve revisits the same y-range or reappears after a gap, the segments must match in appearance (colour/width/texture). Use that as a re-linking score for fragments.**

##### 3. frontier_pf.py (393): PF bank + pseudo-backtest
- predict_bank/RuntimeBank: each PF config adds a "uniform" member (the mean of its modes) (L636).
- **pseudobacktest (L674-737)**: re-run the PF on the *known* prefix with artificial cuts (0.5·cut and cut − clamp(cut/4,128,512)). Score each mode's rmse/mae/bias/endpoint/trend against the known truth, then pick the per-well best mode (pseudocalibrated_bank L740-787), optionally with a drift-rate correction (endpoint error / span, clip ±0.02, fractions 0/0.5/1).
- ROGII-2 transfer: **per-image self-calibration**. Where a curve is confidently traced (e.g. coloured, unambiguous segments), use it as pseudo-ground-truth to choose tracker hyperparameters or modes per image (e.g. linking gap, colour tolerance) before applying them to ambiguous parts.

##### 4. frontier_transformer/augmented_curve.py (1120) + transformer_curve.py (1675) + inference.py (244) + physical_subpath.py (52) + gr_alignment_features.py (63)
- make_sample (AC L126-341): 256 suffix tokens on an MD grid, 128 prefix tokens, and a candidate "reference" (typewell GR sampled at TVT offsets ±128 step 4). The key feature is a **candidate similarity matrix** tanh((gr_t − ref_c)/0.625) × observed-mask (AC L834-855, TC L1488-1491): a token × candidate-offset cost volume compressed by an MLP to 64 dims per token. The prefix GR is reprojected onto TVT bins with density weighting, falling back to the typewell where density is low (AC L219-246).
- Targets are in q = tvt+z space, predicted relative to the anchor. The output layer is zero-initialised (AC L820, TC L1414).
- TransformerCurve: 6 layers, d=192, pre-norm. Options: cross-attention to prefix memory, length-gated short/long adapters (sigmoid gate on suffix span), integrated (cumsum) / hybrid output, polynomial global head; optional PatchTST/MOMENT (unused at inference).
- **Augmentations** (all on 1-D sequences): reverse well (AC L344-365), smooth monotone TVT warp via log-speed knots (L368-404), endpoint crop, azimuth rotation, physical subpath, multiple anchor cuts per well (±8×256 rows). In TC: Fourier dropout/band removal/noise on spectra (TC L1818-1871), GR gain/bias/drift/noise (L1969-2048), masked GR gaps (L2049-2093), monotone **time-warp of the whole sequence** (L2094-2112), mixup/SUMix/cutmix (L2113-2205), plus gradient/curvature losses, R-Drop, EMA/SWA.
- add_synthetic_samples (TC L1709-1783): synthetic targets (endpoint + curvature parabola blended 0.7 with the real path); GR is re-sampled from the reference along the synthetic path, with gain/bias/noise. **This is the analogue of synthesising traces by rendering the curve along a synthetic path.**
- inference.py: backbone -> polynomial-projected (deg 4) centerline -> PathRanker decode; mean decode with entropy-gated shrinkage (L1039-1079).
- gr_alignment_features: frozen pretrained GR alignment matcher (only a wrapper here).

##### 5. frontier_transformer/path_mode_ranker.py (4605): candidate-path ranker — **most transferable**
- Candidate generation (L1465-1477): modes = base_centerline + slope_k·position (slope grid ±60 step 4 = 31 modes; "offset"/"power" variants). Each mode samples the reference along its path. Per-mode features (L1507-1526): raw/short/long GR, sampled ref, diff, |diff|, mask, path gradient, ref gradient, position, dz. A 1-D residual GLU-TCN per mode (shared weights), mean+max pool, then path_head; a context_head adds a per-mode prior from scalars.
- Optional local alignment (L1587-1841): soft-argmin over ±limit offsets around each mode, giving cost, offset and entropy features. Multiscale, gradient and windowed correlation-shape features, plus **an in-network DP (min-plus over offsets with transition penalty 0.02, L1806-1841)** that gives terminal cost/offset. Effectively a mini-Viterbi used as a feature.
- Tokenwise output variant: per-token logits over modes, refined by a 2-D (token × mode) conv or a U-Net over the candidate surface (CandidateSurfaceUNet L692-738). Decoding uses token-smoothed logits (avg_pool over tokens, L1027-1038).
- **Loss** (L3915-4092): soft-target CE where target = softmax(−MSE(mode,truth)/(2σ²)), σ=3 (not one-hot). Extras: focal, CRPS over the mode CDF, hard-negative softplus(neg − pos + margin·ΔRMSE/step) over the top-k=3 wrong modes (L4055-4092), R-Drop, mean-slope regression, **recenter consistency** (shift the base by k·step and require the same decoded output, L4189-4238), and a learned correction gate trained toward the optimal scalar gain (L4011-4054).
- **Perturbed centerlines in training** (L3709-3814): replace the base with truth − random slope (± Fourier wiggles), so the ranker learns to recover from wrong base curves. Optional alternate centerline caches.
- Sample weighting by base error or by "selector gain" (oracle improvement) (L2827-2899).
- Adversarial GR perturbation (FGSM-sign, smoothed, L3835-3914). GR blur/nonlinearity/lag/gap augmentations (L3192-3708). Reference warp (L3650-3708).
- Neighbour context (L546-630): the k nearest training wells' target curves (by xy) as features, with dropout.
- Evaluation reports oracle-mode RMSE versus selected RMSE (L2498-2547): an oracle-gap diagnostic.
- Correction to known context: the "hard-negative loss" known for the pairwise delta net **also exists here in the slope-mode ranker** (applies to global logits only).

##### 6. PF family: highres_pf.py (241), highres_lag_pf.py (171), lateral_self_pf.py (189), lateral_lag_pf.py (193)
- All four are the same bootstrap PF. State is u = tvt+z with a rate whose momentum is 0.999^step; process noise 0.005·√step, rate noise 0.002·√step; 32 particles × 8 seeds × M modes run as batched groups on the GPU. Resampling happens when ESS < 0.5N, with jitter (0.1 on u, 0.001 on rate). Seeds are combined by softmax(evidence) per mode, and a final 0.15 anchor-hold shrink is applied.
- Modes vary the GR noise scale (1/2/3×) and the reference: typewell, prefix-derived "lateral" reference (sorted prefix GR vs TVT), fallback mixes, a half-residual mix.
- **Lag likelihood** (highres_lag L586-598, lateral_lag L1020-1029): besides level matching, observed Δ at lags 1/4/16 must match expected Δ, scaled by robust MAD per lag. In effect this is a derivative/texture match that is robust to offset or gain drift.
- calibrate_typewell (lateral_self L1155-1173): linear gain/offset fit of typewell→observed GR on the prefix, slope clipped [0.35, 1.8], noise from MAD clipped [6, 60].
- Pure-lateral mode: likelihood = support·L + (1 − support). Where the reference is unknown the likelihood stays uninformative instead of acting as a false penalty. **This transfers to ROGII-2: where colour or appearance evidence is missing (colourless images), make the likelihood neutral rather than penalising.**

##### 7. headliner.py (473): final stack 5.359 -> 5.296 -> 5.244 -> 5.231 -> 5.196 -> 5.194
- NEAR_WEIGHTS dict of 8 small directional corrections, each a gated delta (e.g. mega delta only for wells in the lowest 40% suffix-GR mean, scaled 0.15). Then coherent pseudocut (0.5) + poly5 suffix smoothing (0.1), track1 lineage blend, lateral-prefix linear, population surface 0.1, geometry phase router 0.25, retained edge/node meta, and a final Savitzky-Golay-513 smoothing direction.
- Multiprocessing: prewarm one call, then ProcessPoolExecutor with chunksize=1 (L63-72) to avoid GIL contention on CPU per-well work. Workers ≤ 6.
- RAM: float32 round-trips (float32_blocks), explicit `del` + gc.collect between stages (L314-316).

##### 8. Smaller modules
- lateral_self_benefit.py (30): LGBM coefficient clipped to [0, 1], top-20% postprocess, times a direction.
- native_selftest.py (20): length-binned linear blend of parent + selftest path.
- population_surface.py (112): kNN (32, inverse-distance power 3) of training q-surfaces by xy. Robust IRLS offset fit on the prefix residual, validated on the last 25% of the prefix: **the correction is skipped if held-out RMSE > 8 ft**. Then a low-frequency DCT projection (16 modes), clipped ±16, strength 0.10. A clean "validate on known part, else abstain" gate.
- retained_track1.py (84): LGBM edge/node heads produce a node correction, clipped ±16. meta_direction applies a smoothstep late-position modulation.
- mega.py (290): faithful pair model → pair field → PF modes + direct path model (poly-projected), then rank models (marginal/geometry) giving adjusted weights, semantic paths, and two LGBM residuals at 0.75 each.
- member_features.py (406): per-member features vs 325 candidates (distance quantiles, within-X-ft fractions, nearest-k scalars, signed segment context, GR fit at shifts ±24). "Double-excluded (outer, scored)" cross-fit roles keep stacking leak-free.
- models.py (237): DirectResidualTCN; Segment intermediate/mixture models (8 segments × grid −64..80 step 8; mixture of 8 components with mean/log-scale per segment), i.e. a segment-wise discretised or mixture output head.
- pool_submission_inference.py (1438): the E272 pool. Pairwise members output edges + transition log-probabilities for gaps 16/32/64. Sensor fields are fused by **geometric mean (logsumexp-normalised) vs arithmetic mixture** of log-prob fields (L1002-1027). The CUDA PF runs with transition fields as factors, "guide" energies = −0.5((state − guide)/σ)² added to the analytic energy (L1189-1203), multigap factors with weights split across gaps, and a mode-preserving PF. A LightGBM router gives risk per candidate, then softmax(temp) and blend `(1−f)·aggregate + f·routed`. Wells are processed in chunks of 10 (chunk_wells) to bound GPU/RAM. fp64 is used only for one numerically sensitive spec.
- route1.py (413) / route1_core.py (342) / route1_models.py (579): XGB candidate scoring over 242 "c242" candidates (48 groups × 5 replicates + 2), 240 raft, and 58 PF. posterior_weights = top-k softmax(−energy/T). **decoded_path (route1_models L1027-1057): Viterbi over (block × candidate) with switch penalty 0.25 + continuity |Δ|/16·0.1**, i.e. stitching per-block best candidates with a penalty on identity switches and jumps. That is exactly the ROGII-2 crossing/identity-swap fragment-stitching formulation. Also: cross-bank consensus refinement (project each bank toward the consensus of the others), coherence gating (agreement of bank deltas > 0.75), percentile-rank energies to make scores comparable across banks, and a DCT-8 residual head.
- route2.py (225): chain of abstaining actions (primary/secondary classifier above a confidence threshold, then a prefix-GR selector, raft use, capped kNN-embedding actions (max count), direct, postpivot, spatial). Each stage acts only above a calibrated threshold, otherwise passes through.

##### Transferable to ROGII-2 (specific)
1. **Soft-target mode ranking with recentering consistency**: generate K curve hypotheses around a base trace (offset/slope ± wiggle), score them with a shared 1-D TCN over per-row features (pixel colour or intensity sampled along the hypothesis, local gradient), and train with CE against softmax(−MSE/2σ²) plus hard negatives. Train on **perturbed base traces** (truth minus random offset/slope/Fourier) so it learns to correct a bad tracker. (path_mode_ranker L3709-3814, L3915-4092)
2. **Block-candidate Viterbi with switch penalty** (route1_models L1027-1057): to fix identity swaps at crossings, split y into blocks, let each block choose among candidate fragments, and charge a penalty for a switch plus |Δx| continuity.
3. **Lag/derivative likelihood** (PF lag): match local differences at multiple lags with MAD-normalised scales. This is robust to gain and offset, so it suits colourless or faded scans.
4. **Neutral likelihood where evidence is absent** (support·L + 1 − support) helps recall: gaps should not kill tracks.
5. **Pseudo-backtest per image** to pick tracker settings on confidently-known segments.
6. **Self-consistency of appearance across revisits** (frontier_extensions) for re-linking fragments.
7. **Abstain gates**: validate a correction on a held-out known part (population_surface: skip if RMSE > 8), apply only to the top-q% most confident (top_fraction 0.2-0.4), use the 4h(1−h) hardness gating, and clip.
8. Geometric-mean fusion of several models' log-prob fields (logsumexp-normalised) as a better ensemble than an arithmetic mean for sharp posteriors.
9. RAM/infra: chunk images (10 at a time), float32 storage, del+gc between stages, prewarm then fork a ProcessPool (≤ 6 workers), set OMP/MKL threads = 1.
10. Training augmentation ideas for 1-D curve sequences: monotone time-warp, reversal, crop, Fourier band dropout, gain/bias/drift, masked gaps, cutmix along sequence with the target transformed consistently (augment_token_target).

##### Corrections / additions to known context
- Hard-negative loss also lives in the PathRanker (slope-mode classifier), not only in the pairwise delta net.
- PF modes: confirmed mode-preserving, but in these release_meta PFs the "modes" are reference/noise variants. Each has 8 seeds, combined by softmax(evidence), with a 0.15 anchor-hold shrink. The lag-energy variant is a new addition.
- The frontier OOF (5.409) used an all-fold cross-fit exception and is not an untouched estimate. Final headliner OOF is 5.194.
- The pool router is LightGBM (lambdarank and regression families) over temperatures, not only a Ridge blend; Ridge appears only for the "historical exposure" caps.

LINES READ: 15198 of 15198 (all 27 files read in full; none skipped)

#### Chunk 06

#### chunk06 notes: pavel 29th ROGII-1, release_meta/{route2*,run_pipeline,semantic*,tabular,track1*} + pf_on_top_of_nn_jul26 (top level, extension_core, part of pairwise_core)
Paths below are relative to package_src/repo/.

##### release_meta/route2_core.py, route2_endpoint.py, route2_postpivot.py, route2_spatial.py: "action catalogue" late corrector
- Each well has a `current` path plus 8 `alternatives` (other pipelines). An **action** is (alternative, switch_progress, strength, ramp_fraction): `current + strength*w(t)*(alt-current)`, where w is a smoothstep ramp centred on the switch point (core:40-51). So the decision is "switch to alternative k from progress p onward", not "pick a whole path".
- Features per action (core:225-317): typewell GR rendered along the perturbed path compared with observed GR at 2 smoothings x 5 segments (bias, RMSE, MAE, corr, scale ratio), derivative correlation (core:95-142), the fraction of the path outside typewell range, and how far it is from each consensus summary.
- Labels are the gain over identity: `MSE(current) - MSE(action)` (core:328-339).
- **Residual-to-action trick** (core:498-506): predict the residual vector r, then score every action by gain = 2<p,r> - <p,p> and take an action only if gain > 0. One regression gives a score for every action.
- Thresholds: `fit_threshold` picks the cumulative-gain-maximising confidence cut. `fit_robust_threshold` (core:458-481) only accepts a cut where **every fold's cumulative gain is >= 0**. Good guard against overfitting a gate.
- endpoint.py: 5 policies run in priority order, each with a threshold and a **max_actions cap** (CAPS 1/3/12/7/2, endpoint:22-28): kNN on GR shape, ListwiseActionNet (DeepSets-like: per-action encoder concatenated with set mean and max, endpoint:33-54), RBF kernel ridge on collar/trajectory XY (spatial neighbours), and spatial kNN. postpivot.py adds CatBoost family classifiers, kNN oracle vote over the neighbours' best actions (asinh-compressed gains), and PLS+kNN residual. A `used` mask means the first policy to claim a well wins (postpivot:130-146).
- **ROGII-2 transfer:** after the base decode, build a catalogue of "switch curve A to candidate B from row p with ramp r" edits. Score them with a gain model, then apply only a capped number of high-confidence edits gated by a per-fold-nonnegative threshold. This targets late identity swaps and crossings directly.

##### release_meta/run_pipeline.py: orchestration (442 lines)
- Stage order: PF127 (pool 127) -> slice to PF83 -> RAFT raw -> E224 32-path pool + selector -> 72-member Transformer bank -> K9 RAFT -> PF-on-NN-Transformer -> quarter-rate-jitter PF64 -> assembly (5.68) -> frontier (5.409) -> mega -> track1 -> headliner (5.194) -> final_5043.
- Reported numbers: OOF 5.043, dev 4.50, confirmation 5.37 (run_pipeline:425-427).
- Determinism setup: TF32 off, `use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, OMP/MKL threads = 1, at most 6 workers (run_pipeline:90-111).
- Validation mode copies 20 train wells into a fake test directory with a generated sample_submission (run_pipeline:29-52). This is a cheap local end-to-end Kaggle-parity check.
- **Correction to known context:** the final submission is a long cascade of residual heads stacked on top of each other, not a single Ridge blend.

##### release_meta/semantic.py, semantic_tabular_rank.py: per-node LightGBM correction
- 96 nodes per well x 99 channels (semantic:100-162): path, gradient and curvature; observed GR at sigma 0/2/8/32; rendered-minus-observed residuals; scalar features broadcast to every node; progress polynomials; 7 carrier paths' deviations with their median/std/min/max.
- One LightGBM row per node. The prediction is gaussian-smoothed (sigma 1.5), anchored to 0 at the start, clipped to +/-48, and scaled by 0.75 (semantic:165-185).
- semantic_tabular_rank adds **robust IRLS affine typewell calibration** (Huber-like weights, 3 iterations, ridge prior slope=1; :22-58). Candidate selectors: argmin MAE, argmax corr, argmax gradient-corr, rank composite, top-2 mean, softmax-weighted, and a **piecewise-best-per-segment path** (8 segments, :114-119).
- `apply_smoothing` / `final_smoothing` (semantic:193-205, track1_extension:34-46): Gaussian sigma=128 smoothing in u = tvt + z space, joined with the last 1000 known rows, applied through a cosine taper over the first 2000 rows. This is the boundary-continuity fix.

##### release_meta/tabular.py (474): the TabularIncrements v3..v7 cascade
- Fixed hand-set blends: baseline = 0.25 v2 + 0.75 classifier-path, then Viterbi on the node classifier (HMM penalty 3.0), pseudo-cut ranker, a dense CatBoost 129-node class-shift path, and a global bank-weight path with GLOBAL_ALPHA = 0.2997 (:301-352).
- Each later stage adds a small fraction of a ranker-selected direction: 0.1 transfer, 0.1 broad top-16 mean, segment rankers 0.5/0.35/0.05 smoothed sigma 128, 0.35 toward the v7 top-8 mean (:412-464).
- A "hardness" model gates the hard-path blend only at percentile >= 0.8 (:403-405).
- Features include DCT spectra of GR, residual and path (:209-216) and a 96-coefficient DCT of the typewell.
- **Pattern:** many tiny step-size moves toward ranked candidates. Each move is safe; together they add up.

##### release_meta/track1.py, track1_inference.py, track1_pair_evidence.py, track1_extension.py
- Pair evidence (pair_evidence:33-180): 6 pair-net members over **GRAPH_GAPS 1..96 (19 gaps)** on a 384-node grid. Per edge it stores the mixture probability over 193 deltas (-96..96), mean, median (CDF >= 0.5), std, and a continuous correction (member mean minus categorical mean).
- **Stored as fp16 log-probabilities to save RAM** (:162-166). Mixture weights are 0.2 for the first 4 members and 0.1 for the last 2.
- The lattice state is the **median over many sampled spanning-lattice projections** (`selected`/`projections` operators, :99-111). Confirms the lattice-median idea.
- track1_inference stages (:434-579). Every stage moves only **0.25 of the way** toward its proposal and is re-anchored to 0:
  1. Viterbi on a squared-residual unary (SHIFTS -64..64, COARSE every 4 of 384, penalty 0.2).
  2. Viterbi on an NCC-8 unary.
  3. **Pair-coupled Viterbi**: NCC unary plus pair-edge log-likelihood on the delta between consecutive coarse nodes.
  4. RandomForest confidence gain in [0, 0.6]. Features: NCC entropy, peak margin, chosen-to-peak gap, pair entropy, coupled-vs-uncoupled pair score (:126-202).
  5. Prefix-calibrated pair Viterbi. Unary = affine-calibrated and **quantile-mapped** typewell costs clipped at 16 (:87-123).
  6. Posterior-marginal mean decoder.
  7. ExtraTrees nested gain in [-0.5, 1.5].
  8. Alternative quantile unary.
  9. Member-donor lattice median.
  10. Stage 10 = ridge over stage increments + long-range factor graph (gaps 8..96, sweep decoder, :244-319) + spatial-kNN residual bank (17 xyz features, IQR-scaled inverse-distance weights, :322-360) + constant-velocity decoder (:363-397).
  11. **Cycle router** (:400-431). Computes residual RMS on medium-gap edges and on short-gap edges (gap <= 4) against the current state. When medium/short >= threshold, it switches to a medium-gap WLS projection. This **detects a drifting path through cycle inconsistency across scales**.
- track1_extension.apply_gr_vote (:108-160): candidate = base + gain x pair innovation, scored by affine-RMSE, correlation and gradient-correlation gains at sigma 4/16/64. Vote thresholds are **cohort quantiles** of the scores on the test set (0.50/0.65). Gain is 0.15 with 3 or more votes, 0.10 with 2, else 0.
- Postprocessors (:163-220):
  - Suffix smoothers: gauss128 0.25, poly5 0.05, savgol513 0.5, poly3 0.05.
  - 64-knot piecewise-linear projection in u-space.
  - Boundary continuation: robust median slope of the last 64/256 prefix rows, with an exp(-distance/tau) level and tangent blend toward the extrapolation.
- **ROGII-2 transfer:**
  - (a) Multi-gap pair evidence, plus a cycle check between short-gap and medium-gap consistency, flags curves that drift onto a neighbour.
  - (b) Damped 0.25-step cascades with learned per-image gain (RF on entropy and margin features).
  - (c) Cohort-quantile vote gating calibrated on the test set itself.

##### pf_on_top_of_nn_jul26: CUDA PF (cuda_pair_field_pf.cpp/.py, _kernel.cu, cuda_pf_backend.py)
- One CUDA block per (well, path) and one thread per particle (<= 1024).
- State is position plus rate with momentum. Rate noise, process noise and resample jitter follow a schedule over progress (const, linear, sqrt, quad, exp, logistic; kernel:27-65).
- Likelihood = interpolated unary energy field (outside the field = -80), plus **pair factors at keypoints on a per-particle ring-buffer history** (`state_history[(keypoint-gap) % H]`, kernel:276-299). Pair factors use the delta to the particle's own state `gap` keypoints back, outside value -30.
- So the PF enforces long-range (non-Markov) pair constraints by carrying genealogy history through resampling (kernel:516-526).
- Systematic resampling when ESS < resample_fraction * N.
- **Mode-preserving variant** (kernel:404-487): sort particles by position, split into mode_bins equal-count bins, reserve mode_particles_per_bin slots per bin, and resample within each bin by bin weight. The remaining particles are resampled globally.
- Log-evidence is accumulated per path for later pooling.
- fp64, fp32 and **bf16 fields** are all supported, to save memory (cpp:365-377). Shared memory = (7N + 2NH) x sizeof + 2N ints, max 96 KiB.
- Defaults (cuda_pair_field_pf.py:36-63): 64 particles, momentum 0.95, process noise 0.2, rate noise 0.002, resample fraction 0.5.
- **ROGII-2 transfer:** a curve-tracing PF over rows whose state is the x-position of one curve, with unary = model heatmap and pair factors = learned dx(row, row+g) distributions. History factors stop a particle locking onto a crossing curve: a jump inconsistent with its position g rows ago is penalised. Mode-bin resampling keeps multiple hypotheses alive through crossings. Running it on GPU in bf16 keeps RAM low.

##### Candidate-bank generators (generate_submission_field_candidates.py, generate_precision_*_catalogue.py, generate_submission_stage_guides.py, generate_submission_postprocessor_guides.py, generate_precision_decoder_caches.py, old_c36_carrier_catalogue.py, materialize_symmetric_crossfit.py)
- Sensors are fused in log space as both a **geometric mean** (mean log-p, renormalised) and an arithmetic mean (logsumexp - log K), and both are kept as separate candidates (gen_submission_field:185-200).
- Transition field = sensor log-ratio against an empirical gap-16 prior, with prior weight a and clip 4 (`calibrated_field`).
- Candidate grid = prior_weight {0, 0.5, 1} x factor_weight {0.1, 0.3, 1} x pool temperature {0.3, 1, 3} = 27 per sensor (old_c36:12-29). Submitted templates are 4 per sensor x 9 sensors.
- **Guide energies** (stage_guides:311-325, postprocessor_guides:149-160, decoder_caches:295-314): re-run the PF with unary + `-0.5((s - guide)/sigma)^2` for sigma in {4, 8, 16, 32}, around each upstream model's path (base/fixed/frontier stages, summary-TCN, synthetic-context). This turns any point prediction into a family of evidence-respecting candidates.
- Multigap PF splits its factor weight equally over the gaps (decoder_caches:441-463).
- Caches: probability fields stored as fp16 (gap 1) and fp32 (gap 16) (gen_field:103-119). Every artifact gets an fp64 parity check, max abs <= 1e-5.
- Nested cross-fit: (outer, scored) roles, with models trained on the remaining 3 folds. A **symmetric role reuse** step re-predicts (b, a) from the (a, b) checkpoint (materialize_symmetric:121-175).
- **ROGII-2 transfer:** a guide-tube decode. Re-decode each curve with a Gaussian tube prior around another model's curve (several widths) to get a candidate bank cheaply.

##### Router and aggregation (clean_old28_refit_oof.py, build_fold0_pool_submission_artifact.py, fit_pool103_all_data_decoder.py, aggregate_locked_pool_predictions.py, diagnose_locked_refit.py, evaluate_locked_crossfit.py)
- Final per-well decoder:
  - base = fixed candidate weights, a constrained least-squares fit from per-well Gram/cross quadratics (top_k = 18 or 12, ridge 0.1).
  - routed = softmax(-(predicted_risk - min)/T) @ paths.
  - output = (1 - r) base + r routed, with T = 0.5 and r = 0.3 when fixed (clean_old28:537-552, 746-751).
- Risk is the per-candidate RMSE. The ranker is LightGBM **lambdarank** over candidates within a well (clean_old28:500-534).
- Diagnostics worth copying:
  - Candidate-oracle RMSE and the prediction-minus-oracle gap.
  - Per-family oracle wins.
  - Router helped/hurt well counts and their SSE masses.
  - Per-quarter suffix RMSE, and short/long wells split at the median length (evaluate_locked:93-164, diagnose:61-117).
- Fold locks are combined with a **pointwise median** (aggregate_locked:52).
- pool103 profile reports OOF 6.729 and discloses that it was chosen post hoc (fit_pool103:351-365).

##### Candidate rankers and tie features (dev_candidate_joint_tie_ranker.py, dev_prefix_calibrated_tie_ranker.py, dev_sequence_feature_ranker.py)
- **Joint shift x tilt local likelihood per candidate** (joint_tie:179-300):
  - 16 tie points, 128-row windows, shifts -48..48 step 4, tilts {-8, 0, 8}, Gaussian priors (sigma 24 and 6).
  - Loss = 0.5 mean z^2 + 10 x (invalid fraction) + 0.5 x gradient-correlation loss.
  - Features from the resulting posterior: mean/std of shift and tilt, MAP shift and tilt, entropy, loss(0,0) - min loss, and min loss.
  - In plain terms: "how much does local evidence want to move this candidate, and how sure is it."
- **Prefix-calibrated version** (prefix_tie:40-120): the same features computed on the known prefix with the ground-truth path, then subtracted from the candidate's features. This normalises per-well evidence quality.
- Router specs also try rank-based softmax weights (rank / T) as well as risk-based ones (seq_ranker:149-178).
- **ROGII-2 transfer:** for each traced curve, slide it +/-dx and tilt it within local row windows against the heatmap or image evidence. Use the posterior offset, entropy and zero-shift gap as (i) ranking features and (ii) a direct local correction. The prefix-calibration idea maps to calibrating on the image's own highest-confidence segments.

##### extension_core (config, calibration, features, deployment, neural)
- Purpose: forecast horizontal GR beyond the TVT range covered by the known prefix, used as an extra reference.
- Calibration library (calibration.py): prefix-cumsum O(1) rolling affine/shift with ridge and slope clips, blend local and global affine with exp(-lead/tau), and trend extrapolation. 40-plus predeclared candidates (:149-202).
- Model inputs: 9 channels (neural.py:31-102). Models: CNN, causal TCN, and a pre-norm Transformer.
- Losses (neural:327-526): smooth-L1, multi-scale gradient smooth-L1, cosine gradient correlation, trend, multi-horizon terms, and a **shift-contrastive loss**. That last one takes cross-entropy over correlations at signed offsets {+/-4, 8, 16, 32} with the label at offset 0 and temperature 0.1. It explicitly penalises outputs that would match better if shifted.
- Chosen model: cnn_w64_d6, lr 2e-4, 20 epochs, bf16 (build_gr_extension_artifact:42-54).
- Reference priority (build_gr_extension_artifact:77-150): the well's own observed prefix GR where its TVT covers the state, else the forecast, else the affine typewell. Support masks and forecast disagreement are kept as channels.
- **ROGII-2 transfer:**
  - Shift-contrastive loss for a curve-x regressor or heatmap, to discourage near-miss offsets onto neighbour curves.
  - "Self-reference first": use the curve's own confident part as its appearance template.

##### pairwise_core caches (build_vertical_correction_cache, build_tilt_vertical_cache, build_joint_tilt_vertical_cache, build_extension_vertical_cache, build_raw_tie_candidate_cache, build_gr_extension_artifact)
- Score maps of size (49 ties x 129 shifts), stored fp16 and clipped to [-20, 0]. Window sizes {128, 256, 384, 512}. Modes: calibrated MSE or 0.5 x gradient-correlation; also tilt-marginalised (sigma 4/8/16) and joint shift x tilt (tilts -16..16 step 4).
- These maps are inputs to a "vertical correction" network.
- The correction target is projected onto an **anchored 16-function basis** [f, 4f(1-f), 4f(1-f) sin(pi k f)] (vertical_cache:43-55), which forces the correction to 0 at the anchor. There are also 8 path channels per tie (vertical_cache:84-117).
- **Synthetic-view self-supervision** (raw_tie:200-232): perturb a centre path (prediction or the true target) with `synthetic_error` (a smooth random error). The training target is -error at the ties, and features are recomputed at each shift. Up to 4 views per well. The matcher learns to recover injected misalignments.
- **ROGII-2 transfer:** train a refinement head on GT curves perturbed by smooth random x-offsets. Input = image or heatmap crops at a bank of shifts; output = per-tie correction. Unlimited synthetic training pairs and no need for a strong base model.

##### Corrections and additions to the known context
- The final output is a deep cascade of damped residual stages (0.25 steps, RF/ExtraTrees gains, small fixed blend weights, cohort-quantile votes), not just a Ridge per-well blend.
- The router is LightGBM lambdarank on per-candidate risk with softmax(T = 0.5) routing mixed 30% with a constrained-LS aggregate.
- The PF carries non-Markov pair factors through particle history. Guide-energy re-decoding is the main way it generates candidates.

LINES READ: 14939 of 14939 (all 51 files read line by line). Nothing skipped. Long lines were truncated at 110-220 characters for display, and only a few import lines were cut.

#### Chunk 07

#### chunk07 notes: pavel (ROGII-1, 29th), pairwise_core/ (20 files)
Paths are relative to .../pf_on_top_of_nn_jul26/pairwise_core/

##### config.py (951): pydantic experiment schema
- Enums list every route he tried: PairDomain keypoint/native/hybrid_native; PairTargetKind tvt / tvt_plus_z / surface_residual / tvt_md_sqrt / tvt_md_gradient; 19 SequenceContextKind variants (typewell, calibrated, suffix_alignment, learned-prefix ...) at :13-104.
- Defaults (:112-151): grid_size 384 keypoints per suffix, window 97, train/graph gaps (1,2,4,8,16,32), typewell state radius 128 (bin 1.25 ft).
- ModelConfig (:235-322): softmax over offset_bins=193 on +/-96, soft_label_sigma 3, softmax_loss_weight 0.1, regression_scale 20; structured_hard_negative_{exclusion 8, margin 1, count 1}; raster-alignment options (:290-297); message passing steps<=16, radius 4, gain 0.5.
- DecoderConfig (:795-802): edge weight = exp(-gap/tau 32) * gap^-0.25, ridge 0.008, softmax_stat "median".
- Validators encode many "screen separately" rules, i.e. heads were ablated one at a time (:419-620).

##### data_bank.py (803): per-well feature bank
- Resamples the unknown suffix to grid_size keypoints (:343-360). Channels: gr, md/x/y/z deltas, gradients, valid flags. normalize_channel uses median and IQR/1.349, clipped to +/-8 (:44-59).
- Typewell lookup per well (:399-416): typewell binned at 1.25 ft, then a state axis of +/-128 ft around anchor TVT, robust-normalised.
- Calibrated typewell (:474-499): robust affine fit (Huber-like IRLS, 5 iters, c=1.5) of visible GR against the typewell. It maps typewell intensity into this well's intensity scale.
- Prefix registration shift. Two variants: grid search shift +/-48 with MSE plus a quadratic shift penalty (:524-546), and soft shift times gain 0.1 (:449-473).
- Artificial boundaries (:261-284): duplicates each training well with the known/unknown boundary moved to fractions of the prefix. This is data augmentation by re-cutting the same well.
- prefix_context (:584-605): tail slopes over 8/32/128/512/2048 rows, tail deltas, std, ptp, spans. The only global context features.

##### decoder.py (281): least-squares integration of pair deltas
- edge_projection (:76-96) precomputes a dense (G-1)xE solve matrix once. Each well's states are then just edge_pred @ P^T (:123-126), so decoding is O(1) per well.
- Native/hybrid versions use sparse spsolve; hybrid splits each endpoint bilinearly onto the grid (:130-162).
- nonoverlap_lattice_template (:20-38): picks a random residue so that per-gap edges do not overlap. Used for path-loss training.

##### evaluation.py (281)
- Pair -> graph decode -> metrics (:154-281). Metrics are reported by horizon quartile and by short/long well (4500 ft split) (:117-143). Also tracks support_overflow, the fraction of |target| beyond the softmax radius (:266).

##### pairs.py (1267): sampling and the Torch pair bank
- sample_pairs (:33-84): random well/gap/left plus boundary-anchored, reversed and prefix-anchor pairs. Optional well_sampling_power weights wells by length.
- budgeted_*graph_pairs (:166-233): every gap-1 edge, but only N evenly spaced edges per long gap. This caps graph size.
- make_pair_window (:1077-1109): [L, R, R-L, |R-L|] plus explicit shifted differences of right minus left GR at shifts {-16..16} (abs too) plus a local-normalised version. These are hand-made correlation features.
- make_typewell_delta_reference (:1164-1208): Gaussian match of each endpoint GR against the typewell gives a state posterior. FFT cross-correlation of left and right gives a log-prior over delta, appended to meta. Same trick as model.structured_delta_logits.
- make_typewell_window_match (:1210-1267): compares a 9-sample window to typewell patterns sheared by the prefix slope (slope clamped 0.02-0.5).
- synthetic_state_window (:892-978): AUGMENTATION. Replaces the endpoint GR window with a typewell trace sampled along a random synthetic path (slope 0.03-0.5, stretch, curvature, sine warp). Labels are known for free.
- Other augmentation (:835-1049): GR gain lognormal, noise, blackout spans, channel dropout, and noise/gain/blackout on the reference.

##### model.py (2199): PairModel. Corrections and additions to known context
- Encoders. 1-D dilated residual conv (k5, dilations 1/2/4/8) over the pair window, pooled as centre/mean/max (:151-245, :751-781). Optional transformer. Optional 2-D correspondence map (:1168-1227): an 18-channel LxR outer-product raster (gr diff, abs diff, products, local-norm, gradient, z diff, offset) fed through a depthwise-separable 2-D CNN.
- Structured typewell head (:1237-1592): endpoint queries dot a context encoding to give per-endpoint state logits over the typewell axis. Optional Gaussian state prior centre from a head (:1568-1580). Then softmax, then FFT cross-correlation of left x right state probs, giving log P(delta) at offsets (:1583-1592). It is fused with the direct head via softplus(scale) times an optional learned gate on entropy/expectation stats (:996-1025, :1594-1694). Gate init is zero, so the fusion starts neutral.
- **Raster alignment** (:1323-1499). Builds a 20-channel 2-D raster: horizontal-suffix position x typewell state (GR diff, |diff|, product, local-norm, gradient, validity, coordinates; "cost" subset of 12; "learned_dot" with cosine sim of 1-D encoders). A 2-D CNN (CorrespondenceBlock or AxialRasterBlock with 1x9 then 9x1 depthwise kernels) gives a state_map[x, y]. Then optional **message passing** (:1435-1458): softmax over y per column, avg-pool along y (radius 4), averaged from columns x-1 and x+1, and state = unary + 0.5*log(neighbor_support), repeated up to 16 steps. Endpoint logits are read at columns x_left and x_right.
- Losses (:1818-2158): smooth-L1 on expected delta plus 0.1 CE to a Gaussian soft label (sigma 3). Unary CE on endpoint state (sigma 3). Hard-negative: softplus(margin + logsumexp(top-k logits farther than 8 bins) - Gaussian-weighted positive logit) (:2098-2158). Also delta-distribution / moment losses on the structured branch, pair-set and context endpoint/path losses, and a span-scaled target via logit interpolation (:1721-1784).
- Context path head (:268-317, :809-899): predicts a whole path (state, increment cumsum, or sine basis) from the context and reads it at the pair endpoints. Fusion is convex, residual, or a probability mixture (logaddexp) (:1058-1120).
- Antisymmetry option (:1050-1057): batch includes the (R,L) order and averages the output with the flipped logits.

##### native_signed_state_chain.py (452): HMM over state, the key decoder
- infer_factors (:49-97): from the model gets transition log-probs (pair delta softmax) and node unaries (structured state logits; the two partner estimates are averaged at shared nodes). Reports "partner invariance error" = |E[state] as right endpoint of edge i minus as left endpoint of edge i+1|.
- posterior_and_map (:116-183): forward-backward plus Viterbi on a state grid with transition = learned delta log-prob (offsets), unary scaled by weight w (swept 0..1). It returns the **posterior mean** and the MAP path. Start is pinned to state 0.
- posterior_and_map_edge_scores (:186-245): same, but with a full per-edge [state, delta] score tensor, so transitions can depend on the state.
- reconstruct (:260-272): linear interpolation between chain nodes; linear extrapolation of the tail.

##### native_analytic_observation_chain.py (388) / native_corridor_observation_chain.py (411)
- Analytic unary (:73-152): log N(GR_obs; a+b*typewell(anchor+s), noise), with a robust affine fit and MAD noise (minimum 5). Optionally the visible-prefix GR overrides the typewell where covered ("visible_prefix_hybrid"). Clipped to [-50,0]; invalid states get -50; NaN obs get 0. Combined as learned_w*learned + analytic_w*affine (:251-267).
- **Corridor observation** (corridor:94-157): scores each (state, delta) transition by checking 9 interior GR samples along the straight segment between nodes against the typewell. Uses either absolute residual or "affine_shape" (z-scored both sides, so it is invariant to gain/offset). Penalty -20*(1-valid fraction). Deltas are restricted to |delta|<=20 per 128-row gap. This means the transition scores whether the curve between two nodes passes through evidence, not just the endpoints.

##### native_gap_chain_screen.py (991)
- Native gap-128 chain laboratory: fp32 only; chain_pairs gives consecutive edges (:65-93). chain_moment_loss (:106-127) penalises the per-well mean edge residual, i.e. **drift/bias regularisation across a whole chain**. Path-loss steps are run with BN frozen (:340-341).
- configurations() (:473-969) is the experiment log: c63 to c74 (reverse windows, moment weights 0.1/0.5/2.0, typewell delta/window references, structured state with unary weights 0.02-0.10, gaps 128/64/32, calibrated typewell, channel dropout 0.04).

##### local_tie_correction.py (1286): post-hoc low-order correction (used in submission)
- tie_scores (:148-339): for tie points every 8 grid nodes, take a window of rows (64-512) and score shifts in +/-48 or 64 by many modes: calibrated_mse, huber, trimmed, smoothed, local_affine, shape (high-pass correlation), multigradient, wavelet band correlation, event (sparse top-quartile gradient markers), marker-weighted, banded DTW (:57-107), tilt_profile (also maximises over a local tilt).
- Reference models (:342-631): affine typewell; prefix-shift registration (minimise log noise plus shift prior); boundary/linear gradient warp (intercept plus slope, multi-window inverse-variance weighting); quadratic or isotonic calibration.
- Combining ties (:670-791): line_weights = precision 1/(var+floor). The endpoint correction is fitted as a robust line through the origin (Huber IRLS, or weighted median) or as line+bump 4f(1-f) with ridge. Also coherent_line_scores (score of a single endpoint e summed over ties at e*f) and chain_posterior_mean (Gaussian-random-walk forward-backward over ties).
- Takeaway: only low-dimensional (line or bump) corrections are applied on top of the graph decode. This damps noisy per-tie evidence.

##### learned_tie_matcher.py (1200)
- Learns the tie scorer. 20 hand features per (tie, shift) (:28-49, :185-414), or a window CNN over a 7-channel 64-sample sequence (obs, cand, residual, smoothed residual, gradients, valid). Trained by CE against a Gaussian label (sigma 2) on the shift.
- Training data come from **synthetic error paths**: endpoint +/-32 times f + curvature + sine wave, capped at 44 (:417-436), applied to the true TVT. Alternatively real in-sample predicted paths plus half-scale synthetic error (:513-606). Augmentation: noise, blackout, reversal.
- Recipe grid over prior, evidence weight, gain, weight mode and fit mode is chosen by path RMSE (:766-920).

##### screen_raw_tie_context_nn.py (1044) / screen_synthetic_drift_corrector.py (800) / nested_synthetic_drift_corrector.py (406)
- RawTieContextNet (:104-390): input is a [tie x shift] candidate grid of features (plus a raw-sequence 1-D CNN per candidate). It runs 2-D convs over (tie, shift) with a zero-initialised output, adds analytic_weight*analytic and a shift prior (sigma 24), takes a softmax over shift per tie and the expected tie shift, then multiplies by a smoothness-regularised tie->coefficient matrix (ridge on 2nd differences) (:400-409). Context variants: local 2-D, prefix/suffix cumulative means, global TCN, BiGRU, transformer along ties.
- The loss is the **exact path SSE in closed form** via per-well Gram matrices: coef^T G coef - 2 coef.dot (:787-802). Plus interpolated state CE and pair-delta losses (distribution of state differences at gaps 1/2/4/8 via outer-product scatter) (:442-514).
- Augmentation warp_candidate_states (:538-562): grid_sample shifts the whole candidate grid by a random smooth field and also shifts the label. This is label-consistent geometric augmentation on cost volumes.
- Synthetic corrector: trained on synthetic-truth caches, inference on frontier-centred caches. Low-frequency loss on pooled coefficient errors at 1/2/4/8 segments, plus an endpoint loss (:553-576). Deterministic seeds. The scalar gain alpha is fitted in closed form, clipped to [0,1] or [0,1.5].
- Nested version: candidate, epoch and alpha are chosen on the inner fold, then refit excluding the outer fold, which is evaluated once (:44-155, :312-346).

##### screen_fixed_vertical_decoder.py (444) / screen_tilt_vertical_decoder.py (335) / screen_joint_tilt_decoder.py (412)
- All selection uses closed-form sufficient statistics, so the SSE of any (line, curve) x gain candidate is computed without materialising rows (:128-251). Candidates are ranked by **worst cross-fold ratio**, then mean ratio (fixed:412-417; tilt:131-135). This is a robust selection rule.
- Joint tilt (:43-154): emission over (shift, tilt) is profiled or marginalised over tilt. **Slope-consistent Viterbi**: transition penalty -0.5*((delta - slope*coupling*gap/window)/sigma)^2. The local tilt estimate predicts the next step; max step is 48.

##### nested_oof.py (650)
- Nested CV: an inner run picks best_epoch, then refit on all non-outer folds for that many epochs; outer evaluated once (:43-73, :628-646). EMA, AMP choice, unary-pretrain freeze.
- Path loss (:309-495): solve states differentiably (pred_edges @ projection^T) on a non-overlapping lattice and add a path loss. **balance_output_gradients** rescales the path weight to edge_grad_norm/path_grad_norm, capped at 100 (:443-465).

##### submission_inference.py (429): what was actually shipped (this path)
- Per fold: all_graph_pairs, then predict_pairs (median of softmax), then decode_edges (dense LS projection), then correct_state with the tie recipe (separate recipes for short vs long wells, split at 4500 ft) as a line or curve correction times gain. Average states over folds, then interpolate to rows (:178-359). Validates the id schema and finiteness and writes a manifest. No PF in this script.

##### Corrections to known context
- The "FFT cross-correlated endpoint posteriors" exist twice: as the model head (model.py:1583-1592) and as a non-learned meta feature (pairs.py:1164-1208).
- Hard-negative loss: top-k=1 by default, exclusion 8 bins, margin 1, positive = Gaussian-weighted logit (not argmax).
- The Viterbi here is a forward-backward/MAP over learned delta transitions and learned node unaries (native_signed_state_chain). There is also a slope-consistent Viterbi over ties (joint_tilt). Both are separate from grid.py.
- This submission_inference path is graph-LS + line/curve tie correction + fold mean. Any Ridge blend or PF lives elsewhere.

##### Transferable to ROGII-2 (curves in images)
1. **Column-wise state softmax plus neighbour message passing** (model.py:1435-1458). For a curve heatmap H[x(depth), y]: take a per-row softmax over x, avg-pool +/-r, add gain*log(mean of neighbours' support) to the unary, and iterate about 4-8 times. It is a cheap differentiable smoothing layer that reduces fragmentation. Can go inside the net or be used post-hoc.
2. **Forward-backward posterior mean plus Viterbi with learned transitions** (native_signed_state_chain.py:116-245). Use posterior-mean x per row instead of argmax for sub-pixel x and robustness. posterior_and_map_edge_scores supports state-dependent transitions, e.g. penalising moving into a pixel claimed by another curve.
3. **Corridor transition scores** (native_corridor:94-157). When decoding on a coarse row grid (every k rows), score the transition (x_i to x_{i+k}) by sampling the heatmap along the straight segment. This fixes skipping across gaps and the jump-to-neighbour-curve problem at crossings. Use the shape-normalised variant for colourless/faint ink.
4. **Slope-consistent transitions** (joint_tilt:75-154). Augment the state with a local slope estimate and penalise delta - predicted slope. At crossings, curves keep their direction, which preserves identity through X-crossings. This is a direct fix for identity swaps.
5. **Cost-volume augmentation by smooth warps with label shift** (screen_raw_tie_context_nn:517-562) and synthetic-path augmentation (pairs.py:892-978; learned_tie_matcher:417-436). Synthesise curves by drawing a known trace along random smooth paths (slope, curvature, sine warp) to get free labels for colourless or rare styles.
6. **Hard-negative loss on per-row x-softmax** (model.py:2098-2158): softplus(1 + max logit beyond 8 px from GT - GT logit). Directly targets "jumped to the neighbouring curve" errors.
7. **Low-order global correction with robust weighting** (local_tie_correction:670-756). After decoding, fit residual offsets per window and apply only a precision-weighted Huber line/bump. This could correct systematic drift of a traced curve against a calibration.
8. Selection by **worst-fold ratio** with closed-form SSE statistics. Also gradient-norm balancing of path loss vs local loss, capped at 100 (nested_oof:443-465). Useful when adding a continuity/path loss to a heatmap net.
9. RAM: fp16 caches for big candidate arrays (screen_* :891-893); budgeted long-range edges (pairs.py:166-233); a decode matrix precomputed once.

LINES READ: 15030 of 15030 (all 20 files read in full, every line; none skipped)

#### Chunk 08

#### chunk08 notes — pavel ROGII-1 (29th), pf_on_top_of_nn_jul26: pairwise_core inference/training, pf_baseline_core, pf_core, ranker_core, pool_submission_inference

Paths are relative to `package_src/repo/representations_bank_jul22/pf_on_top_of_nn_jul26/`.

##### 1. pairwise_core/submission_lattice_inference.py (633)
- Five pairwise members are predicted in parallel on 2xT4. Members are load-balanced greedily by cost (2048/batch_size), using a thread per GPU (:187-272). Inference runs in fp16 by default (:52).
- `lattice_states` (:287-321): the lattice projections are precomputed offline, 96 samples (`selected` edge subsets + `projections`). For each sample, state = edges[:,subset] @ proj. The final state is the **median across the 96 samples**, which is a robust solve over random non-overlapping edge subsets (confirms the known "lattice median").
- `compose_states` (:354-401): final = lattice-median(mean of 5 members) + 0.5*(triple_correction + quad_correction). Each correction is the "tie" correction (`correct_state`) applied to the 3-member and 4-member LS states and averaged over recipes. The recipe is chosen by span (short vs long, threshold 4500 ft).
- Runtime projection (:447-482): it measures throughput, scales linearly to 200 wells, then applies ×1.35 + 120 s safety. **Transferable:** this is a cheap budget guard to use before Kaggle pushes, in the same spirit as our RAM-budget rule.

##### 2. pairwise_core/submission_summary_tcn_inference.py (1387): the full post-stack
Stages, in order:
1. Base/fixed states. These use 6 checkpoints, with c115 = mean of the last two (:177-226).
2. Per-well "likelihood score maps" over SHIFTS × TIE_COUNT tie points (:306-400). Each map scores how well a vertically shifted path matches a reference: GR extension forecast (window, mse/gradient), tilt profile, and joint shift×tilt.
3. `vertical_frontier` (:478-594):
   - consensus: posterior ties → coefficients on the {fraction, 4f(1-f)} basis.
   - smooth: emission = w·score − 0.5(shift/σ)², then **Viterbi over shift states along the tie points**, then ridge projection to a low-dim node basis.
   - Each path is applied as fixed + gain·(decoder − fixed), and the results are blended (alpha) with the tilt Viterbi path and the joint shift-tilt decoder.
4. `apply_summary_tcn` (:597-683): a CorrectionNetwork takes the posterior features of the joint maps plus 6 path features (current−base, fixed−base, their difference, gradient, position, log length). It outputs coefficients of an interpolation basis, which are added to the frontier and scaled by alpha.
5. Synthetic-context nets (RawTieContextNet) in two variants (:686-1180): local + 3 global seeds, combined as **median of the globals, then 0.5·local + 0.5·global**. The optional phase-extension variant is a dual encoder over base + extension features.

**Transferable to ROGII-2:** a "global low-rank vertical correction" stage. Score shifts at ~N tie points, Viterbi across the tie points with a Gaussian shift prior and transition σ, project onto a smooth basis, then add with a gain. This maps to: per-curve x-offset correction along y after initial tracing, e.g. to fix a curve that locked onto a neighbour.

##### 3. pairwise_core/train_screen.py (872): pair-net training loop
- Losses (:47-115, 222-257):
  - path-state SmoothL1 on residual/20, with optional tail weighting (0.25+pos)^p.
  - **low-frequency cosine-basis loss**: project the residual onto the first K DCT modes and penalise that.
  - quartile-point and endpoint losses.
  - `coherent_bias_loss`: per-well gap-weighted endpoint bias via scatter_add.
  - `fixed_gap_moment_loss`: mean residual per well at a fixed gap.
- Path loss during training (:628-792): sample wells and build the edge graph (budgeted, or a random non-overlapping lattice). Solve states with the **differentiable LS projection matrix**, `states = edges @ P^T`, so the loss is on the integrated path. Path loss weight is adaptive, set as path_weight = w·‖∇edge‖/‖∇path‖ and capped (gradient balancing).
- Other training details:
  - Structured-unary pretraining epochs on synthetic states, then the matcher is frozen (:129-186, :411-424).
  - `wells_per_batch` grouping, so a batch contains pairs from few wells (:189-219).
  - EMA weights used for evaluation; selection on path RMSE, with patience.
  - Long/short span roles split at 4500.
- **Transferable:**
  - (a) Train local edge/offset predictions but backprop through the differentiable global integrator, i.e. the loss is on the decoded curve. For us: a loss on the decoded trace, not only the per-pixel heatmap.
  - (b) A low-frequency DCT residual loss to penalise slow drift.
  - (c) Gradient-norm balancing between local and global losses.
  - (d) Batches grouped by sample.

##### 4. pf_baseline_core: classic particle filter (PF) + GR extension + PCA projection
- **pf/core.py (639).** Numba PF with a deterministic xorshift RNG. Per-path seeds are nested, so the first K paths are stable for any K (:571-577, :585).
  - State is (u = tvt+z position, rate). Momentum and noise follow an MD-progress schedule (constant/linear/sqrt/quadratic/exp/logistic, :321-339).
  - The likelihood is Gaussian or Student-t on GR residual/σ, with residual² clipped and a likelihood floor (:473-484).
  - The expected GR blends typewell with the known prefix log. A separate extension weight applies beyond the observed prefix maximum (:464-472).
  - Systematic resampling triggers at ESS < fraction·N, with position and rate jitter (:497-522). Per-path log evidence = Σ log mean-likelihood.
  - σ is estimated from the prefix in three variants: std, std of zero-filled values, and robust MAD (:219-234). A two-regime short/long span selector (:548-568).
- **pf/metrics.py (151).** Path aggregation: evidence_best, uniform mean, or evidence-softmax with temperature (:34-74). Hold weight shrinks toward the anchor. All K×T combos are scored cheaply via the error Gram matrix (w^T G w) (:91-147), so one simulation gives many aggregation scores.
- **pf/search.py + candidates.py + protocol.py.** Coordinate-descent search one axis at a time:
  - Screen on 96 wells, promote the top 2 to all wells, always including "retain current".
  - Wrapped in nested 5-fold CV, with early stop when the partial pooled RMSE exceeds the best by a margin.
  - The search space covers schedule curves, likelihood type, noise, and more.
- **extension/.** A forecaster predicts GR beyond the known prefix as a correction to a prefix-affine baseline (slope clipped to [0,2], ridge 100). Inputs are 9 channels: normalised typewell/horizontal, correction, diffs, known mask, position, slope, offset. Models are CNN/TCN/transformer, with SmoothL1 β=0.5 and the target clipped to ±30 and divided by the residual scale.
  - calibration.py lists about 50 classical calibrators: shift, affine, local tails, blend, trend.
  - Prefix sums give O(1) windowed regression (:6-42).
- **projection/projector.py (431).** A PCA prior on whole-path shapes:
  - Encode the path as a normalised-progress signature (endpoint removed, optionally divided by span^p) on 32 points.
  - Project onto the top-k PCA components fitted on training targets, with separate bases for short and long spans, and blend 0.5 with coefficient scale 0.5.
  - Other modes: overlapping windows with a sin² taper (:204-218), or a Legendre polynomial fit.
  - Final deployed config (pca_transfer_oof:45): endpoint_u, 32 points, 2 components, blend 0.5, span threshold 5000.
  - **Transferable:** shrink each traced curve toward a learned low-rank shape prior. Fit PCA on GT curve signatures resampled on y, and apply with blend ~0.5 to fill gaps and suppress jitter.

##### 5. pf_core: PF driven by learned fields
- **analytic_energy.py.** Converts the PF observation model into a dense energy field [rows × states] (state step 0.2, radius 256), so neural fields and the analytic field are interchangeable.
- **native_field_pf.py.** The same numba PF, but the likelihood is interpolated from the energy field. Out-of-range returns −80.
- **pairwise_fields.py.**
  - Gap-g transition log-probabilities come from the pair-net log-softmax over delta values.
  - The gap-1 unary comes from `last_state_logits`, with the initial state pinned at the centre.
  - Fields are cached as float16 npz to save RAM and disk.
- **decoders.py.**
  - `exact_filter` is a forward filter on the GPU. Each transition is an **FFT convolution of the posterior with the tempered delta kernel**, times the unary^w. Output is the mean, mode or median per row.
  - `particle_filter` keeps particle histories and adds **skip-gap factors**: particle_state − history[row−gap] is scored by the gap-g field (−30 if outside support). It also has fixed-lag smoothing (lag up to 384).
  - **Transferable:** the long-range skip-gap factor is a cheap fix for identity drift and fragmentation. Score each hypothesis against its own position g rows back using a learned Δx distribution at gap g. The FFT convolution keeps the transition cost at O(S log S).
- **calibrated_pair_factor_screen.py.** Calibrated factor = clip(log p_nn(Δ) − a·log p_prior(Δ), ±4). The prior is the empirical gap-16 Δ histogram (label σ 3), and a ∈ {0.5, 1}. This turns the net into a likelihood ratio so it is not double-counted with the PF dynamics prior.
  - **Transferable:** when combining a learned transition with a hand dynamics prior, divide out the empirical prior and clip.
- **native_pair_factor_screen.py.** Includes a parity check that zero factor weight reproduces the analytic control exactly (:210-229), which is good practice. Factor sets are 1/4/16/64 with weights 0.01–1, and three pooling modes: joint, analytic, uniform.
- **config.py (469).** A record of many tried variants. Most did not reach the final pipeline, though the summary in section 8 says the final pool includes guided and multigap families. Variants include:
  - StateEnergy, Transition, PathScorer (candidates_per_well 24, hard 8, target-MSE temperature 25), CoefficientFactor, RasterEnergy, NeuralLikelihood/Observation, block-particle.
  - Frozen gap-16 pair factor (weight 0.3, 64 paths, pool temperature 0.3).
- **nested_path_bank_aggregation_oof.py.** Combines about 19 candidate paths (analytic + 9 raw + 18 calibrated) with **simplex weights**:
  - Order candidates by SSE and keep the top-k (k up to 28).
  - Solve SLSQP for min w^T G w − 2 w^T c + ridge·scale·‖w − 1/k‖², with w ≥ 0 and Σw = 1, using per-well Gram matrices.
  - Hyperparameters are chosen by 5-split grouped inner CV.
- **strict_per_well_router_oof.py.** A per-well hard router:
  - LambdaRank (LightGBM) over candidates. Relevance = floor(30·(1 − rank of RMSE)), groups are wells, sample weight is rows.
  - Features: candidate one-hot, metadata, path-vs-GR residual statistics, row-rank features, shape deltas vs the median path, well features.
  - The router picks the argmin of predicted risk. Reports include oracle RMSE and equal-mean RMSE.
- **soft_router_on_path_bank_oof.py.** Final = (1 − f)·simplex_aggregate + f·softmax(−risk/T)·paths. T and f are chosen by grouped inner CV, with an identity fallback (f = 0). This is the deployed combiner (see section 8).
- **pca_transfer_oof / pca_path_bank_transfer_oof.** Apply the frozen PCA projector to the OOF outputs, inverting the hold to recover the pre-hold path.
- **screen.py.** Grid over transition family (empirical histogram vs pairwise net) × unary family (none / pairwise occupancy / raw GR / extension GR) × temperature, using exact_filter.

##### 6. ranker_core: per-sample candidate risk ranking
- **features.py `_path_representation_features` (:164-312).** Per candidate and per range (whole/short/middle/long):
  - GR-consistency RMSE/MAE/bias/q90/corr.
  - Distance to the median path.
  - Rate/acceleration statistics, net change and total variation.
  - **Offset probe:** re-score the candidate shifted by ±2/4/8 and record the best offset, its improvement and the margin to the second best. This measures whether the path sits in a local optimum.
  - Endpoint rank/z within the pool.
- `well_features`: geometry, GR spectral fractions, autocorrelation, and prefix GR-calibration quality.
- **backtests.py.** **Pseudo-backtest:** truncate the known prefix by 128/384/768 rows and re-run every candidate recipe on the truncated prefix. The per-candidate errors where truth is known (RMSE, MAE, bias, q90, endpoint, rank, regret, cross-horizon slope and curvature) become ranking features.
  - **Transferable to ROGII-2:** self-supervised per-image QC. Where a curve is confidently traced on some rows, hide them, re-trace, and score each method or parameter set. Use that score to choose the parameters per image, e.g. for colourless images or fragmentation-prone images.
- **ranker.py.** Model families: LGBMRanker lambdarank (350 trees, lr 0.035, 15 leaves, min_child 100, λ 20, truncation 32), or regressors on log1p(rmse²).
  - Selection is 3 feature iterations with importance pruning (keep 98% of cumulative gain, 32–128 features).
  - Iteration 3 adds within-well relative z-score and rank versions of the features (`feature_data.iteration_three`), plus long−short and curvature terms.
  - Combination specs: top-1/2/4, or softmax T ∈ {0.25..8} with shrinkage {0, 0.25, 0.5} toward the median path.
- component_gate.py applies the same machinery to component predictions plus median/trimmed-mean baselines. Other files: export_paths (memmap path bank with SSE verification), pool, bank, metrics.

##### 7. pool_submission_inference.py (1411): the deployed final submission
- Runs the pairwise members on 2 GPUs and extracts gap-16 transition fields per member. Gaps 16/32/64 are used for c115.
- Sensor fusion (:339-364):
  - "all_geometric" = mean of log-probabilities, renormalised (product of experts).
  - "all_arithmetic" = logsumexp − log M (mixture).
  - c115_selfavg = logaddexp of two checkpoints.
- Candidate families are generated with a CUDA PF (`cuda_pf_backend`, in chunks of 10 wells):
  - submitted pair-factor fields.
  - **guided PF**: energy − 0.5((state − guide)/σ)², using upstream stage outputs (base/fixed/frontier/summary_tcn/synthetic) as soft guides.
  - legacy fields.
  - mode-preserving PF.
  - analytic.
  - pairwise-guide.
  - multigap (factors split evenly across gaps).
- Router features include strict features, a joint-tie sequence vs prefix calibration, and neural path-energy statistics (mean/late_mean/slope) of each candidate under the calibrated fields (:848-989). The feature schema is checked against a saved profile.
- **Final = (1 − route_fraction)·(aggregate_weights @ paths) + route_fraction·softmax(−risk/T) @ paths** (:1311-1325). This is a pool of 43–127 candidates plus a frozen simplex blend and a LightGBM-ranker soft router.
- Determinism: TF32 and reduced-precision reductions off, deterministic algorithms on, 1 thread per BLAS. The runtime estimate is extrapolated to 200 wells.

##### 8. Corrections / additions to known context
- "Ridge per-well blend" is incomplete. The final combiner is a **nonnegative simplex-weighted path-bank aggregate (SLSQP with ridge toward uniform) + a LambdaRank soft router**, mixed by route_fraction and chosen by grouped inner CV. A PCA shape prior was also used in OOF experiments.
- The lattice median is over **96 precomputed random edge-subset projections**, combined with tie corrections from the 3- and 4-member means (0.5 each).
- The PF is not used only as "mode-preserving". The final pool has about 7 PF families, including a guided PF that turns upstream deterministic outputs into soft Gaussian guide energies.
- The NN transition fields enter the PF as likelihood ratios against the empirical prior, clipped at ±4.

##### 9. Top transferable ideas for ROGII-2 (ranked)
1. **Candidate pool + per-image risk ranker.** Generate many traces (different decoders and parameters), compute cheap QC features (agreement with the probability map, offset-probe local-optimum margin, distance to the median candidate, smoothness, row-rank), then LambdaRank with softmax blending and shrinkage to the median. This addresses crossings and recall.
2. **Pseudo-backtest features.** Hide confidently known parts of a sample, re-run each candidate, and use the per-candidate error as a feature.
3. **Skip-gap factors in sequential tracing** (score x(y) − x(y−g) with a learned Δ distribution at several gaps), plus fixed-lag smoothing. This targets fragmentation and identity swaps.
4. **FFT-convolution forward filter.** An exact posterior over x per row in O(S log S). Use mean, mode or median as the trace.
5. **Train through the integrator.** Use a loss on the decoded curve, add a DCT low-frequency residual loss, and balance gradient norms.
6. **PCA low-rank shape prior.** Use blend 0.5 and two components on a normalised signature.
7. **Likelihood-ratio calibration.** Compute NN − a·prior and clip, before multiplying with a hand-written dynamics prior.
8. **Memory and runtime hygiene.** Use float16 field caches, chunked processing (10 samples), and a timing projection with ×1.35 + 120 s margin.

LINES READ: 14798 of 15319. Not read: pf_core/native_pair_field_pf.py (417) and pf_core/probability_fields.py (104), both covered elsewhere per instructions. Blank and bracket-only lines were stripped for display only. I also read ranker_core/ranker.py and extension/{config,maps,metrics}.py, which are not in the list but are imported.

#### Chunk 09

#### chunk09 notes — pavel (29th ROGII-1), pf_on_top_of_nn_jul26 refit/orchestration + tabular_5043_src
Paths relative to package_src/repo/. P = representations_bank_jul22/pf_on_top_of_nn_jul26, T = tabular_5043_src.

##### A. Candidate-pool ranker core — P/ranker_core/ranker.py
- Per well: a fixed list of K candidate paths. Model predicts each candidate's risk (RMSE). Families: LGBM regressor on log1p(rmse^2) (:185), LGBM lambdarank with relevance = floor(30*(1-rank/(K-1))) (:175), catboost, xgb. Params: 350 trees, lr .035, 15 leaves, min_child 100, L1=1, L2=20 (:86-147). Sample weight = rows/K per candidate (:164), so long wells count more.
- Combining (:247-282): either the mean of the top-n (n=1,2,4) or softmax(-risk/T) with T in {.25..8}, plus "robust shrinkage" toward the per-row median of the pool (0/.25/.5), over pool subsets k in {4..128}. The spec is picked by nested inner CV.
- Iterative feature pruning (:229-237): keep enough features for 98% cumulative gain, at least 32 and at most 128. Then three iterations x three representations (sampled/native/both); the top two are promoted (:412-473).
- **ROGII-2:** a per-image pool of curve hypotheses (decoders, thresholds, linkers), each with a learned risk. Use a soft top-k blend plus a shrink toward the pool median instead of a hard argmax. The median shrink is a cheap fix for identity swaps or outlier tracks.

##### B. Full decoder refit — P/refit_full_decoder_oof.py (2444 lines)
- The final router pool has up to 127 candidates in 8 families (:99-108): analytic PF, pairwise-guided PF (Gaussian guide energy -0.5((s-g)/σ)^2 with σ∈{4,8,16,32} added to the PF energy field, :326-352), multigap pair-field PF (gaps (16,32)/(32)/(32,64), weights .1/.3, :145-149), legacy/submitted fields, stage, postprocessor (TCN/synthetic), and mode-preserving PF.
- Final prediction (:1996-2015) = (1-f)*aggregate + f*soft-routed blend. The aggregate is a ridge/top-k linear stack fitted on per-well Gram matrices (well_quadratics, fit_weights). The routed term is a softmax over the LGBM risk with route fraction f∈{.1,.2,.3,.5} and T∈{.1..4} (P/seamless:125-126). Router family (lambdarank vs lgbm) and candidate subset are chosen by inner CV, either pooled or with a mean/max-fold objective (:1926-1961).
- Router features:
  - Path-energy features (:1278-1342): interpolate each candidate path through an energy field (a cell outside the field = -30). Statistics are mean/std/q10/min/early/late/slope plus bin means.
  - The "neural energy" variant scores each candidate's gap-16 increments under the pairwise NN's transition log-prob field, optionally prior-calibrated (:1484-1533). Optional rank transform within the well (:1376-1393).
  - Tie features: candidate-level vs prefix-calibrated "tie" sequences (:1021-1115).
- Diagnostics: a candidate-oracle RMSE and the oracle gap are saved only after the locked prediction (:1557-1618, 2134-2142).
- **ROGII-2:** score every candidate trace by integrating the NN's own probability/heatmap along it (mean, min, q10, early/late, slope, per-bin). This is a strong, cheap re-ranking feature for linking choices. Also, "guided re-decoding" (adding a Gaussian prior around a candidate to the energy, then re-running Viterbi/PF) turns one candidate into a family of nearby, consistent ones.

##### C. Mode-preserving PF screen — P/screen_mode_preserving_pf.py
- modes (bins, particles/bin) ∈ {(0,0) systematic, (4,1), (4,2), (4,4), (8,1)} (:65-71). Quantile-bin reserve on resampling, plus a parity check that mode (0,0) reproduces the strict path to 1e-5 (:524).
- Batches of 30 wells on CUDA (:162-201). Seeds = seed_base + (well+1)*1000003 + i*9176 (:246-251).
- Per-mode RMSE, per-well oracle and "wins" per mode (:543-562). Modes go into the router pool as candidates; they are not picked globally.
- Correction to known context: the mode-preserving PF output is **one candidate family in the router**, not a replacement for the systematic PF.

##### D. Seamless pairwise transfer / candidate screening — P/seamless_pairwise_transfer_oof.py
- "Sensors": c105, c115, geometric = mean of log-probs renormalised with logsumexp, arithmetic = logaddexp - log2 (:237-252).
- Calibrated field = clip(logp - a*prior, ±4) (:314-323). The prior is an empirical gap-16 delta histogram with label σ=3 from the training folds only (:410-416). This is a log-likelihood-ratio vs prior.
- Two-stage screen (:438-704): a broad pass (16 paths, T=1) over sensor×prior×factor groups, then the top 4 groups are refined over path_count {16,64} × pool_T {.3,1,3}, and the best one per group is kept. Simulations are cached per (sensor, prior, factor) so many pool temperatures reuse one PF run (:470-502).
- State grid ±256 in steps of 0.2 (:119-120).
- **ROGII-2:** turn the link/transition NN outputs into log-ratios vs an empirical prior (dy/dx histogram per gap), and clip them. This stops the prior from double-counting smoothness. Ensemble two checkpoints by both geometric and arithmetic pooling, and treat each as a separate candidate.

##### E. Orchestration / crossfit refits — P/refit_submission_*.py, run_full_refit.py, run_clean_old28_full_refit.py, strict_carrier_extensions.py, materialise etc.
- Strict "outer × scored" crossfit: every upstream model for scored fold s under outer o trains on folds ∉ {o,s} (refit_submission_pairwise_crossfit.py:137-141). Symmetric (o,s)/(s,o) checkpoints are reused (run_full_refit.py:302-325; synthetic :304-308).
- The decoder trains on candidates generated from such models, so its training inputs have test-like noise.
- Pairwise ensemble members: c36/c41/c86/c75/c105 with fixed epochs 31/34/14/33/19, plus c115 = c105 continued for 6 epochs (refit_submission_pairwise_all_data.py:24-30, 123-130). c105/c115 are weighted 0.5/0.5.
- The all-data refit uses fp32 and keeps the epoch counts fixed. Batch 512→384 with path-loss steps 2→4 and wells 2→1 keeps the samples per epoch unchanged (:143-155). Recorded public score 7.911.
- Other artefact-safety mechanisms: subprocess task runner with a JSON state file, cached outputs, OMP threads=1, and sha256 validation of source configs (run_full_refit.py:44-135, 187-266).
- Fixed old specs per fold, e.g. aggregation top_k 18/28/3, router T .1-.5, f .1-.5 (run_clean_old28_full_refit.py:43-56).
- The GR-extension NN forecasts GR beyond the prefix and is crossfit too (strict_carrier_extensions.py:56-125).
- Summary TCN / synthetic-context postprocessors (refit_submission_summary_tcn_crossfit.py, _synthetic_context_crossfit.py):
  - They predict coefficients on an interpolation basis added to the path: path + B@c (:261-272).
  - Four components: local plus global0-2. Combined = 0.5*local + 0.5*median(global0..2) (:318-324).
  - Synthetic-truth training views are cached (synthetic_truth_view4_c115.npz).
- run_candidate_pruning.py / summarize_pool_size_sweep.py:
  - Family-ablation profiles. Pool sizes 43/59/79/83/95/103/119/127 are evaluated by locked 5-fold OOF, and the per-outer profile is chosen by inner router CV.
  - Final pipeline (run_e272_pipeline.py:51-134): PF83 pool + a **RAFT provider** (export_raft_raw.py) → 32-path candidate pool (build_e272_candidates.py) → "E272" all-data selector. So the final submission merged a RAFT optical-flow-style model with the PF pool. **Correction: the final selector pool is 32 paths from PF83+RAFT, not the 127-pool.**
- validate_cuda_pair_field_pf_real.py: CPU-numba vs CUDA PF parity (path RMSE, resample-trace mismatch) and speedup benchmark. validate_tie_vectorization.py: bit-exact check of a vectorised rewrite.
- **ROGII-2:** crossfit the upstream model when training a downstream ranker or linker. Train the linker on OOF predictions, never on in-fold ones, or it learns overconfident inputs. Run a parity test every time a numba or GPU rewrite is made.

##### F. tabular_5043_src — target-free tabular path refinement (a "frontier" cascade)
**F1. Its own numba PF** (T/pf.py):
- State = u = tvt + z, plus a rate. rate = .999*rate + .002*N; pos += rate*dmd + .005*N (:237-238).
- The emission reference blends the typewell with a **self-reference built from the well's own prefix (observed GR vs known TVT)** using prefix_weight .25-.75 (:244-247, 123-130).
- σ comes from prefix residuals, clipped to [10,60], in nonnull/public/robust (MAD) variants (:131-142). σ is scaled ×2-4.
- ESS < 0.5N → systematic resampling with jitter (pos .1, rate .001) (:263-281). Per-path log-evidence (:252).
- Prediction = evidence softmax with T=5 (short wells) or 10, then 0.9*pred + 0.1*anchor (:327-334).
- Bank (T/pf_bank.py:15-99): 7 dynamics profiles × pool T {5,7.5,10,15} + uniform + best + quantile paths, plus diagnostics (evidence gap, entropy, ESS).
- **ROGII-2:** build the trace emission from both a global appearance model and the **colour/width/texture learned from that curve's own confidently traced segments** (self-reference). Also estimate noise σ per image from the confident part.

**F2. HMM/lattice candidate generation** (T/broad_hmm_bank.py):
- 4 emission costs (raw_corr, smooth_corr, fixed_mae, local_affine) mixed in 27 weight specs (pure/pair/triple/all/focus) (:31-55).
- × first-order penalties {.01..2.4} (9 values) and second-order (accel, vel) settings → about 308 paths, plus the PF bank (:91-121). Paths are corrections on a node lattice, interpolated to full resolution.
- T/run_classifier_hmm_v1.py: a classifier on node×shift-class gives emissions with temperature. Then forward-backward posterior mean or Viterbi with quadratic transition -p*((Δs)/8)^2 (:27-73).
- **ROGII-2:** generate a broad candidate bank by sweeping emission mixtures × smoothness penalties in the existing Viterbi. This is cheap diversity, and it helps recall when one setting misses a faint curve.

**F3. Candidate feature engineering** (broad_hmm_bank.py:148-257, broad_hmm_gr_features.py, broad_hmm_position_features.py, broad_hmm_posterior_features.py):
- Every feature appears **three times: raw, within-group rank, and robust relative ((x-median)/max(MAD, .1·std, 1e-3), clipped ±20)** (:245-256).
- Cost along the path vs the row minimum ("excess") and the rank of the chosen state.
- Path smoothness and curvature.
- Segment-wise correlation, MAE and affine error, both overall and in 4-8 segments, plus first/last windows at 10/25/50%.
- Multi-scale smooth, highpass and gradient transforms.
- Residual autocorrelation at lags 1-64.
- **"Local optimality surface"**: re-score the candidate shifted by offsets {-6..6} × tilts {-6..6}. Features are the best-vs-center gap, the margin, and the best offset/tilt (gr_features:123-159). A candidate that improves when nudged is wrong.
- **Pool "cloud" density**: distance to the 1st/4th/8th nearest candidate and neighbour counts within 1/2/4/8 (bank:221-235). Consensus support counts as evidence.
- Posterior-relative features: delta to the top-8 blend, margins (top1-top2, top1-top8), score entropy, top-8 dispersion (posterior:32-153).

**F4. Targets and rankers:**
- **Directional utility targets** (run_broad_hmm_ranker_v1.py:30-44, posterior:156-168):
  - utility = cosine(-(candidate-base), base residual).
  - alpha* = clip(-cross/norm, 0, 1).
  - gain = (-2α·cross - α²·norm)/SSE_base.
  - These label "how much moving toward this candidate helps", not the candidate's own error. Relevance = 32-level rank buckets.
- Two rankers (utility and absolute path risk) are z-normalised and averaged ("blend"). Models: LGBM lambdarank (450-750 trees, 31 leaves, min_child 120-600, L2 40-60) and CatBoost YetiRankPairwise on GPU (catboost_v1:21-40).
- Actions: mean of top {1..64}, rank-weighted top-k, softmax over top-k, and **greedy-diverse top-8** (skip candidates within RMSE 1/2/4 of already-picked ones) (ranker_v1:103-132).
- The step is always shrunk: pred = base + α(sel-base) with α∈{.025..1}. Accepted α were .2-.35.
- **Train on carrier, transfer to frontier:** the rankers are trained on candidates built around a cheap deterministic carrier, then applied to candidates built around the current best prediction (ranker_v1:217 protocol). There is no need for OOF frontier predictions per training well.
- Second stage (run_broad_hmm_posterior_v1.py): stage-1 scores are **cross-fitted inside the outer-train folds** (:158-171) to build posterior-relative stage-2 features.
- Other tabular generators read (all target-free):
  - pair_edge cache: tabular prediction of correction differences between nodes at gaps {1..48}, a tabular pairwise-delta model (build_pair_edge_cache.py:72-100).
  - state_rank and prefix_state caches: per node×shift metrics in windows 65-2049 plus within-node ranks.
  - affine/global curve hypothesis grids: intercept×slope, or end-shift×quadratic, with DCT residual features.
  - heatmap features (64×64 typewell-vs-horizontal residual images).
  - kNN analogue transfer of offset/slope across wells (run_analogue_transfer_v1.py).
  - hardness router: predicts carrier error and picks the blend α from a percentile step, 0.5 above the 80th percentile else 0.1 (carrier_hardness_router_v1_confirmation.py:42-45).
- **Pseudo-cut self-supervision:**
  - Move the cut earlier into the known prefix (windows 256-1280) to get labelled examples (build_pseudo_pf_cache.py, build_pseudo_raw_pf_cache_v1.py).
  - Synthesise ranker negatives as truth ± {.5,1,1.5}×(real candidate deltas), so the errors have realistic shapes (pseudo_cut_features.py:141-169).
  - Use the PF's error on recent known windows as well-level calibration features (pseudo_pf_features.py).
- Protocol (every run_* and build_accepted_frontier_v3..v8):
  - Develop on folds 0-1. Freeze a recipe only if pooled gain ≥0.05 and no dev fold is worse by >0.05.
  - Confirm once on folds 2-4 (accept if pooled improves and ≥2 of 3 folds improve).
  - Each frontier version adds a small shrunken step, for example v5→v6 +1.0 broad + 0.75 segment, v7 +0.35 top-8, v8 +0.2 GR top-1.
  - Closed-form α sweep: sse(α) = sse0 + 2α·cross + α²·norm (affine_ranker:107-113).
  - fixed_prediction_pool_v2.py: SLSQP simplex weights over ~25 recipe maps with L2 toward frontier_v7.

##### Transferable to ROGII-2 (ranked)
1. **Candidate-trace re-ranker with "nudge-surface" and "cloud-support" features.** For each traced curve, re-score it after small vertical shifts/tilts, and count how many alternative traces agree with it. These directly target identity swaps at crossings (a swapped trace improves when nudged toward the other curve) and spurious fragments (low cloud support).
2. **Raw + within-image rank + robust-relative triplet** for every per-candidate feature. This makes a ranker portable across images with different contrast or colour (helps colourless images).
3. **Directional-utility labels with a shrunken step** (α≈.2-.35) instead of hard replacement. When a linker proposes an alternative path, blend toward it only as much as the utility model supports.
4. **Greedy-diverse top-k** (an RMSE threshold between picks) when merging pools, so that one curve's duplicates do not crowd out the others. This keeps distinct curves for recall.
5. **Integrate the NN's own probability or transition field along each candidate** (mean/min/q10/early/late/slope) as router features. Convert transitions to clipped log-ratios vs an empirical dy-per-gap prior.
6. **Self-reference emission:** blend the global appearance model with the appearance learned from the curve's own confident segments (pf.py prefix_weight). Estimate per-image σ from those segments.
7. **Pseudo-cut / synthetic negatives:** perturb ground-truth curves with real error-shaped deltas (from actual decoder errors) to train a scorer without extra labelling.
8. Broad bank from sweeping emission mixtures × smoothness penalties through the existing Viterbi. A hardness router that picks the correction strength by predicted difficulty percentile.
9. Crossfit discipline: train downstream linkers and rankers on OOF upstream outputs. Add CPU/GPU parity tests.
Note for the RAM budget: the caches are stored per well as float16 npz and features are sliced by candidate name. Their ProcessPool uses workers=6 with OMP=1.

##### Corrections to the known context
- The final package (run_e272_pipeline.py) also uses a **RAFT provider** merged with PF83 into a **32-path pool** before the "E272" selector. It is not only the PF+LGBM cascade.
- Mode-preserving PF is a router candidate family, not the main decoder.
- Besides LGBM, the rankers include CatBoost YetiRankPairwise and LGBM regressors on log-risk, utility and gain. The "gated corrections" in tabular_5043 are fixed shrinkage steps frozen by the dev/confirm protocol, not learned gates.

LINES READ: 15369 of 15369 (all 77 files, every line)

#### Chunk 10

#### chunk10 notes — pavel ROGII-1 tabular_5043_src run_* / screen_* / features + track1_runtime/correspondence_viterbi
(base: package_src/repo/tabular_5043_src/, line refs = file:line)

##### Common experiment protocol (all run_*.py)
- 5 folds (seed 20260616). DEV = folds 0-1 only (grid search hundreds of variants); CONFIRM = folds 2-4 one-shot with frozen recipe ("*_confirmation.py"). Accept rule: pooled challenger<baseline AND improved on >=2/3 folds (e.g. run_clean_well_curve_v1_confirmation.py:482). Dev "passing" rule: pooled gain >=0.05 AND no fold worse by >0.05 (run_clean_lowdim_curve_v1.py:191-195).
- Every experiment is a *residual correction on a frozen "accepted" chain*: challenger = (1-a)*accepted + a*new_path, a in {0.05..1}. Typical accepted a = 0.1-0.3. Chains of accepted maps nest (accepted_development() in run_dense_classifier_v1.py:966-972 even back-solves the HMM component: hmm=(best-0.75*raw_pseudo)/0.25).
- Fast alpha sweep trick: SSE(a) = base_sse + 2a*<r,d> + a^2*|d|^2, d=path-baseline (run_local_gr_knn_v1.py:1344-1350; profile_topology, strict_ranker). Evaluates all alphas with 2 dot products.
- TRANSFER: use the same dev/confirm discipline + closed-form alpha sweep for any ROGII-2 post-processing knobs (linking thresholds, blend weights) — cheap and guards against overfitting a small val set.

##### Well-level low-dim carrier calibration (clean_*, lowdim, heatmap_tabular, lowrank_curve)
- Target = LSQ coefficients of truth-carrier on small basis: ramp·{1, x-.5, (x-.5)^2-1/12}, ramp=min(x/0.025,1) so correction=0 at anchor (run_clean_lowdim_curve_v1.py:25-29); or {x, 4x(1-x), x sin(pi x), x sin 2pi x, x sin 3pi x} (run_clean_well_curve_v2.py:518-522); or 4 knots (.25,.5,.75,1) interp from 0 (run_lowrank_curve_v1.py:1408,1502-1504); or CURVE_NODES resample with node0 forced 0.
- Targets clipped (+-96/192/384 or +-128). Per-well features (carrier descriptors + DCT(96) of robust-z typewell, run_clean_well_curve_v1.py:337-345). Models: Ridge(10..1e4), top-k |corr| feature selection, PLS(8-32), ExtraTrees, RF, LGBM huber, KNN, PCA+Ridge, RBF KernelRidge. Weights = row count (^0.5 or ^1).
- Accepted recipes: Ridge a=1000 curve, blend 0.25 (clean v1); top256-feature Ridge on 5-sin basis, 0.25 (v2); PLS32 degree-1, 0.25 (lowdim).
- TRANSFER: "predict a low-dim global correction of a baseline curve from per-image descriptors" — for ROGII-2, a per-curve global offset/scale correction (e.g. calibrating trace x-position vs. predicted) with anchor-zero basis; minor value.

##### Dense / lattice classifiers (dense_classifier, lattice_classifier, dense_regression, node_curve_regressor, profile_dense_regression)
- 49 or 129 nodes/well; label = nearest class in CLASS_SHIFTS = arange(-96,96,8) (25 classes) of truth-carrier (run_lattice_classifier_v1.py:932,950). CatBoost MultiClass GPU, depth 8, 900 it, class weights sqrt(N/count) normalised.
- Decoding of per-node class probs: mean / median / MAP with temperature (p^(1/T)), gaussian smoothing sigma 1-2 over nodes, node0 forced to 0, interp to rows (run_lattice_classifier_v1.py:976-990); or HMM posterior_mean/viterbi with penalty (run_dense_classifier_v1.py:1026-1036). Accepted: mean, T=1, sigma=2, blended 0.75 classifier/0.25 baseline (lattice conf. :1192-1198).
- node_curve_regressor: each node row = full 49-shift similarity curves of top-k channels flattened (state[:, :, idx]) -> LGBM huber regress the shift; clip & ramp(0.025) & smooth (run_node_curve_regressor_v1.py:2094-2097,2185-2191).
- TRANSFER (useful): per-row classification over discrete x-offset bins + soft decoding (expected value with temperature, then smoothing) is exactly a "column heatmap -> sub-pixel x" readout; use p-weighted mean + gaussian smoothing along y rather than argmax to reduce jitter; class weights sqrt(inverse freq).

##### Pair-edge graph solve (run_pair_edge_regression_v1.py)
- LGBM predicts delta between node pairs (edges), then weighted LS: design -1/+1, node0 anchored, weight sqrt(exp(-gap/18)/gap) (:31-41). Same graph LS integration known from core; edge weight form is the new constant.
- TRANSFER: integrate predicted local slopes dx/dy (or pairwise offsets) of a curve by anchored weighted LS — robust trace reconstruction across gaps/fragments (gap-decaying weights).

##### Ranking over candidate path pools (global_curve_ranker, hard_candidate, profile_candidate_ranker/regression, strict_ranker, nested_pseudo_typewell)
- relevance = 15 - floor(rank*16/n) (16 graded levels) (run_profile_candidate_ranker_v1.py:698-701); strict: 32 levels.
- Rank model LGBMRanker lambdarank + risk model LGBM L1 on log1p(rmse^2)-median; scores z-normalised, blend = mean (run_global_curve_ranker_v1.py:429-450,483-487).
- Aggregation of ranked candidates: top-k mean (1,2,4,8) or softmax over z-score with T (0.1-2) (:493-501).
- Candidate features: alignment errors, start/end/mean delta vs carrier, rate stats, *pool topology*: pairwise RMS distance among candidates -> nearest/3rd neighbour distance, mean distance, count within radius 3/8 (run_profile_candidate_ranker_v1.py:648-661); within-pool rank of each feature (:674) + robust z (strict_v2 :1390-1394).
- Hardness gate: Ridge predicts log carrier rmse from well features; apply correction only if predicted-hardness percentile >= q (0.8) (run_hard_candidate_ranker_v1.py:1022-1052). Rankers trained with weights difficulty or difficulty^2 (clipped 3-30).
- Oracle (best-in-pool) RMSE logged to measure headroom.
- TRANSFER: for ROGII-2 candidate trace hypotheses (multiple linkings / tracker variants) — LambdaMART over candidates with within-pool rank features + pool-consensus (density/neighbour distance) features; gate risky corrections by a predicted-difficulty percentile.

##### Pool topology / consensus selection (run_profile_topology_v1.py)
- Target-free: score each of 224 PF paths (7 profiles x 32) by -k-th neighbour distance, density within radius, cross-profile support (min distance to each other profile's paths), over full/late/tail windows (:1513-1558). Frozen: late-half neighbour7 top1, a=0.1 (conf :1711-1715).
- TRANSFER (good, cheap): select among multiple trace hypotheses the one with most *cross-method agreement* (min distance to other generators' outputs), especially in the hard tail region — a target-free medoid-style consensus.

##### Ensembling (fixed_broad_ensemble, fixed_prediction_pool_v2, nested_fixed_ensemble, global_path_blend)
- Simplex (nonneg, sum 1) weights minimising w'Gw, G = residual Gram accumulated per fold, fit on other 4 folds, applied to outer (run_fixed_broad_ensemble_v1.py:232-248, :273-286). Variants with affine bounds [-0.05,1.5] and ridge reg toward uniform (run_global_path_blend_v1.py:751-771: penalty*|w-1/n|^2).
- Gram-per-fold trick makes nested CV of ensemble weights O(1) per fold.

##### Misc
- run_local_gr_knn_v1.py: per-well kNN on visible prefix multiscale context features (smoothed GR+grad, rolling std, lagged values), robust-z (median/MAD), predict TVT as weighted neighbour targets, re-anchored at cut (:1273-1319). TRANSFER: self-similarity within the same image (use confidently-traced part of a curve as a template for continuing it).
- run_pseudo_cut_selector_v1.py: train ranker on *pseudo-cuts within the visible prefix* (self-supervised per-well), plus per-well Ridge on pseudo data (local_scores :1832-1837), combine z-scores; lower score=better, soft weights exp(-(s-min)/std/T).
- run_development.py: first baseline — LGBM/CatBoost per-row delta regression on sampled rows (384-512/well) + heavy gaussian smoothing sigma 17-1025 rows (smooth 513 accepted for pf_tabular_v2).
- run_nested_pseudo_typewell_ranker_v1.py: pseudo-typewell = use other wells (4 nearest by typewell descriptor + 4 nearest spatially, fully nested excluding outer and scored folds) as substitute reference logs, run PF (16 particles, 12 paths) to create extra candidates (:1718-1746,1758-1768).
- run_nested_segment_hmm_selector_v1.py: per-segment utility target = -<corr,res>/sqrt(|corr|^2 SSE) and optimal alpha clip(-<c,r>/|c|^2,0,1) (:1941-1958) for segment-wise gated corrections.

##### Shift-state rankers + decoders (state_ranker v1-v3, shift_lambdarank, recentered_state_pf, state_catboost, self_prefix_state)
- Per node (33-49 nodes/well) x K shift states (e.g. arange(-96,96,4)=49); LambdaRank (group = one node's K states, min_child 1200) scores states; z-normalised per node.
- decode() (run_state_ranker_v1.py:73-95): constant (global soft/argmax), per-node posterior mean softmax(T) + gaussian sigma over nodes, affine (exhaustive intercept x slope lines through score field, top-k mean :55-70), "hough" (smooth field along nodes then argmax), Viterbi with quadratic jump penalty; all x ramp min(x/0.025,1) so 0 at anchor.
- Accepted: posterior T=0.5 sigma=4, blend 0.1 (state_ranker_v2_confirmation.py:332,370-374); recentered fields rebuilt target-free around current accepted path, a=0.35 (recentered_state_pf_v1_confirmation.py:276,324-326). Bagging: 4 models each omitting outer + one inner fold, average z-scored fields (bagged_v2.py:1883-1905).
- Shortcut removal: drop shift/abs_shift/shift2/shift_position features so ranker can't learn a prior on the shift value (state_ranker_v2.py:220); v3 adds it back only as geometry x shift interactions (v3_geometry:447-457).
- Forward-backward posterior mean, transition -p((si-sj)/4)^2 + start prior (run_shift_lambdarank_v1.py:1361-1377; numba version with hard start at centre, run_target_free_gr_posterior_v1.py:820-845).
- self_prefix_state: per-image Ridge state ranker fit ONLY on that well's known prefix (run_self_prefix_state_v1.py:1213-1232).
- TRANSFER (high): per-y-node x K x-offset score field around current trace (recentered), decode by forward-backward posterior mean (T~0.5) + gaussian smoothing, apply as damped correction (a~0.35), iterate. Affine/Hough decoders = cheap global-offset fixes for a whole-trace shift.

##### Target-free emission lattices + exact HMMs (screen_second_order_hmm_v1, screen_local_correlation_dp, target_free_gr_posterior, correspondence_viterbi)
- emission_costs (screen_second_order_hmm_v1.py:1829-1859): shifts arange(-48,48,2); rolling windows 33..513 -> Pearson corr, affine-fit RMSE, calibrated MAE, smoothed corr; each turned into per-row RANK cost (0..1), averaged over widths, "combined"=mean; centred per row and multiplied by confidence = reliability(prefix corr, clip((c-.05)/.65)) x support(gaussian-smoothed finite mask) -> missing data/weak calibration flattens emissions automatically.
- correlation_lattice: O(N) rolling corr & affine residual from box filters of x,y,xy,x2,y2 (:1811-1819).
- first_order Viterbi start forced at centre; second_order (numba) state=(shift, velocity -3..3), cost accel_pen*dv^2 + vel_pen*v^2 (:1880-1919), a=0.3,v=0.03 = smooth-slope prior.
- Calibration slope clip [0.35,1.8], intercept [-100,100], noise=max(1.4826 MAD,6).
- local_correlation_dp: windows 129/513/2049; per-node cost minus min, / median before DP (:1212-1230).
- track1_runtime/correspondence_viterbi.py: unary = weighted channel mix of correspondence volume, coarse every 4th of 384 nodes, banded transitions |delta|<=8 states with penalty*delta^2, start at zero shift; gains 0.25-1 over accepted; gate +0.05 pooled & no fold worse 0.05 (:1595-1619,1676-1681).
- TRANSFER (high): box-filter rolling NCC + rank-normalised costs + reliability x support weighting = recipe for template/profile matching on colourless images; 2nd-order (velocity) HMM = right prior for smooth y-monotone curves (fewer jagged jumps/identity swaps); banded transitions keep RAM/time low.

##### Segment mosaics / candidate-switching DP (segment_candidate_ranker, screen_profile_local_mosaic, segment_hmm_selector)
- 8 segments; per segment rank 47 candidates with local features incl. neighbour segments offset -2..2 (run_segment_candidate_ranker_v1.py:406-429).
- Decode: per-segment top-k/softmax mosaic, or Viterbi over candidate identity with switch cost penalty*|path_i-path_j|/8 at boundary (:447-461; screen_profile_local_mosaic.py:1623-1638), then smooth (mosaic - median carrier) sigma 4-16 on 256 nodes. Frozen dp0.3_s4 a=0.25 (segment_candidate_ranker_v2 later marked INVALID, run_fixed_broad_ensemble_v1.py:304).
- segment_hmm_selector: per-segment targets utility -<c,r>/sqrt(|c|^2 SSE) and optimal shrinkage clip(-<c,r>/|c|^2,0,1); LGBM rank + utility(L2) + alpha(L1); action = selected correction x predicted alpha, smoothed sigma 32-128 (run_segment_hmm_selector_v1.py:804-864). transfer_hmm_selector_v2 adds gain_fraction target and hardness-weighted ranker (:1280-1328); frozen utility_top2 a=0.1.
- TRANSFER (high for crossings/fragments): stitch a curve from several candidate traces segment-by-segment with DP whose switch cost = candidate distance at the boundary = a fragment-linking solver; per-segment predicted trust (alpha) = clean gating.

##### Other refinement post-processors
- screen_tikhonov_refinement_v1.py:461-502: robust Gauss-Newton fit of correction to observed signal; data weight support*reliability/noise^2, robust weight min(1, 2.5 noise/|r|), regulariser prior*I + curvature*D2'D2 (sparse), node0 pinned (1e4), step clip +-3, total +-48, 12 iters, 257 nodes. TRANSFER: sub-pixel final polish of a trace against image intensity with 2nd-difference smoothness.
- screen_accepted_v3_postprocess.py:382-423: IRLS robust polynomial (deg1-5) projection, gaussian smoothing in U=tvt+z space, boundary continuity -clip(gap,cap)exp(-md/tau). u_postprocess gauss 256 in U-space re-anchored, blend 0.25 (accepted, run_u_postprocess_v1_confirmation.py:1588-1592).
- run_raw_affine_alignment_v1.py:1129-1151: 561 affine corrections scored on heatmaps with robust families (MAE, huber 1.5, trimmed, q75, worst-segment q75 of 8, likelihood q25). Worst-segment scores reject traces right globally but wrong locally (identity swap).
- run_raw_pf_posterior_v1.py:1666-1682: score candidate paths by mean / late-half / q25 log-prob under per-node classifier posterior + evidence + isolation.
- short_ncc_features.py:1051-1107: multi-scale (8,15,25) NCC of query vs reference windows, forward AND reversed; per node map, peak, margin to 2nd peak (outside +-w/2), softmax(x12) mean/std, entropy, width at peak-0.04. TRANSFER: peak/margin/entropy/width = good confidence features for any matching/linking step.
- run_q3d_tabular_v1.py:893-965: multiscale trajectory geometry (tangent, curvature, inclination/azimuth rate, tortuosity arc/chord-1, turn angle).
- screen_spatial_neighbors.py: kNN over other wells' (x,y,z)->U calibrated by prefix offset/affine. screen_typewell_groups_v1.py: hash rounded typewells to find wells sharing a reference, reuse their mean correction (TRANSFER: near-duplicate image/template detection -> reuse priors).
- pseudo-cut/pseudo-typewell: self-supervised windows in known prefix to train/calibrate per-well rankers at inference (run_pseudo_raw_pf_ranker_v1.py:360-365; frozen local_global_top1 a=0.1).
- Fixed-recipe ensembles: screen_strict_fixed_complements (equal means of up to 5 members), broad/segment-role/hmm complements = additive sums of already-cross-fitted directions with grid scales; target_free_gr_linear_stack: bounded (-0.25..0.5) ridge L-BFGS weights on 6 directions from fold Gram/cross.
- well_selector v1/v2: candidate table features (pool topology, GR corr/MAE at sigma 0-32, quarter-segment corr, best local shift +-64 and its gain) -> L1 regressor on log1p(rmse) centred per well + 10-level ranker.

##### Corrections / caveats
- Gains come from tiny damped blends (a 0.1-0.35) stacked ~10 deep; each validated by 0.05 gate on 2 dev folds then one-shot 3-fold confirmation. Three experiments later declared invalid (well_residual_curve_v1, current_local_correlation_v1, segment_candidate_ranker_v2), apparently leakage: e.g. well_residual_curve_v1 accepted_all() merges dev + confirmation accepted maps into training features/targets.
- Core PF/delta-net not here; carrier = load_bank(well).candidates[0] (deterministic PF bank, tabular_features.py:1280-1291).
- Per-well npz caches streamed -> RAM-light; CatBoost on GPU, LightGBM CPU.

LINES READ: 15275 of 15275 (all 115 files)

#### Chunk 11

#### chunk11 notes: pavel 29th ROGII-1, aug4_5.19 (track1_runtime + clean_k9 PF/transformer + validators)

Paths below are relative to `package_src/repo/` unless they are top-level scripts.

##### A. track1_runtime/: the correction cascade on a 384-node state grid
Shared pattern in every file: `state[384]` is the relative TVT path on a fixed 384-node resampling of the unknown suffix (`native_prediction` interpolates it back to rows). Each stage builds a "direction" (donor minus control), then grid-searches a scalar gain {0.1, 0.25, 0.5, 1}. The development gate is pooled gain >=0.05 ft and no fold worse than -0.05 ft, measured on folds 0,1 (e.g. ncc_correspondence_viterbi.py:336). Confirmation runs once on folds 2,3,4 after a sha256 freeze of code and inputs; acceptance needs pooled gain >0 and at least 2 of 3 folds improved (pair_cycle_ratio_medium_wls.py:255).
- **Transfer:** run every post-processing stage as "control + gain*innovation", tune on a dev split, and accept only after a frozen one-shot confirmation. This is cheap protection against overfitting a stack of small heuristics.

**Correspondence cost volume (the core 2-D trellis).** The trellis is nodes x shifts, with shifts -64..64 ft step 1 around a baseline path.
- *correspondence_volume_decoder.py:95-128*: 5 channels.
  - Channels 1-3: squared GR misfit between the horizontal GR and the typewell GR "rendered" at baseline+shift, Gaussian-smoothed along nodes with sigma 1/4/16.
  - Channel 4: proposal-distance prior, the minimum over 11 candidate paths.
  - Channel 5: lattice Gaussian prior from samples.
  - Each channel is z-scored over the shift axis and clipped to ±8 (line 89).
  - A 2-D dilated conv net decodes it (:145-167):
    - kernel (5,3), dilations 1..32 along nodes only;
    - a shift coordinate channel is appended;
    - softmax over shifts gives an expected shift.
  - Loss (:213-218) = 0.1·CE + MSE/16² + 0.05·(diff of error/8)².
- *ncc_correspondence_viterbi.py:92-108*: local NCC through Gaussian windows (mean/cov/var all via gaussian_filter1d), sigma 2..32, plus derivative-NCC. Fixed channel "families" average the channels.
- *Viterbi (:209-233)*:
  - coarse stride 4 nodes;
  - |Δshift| <= 8 per step, quadratic penalty p·Δ², p ∈ {0.005..0.32};
  - starts pinned at shift 0;
  - result interpolated back to 384 nodes, re-anchored to 0, multiplied by a gain.
- *prefix_calibrated_pair_viterbi.py:88-102,162-187*: self-calibrates the typewell→horizontal amplitude on the known prefix.
  - Robust affine fit: IRLS with Huber-style weights, 6 iterations, MAD scale.
  - Quantile mapping: 49 quantiles, typewell→horizontal.
  - Cost = -min((calibrated - obs)²/scale², 16), i.e. a truncated quadratic (robust).
- **Transfer (colourless images / crossings):**
  - Build a per-curve trellis of (row y) x (x offset around a prior trace).
  - Use local NCC / z-scored-over-offset costs at several window sizes.
  - Decode with banded Viterbi using a quadratic jump penalty and max-jump 8.
  - Truncating the cost at 16 stops gridlines or text from dominating.
  - Calibrate appearance (affine + quantile intensity map) on a confidently traced segment before extending into ambiguous regions. This is "prefix calibration" applied to the part of the curve already traced.

**Pairwise-edge coupling** (*pair_edge_coupled_viterbi.py:68-140*).
- The transition score adds pair_weight·(clipped interpolated log-prob of the pair net's Δ category at base_delta+Δ-correction). Clip 12; weights 0.01..3.
- `transition_log_likelihood` handles out-of-range values with -clip and is max-normalised.
- **Transfer:** add a learned "slope/Δx between rows i and i+k" distribution as a transition factor in our Viterbi, not just a smoothness penalty.

**Second-order DP** (*pair_constant_velocity_correspondence.py:66-117*, numba prange).
- State = (shift, velocity); velocity limit ±8.
- Penalties: acceleration² and slope²; pair score indexed by velocity.
- **Transfer:** a constant-velocity state lets a curve keep its slope through a crossing or gap. This is the classic fix for identity swaps at X-crossings: when two curves cross, matching curvature/velocity continuity picks the right branch.

**Forward-backward marginals** (*pair_posterior_marginal_decoder.py:86-147*).
- Banded log-sum-exp alpha/beta at temperature T ∈ {0.1..2}.
- Outputs the posterior-mean shift and per-node entropy.
- **Transfer:** use the posterior mean for sub-pixel x, and per-row entropy as a confidence / fragment-break signal.

**Loopy long-range factor graph by ICM** (*pair_long_range_factor_graph.py:53-176*).
- Pair factors between coarse nodes with gaps 8..96, averaged per node degree.
- 3 bidirectional sweeps, warm-started from the accepted path.
- **Transfer:** long-range consistency terms, e.g. curve continuity across a gap or legend, refined by ICM on top of the Viterbi output.

**Member-late reconstruction** (*pair_member_late_reconstruction.py:95-147*).
- Keep each of the 5 ensemble members separate through all 96 graph projections; aggregate the paths at the end.
- Aggregators: mean, median, central member (smallest RMS to the median), trimmed mean, exp(-d/(s·median d)) weights.
- **Transfer:** ensemble at the path level after decoding, not by averaging heatmaps before decoding. Averaging heatmaps blurs two branches into a phantom middle path at crossings.

**Cycle-ratio router** (*pair_cycle_ratio_medium_wls.py:76-137*).
- WLS over edges with design[right]=1, [left]=-1.
- Weights exp(-gap/tau)·gap^p; edges with gap 6..18 get weight 1, the rest get floor 0.04; ridge regularisation.
- Applied only to wells whose medium/short cycle-residual RMS ratio is at or above the train-fold q70.
- **Transfer:**
  - Use cycle inconsistency of pairwise Δ predictions, i.e. prediction minus the path's own differences, as a per-image reliability router.
  - Choose the graph-LS gap band per instance.

**Gain calibrators.** Files: pair_confidence_calibrator.py, nested_pair_gain_calibrator.py, pseudo_prefix_gain_calibrator.py.
- Target: a per-well oracle gain, the least-squares projection of the target onto the direction (:233-241), clipped.
- Features: path stats (endpoint, rms, total variation, low/detail rms), NCC chosen-minus-peak, peak margin, entropy, pair-score gain.
- Models: Ridge/RF/HGB; the nested version is fit on the 4 other folds.
- *pseudo_prefix (:72-162)*:
  - Inject synthetic errors (ramp/bow/sine, ±16 ft) into the known prefix.
  - Run the same Viterbi and measure recovery gain, cosine and residual ratio.
  - Use these as features for how much to trust the correction on this well.
- **Transfer:** self-supervised confidence for our tracer. Perturb a confidently traced segment (shift or bend it), re-trace, and measure recovery; use that to decide the blend weight or whether to keep low-confidence fragments.

**Other donors.**
- *pair_spatial_neighbor_residual.py*: kNN residual curves; robust-standardised features (IQR, 0.25·std floor); k 3..80.
- *pair_accepted_path_crossfit_ensemble.py*: ridge on ancestor paths/innovations using native-row sufficient statistics (:87-110).
- *pair_unopened_innovation_stack.py*: sums the innovations of combinations of up to 4 donors. Freeze asserts the chosen 4 (long-range, accepted-path crossfit, spatial, constant-velocity) at gain 1.
- *pair_alternative_correspondence_innovation.py*: alternative-likelihood direction at gain 0.25.

##### B. clean_k9_model + pf_nn_trans: production K9 blend
- *build_candidate.py*:
  - Runs 4 providers as subprocesses with 1 BLAS thread each; worker count capped at 6.
  - Final = anchor + (members - anchor) @ fixed weights (:300-302).
  - Asserts all-data refit, no fold averaging, TF32 off.
- *particle.py*: PF per well, 64 particles.
  - State: position u = tvt + z, plus rate with momentum 0.999.
  - Noise schedules scale with progress² (×1.25-1.5 at the end).
  - GR likelihood sigma = clip(prefix residual std, 10, 60) × 3. Expected GR blends typewell and known-prefix GR at weight 0.25→0.15.
  - NN signal factor: -0.5·f·((tvt-nn)/σ)², capped at 100.
  - Rate pull and position pull toward the NN path.
  - Endpoint/bend mode offsets (progress, 4p(1-p)).
  - **Correction / unusual:** the prior_correction term *adds* +0.5·pc·r² (:485-496). It is a repulsion away from the mean prior curve (bias removal), not attraction.
  - Resampling (systematic, ESS<0.5N) mixes uniform mass with a mode-balanced weight: each mode gets equal mass and particles are weighted within their mode (:520-548). This keeps all modes alive.
  - Path evidence = Σ log mean-likelihood. Runs are pooled by softmax(evidence/T), T = 5-20.
  - Output is shrunk toward the anchor: hold_weight 0.15.
  - Own xorshift RNG; deterministic.
- *probability_model.py*: a small transformer (3 conv branches → 96 tokens; 3 layers, 64-d).
  - Predicts categorical endpoint offset (-96..96 step 8) and bend (-64..64 step 8) of the residual vs the pure-PF base.
  - Targets: Gaussian soft labels, σ = 8.
  - Loss = soft CE + 0.5·expected-value MSE.
  - Data augmentation: pseudo-cuts at 256/512/1024/1536 rows earlier (probability_data.py:26,314-319); official cuts weighted ×2.
  - Roles: 15 models (exclude 1 fold, or a pair of folds) for clean nested OOF.
- *probability_pf.py*:
  - Take the top-16 joint (endpoint × bend) modes; shift each by half the NN-pure projection.
  - Run the PF per mode in 3 variants (medium / strong / locked).
  - Select by softmax of mean evidence at T = 0.005 times the mode prior (export_pf_nn_trans_members.py:90-171).
- **Transfer (recall / identity):**
  - Predict a coarse categorical "global shape" (offset + bend) of each curve relative to a base trace.
  - Seed one tracker per top-K mode.
  - Choose the winner by evidence × prior.
  - Mode-balanced resampling helps when two candidate curves compete: neither branch dies early.

##### C. ensemble_model/transformer
- *gr_alignment_pretrain.py*: alignment matcher.
  - Pretext task: windows of 128-2048 rows. Candidates = true path + offset·pos^power (offsets ±48 step 8, power jitter ±0.2). Classify the true one with soft CE (σ = 6).
  - Architecture:
    - shared conv encoder (GLU residual, stride 4) on [standardised signal, gradient, observed mask];
    - L2-normalised tokens;
    - cross-attention plus shifted cosine ±2;
    - summary statistics include attention diagonal mass, entropy, expected displacement.
  - Augmentation: gain/bias/noise and random mask gaps (seed prob 0.003, width 9).
  - *gr_candidate_alignment_pretrain.py*: the same matcher fine-tuned on real candidate fans (base + slope·pos), with targets exp(-MSE/2σ²).
  - **Transfer:** a "verify a candidate trace against the image" scorer trained with synthetic wrong traces (offset/warp fans). Use it to rerank our candidate curves and to break crossing ambiguities.
- *transformer_curve.py*: a 6-layer, 192-d encoder predicting the direct q-curve.
  - Candidate similarity: tanh(Δgr/0.625) between each token and every reference candidate, masked by observed.
  - Random Fourier xy features; zero-init output head.
  - Optional heads: integrated (cumsum) / hybrid output; polynomial global head; length-gated adapters.
  - Augmentation menu (:698-1086):
    - Fourier dropout / band removal / spectral noise;
    - gain/bias/low-frequency drift on the signal;
    - span masking;
    - monotone time-warp via cumsum(exp(noise));
    - mixup, SUMix, cutmix;
    - synthetic targets (endpoint + bend) re-rendering GR from the typewell (:589-663).
  - Loss: MSE plus optional gradient/curvature terms; R-drop; EMA/SWA.
  - **Transfer:**
    - Monotone warp plus band-drop augmentation for colourless/scanned curves.
    - Render synthetic curves from a known template to multiply training data.
    - Gradient-loss weighting to fight jaggedness.
- *inference.py:38-138*: ranker decode.
  - Options: logit smoothing over tokens, temperature, hard vs mean.
  - Shrink toward the base by (1-normalised entropy)^power and by the observed fraction (/0.8). Correction gate.
  - **Transfer:** entropy-gated shrinkage of a correction toward a safe base.
- *export_transformer_members.py (clean)*: two members.
  - "mixed": base + 0.5·(token-slope expectation + global slope)·progress at T = 0.5.
  - "hard": argmax token slope.
- *raft export_members.py*: 3 extra members from mode logits. rank-2 mode, softmax(T=8) average, pointwise q25 across modes.
  - **Note:** the second-ranked mode and a lower quantile are kept as ensemble members for diversity.

##### D. Top-level validators / prep (aug4_5.19 root)
- Parity checks: replay of the frozen graph (fine stack → Savitzky-Golay 257 → spatial stack → SG257 → endpoint sparse → SG257; max delta 1e-3); route1/route2/tabular/track1 stage parity at exact zero tolerance; test_final_cpu_target pins NUMBA_CPU_NAME and single threads.
- verify_package: scans for forbidden tokens (private geology surfaces).
- replace_unstable_pf_candidates: swaps 8 nondeterministic "synthetic_context" PF candidates for their summary_tcn donors.
- prepare_tabular_fit_assets: nested outer = (fold+1)%5.
- **Transfer (Kaggle hygiene):**
  - Numeric replay check of the offline pipeline against a stored OOF before pushing.
  - Deterministic flags.
  - Subprocess per provider plus `del` / `empty_cache` to cap peak RAM; this fits our RAM issue.

##### Corrections / caveats to the known context
- The final production blend (build_candidate) is a fixed-weight linear blend of 9-ish member paths from 4 providers. The track1 cascade feeds it via separate stacks.
- Each cascade stage applies small gains (often 0.25). Gains are far from 1; most corrections were applied deliberately weak.
- The PF "prior_correction" is a repulsion term (sign +). Do not copy it as attraction.
- Cost normalisation is z-score over the shift axis per node, not a global softmax. This matters when porting the Viterbi.

LINES READ: 14019 of 14019 (46 files, all read fully; the two __init__.py files are 1 docstring line each).
