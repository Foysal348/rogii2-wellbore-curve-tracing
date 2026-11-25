# ROGII-2 official baseline — `rogii-baseline-unet-2gpu-local.ipynb`

Source: 16 cells (code + markdown). The saved notebook has **no outputs**, so all numbers below are what the authors state in the markdown: about 1 h end-to-end on Kaggle 2×T4 (data prep about 3 min, training about 7 min, prediction about 30 min), **public LB ≈ 0.42**. No local validation score is printed.

## 1. Data loading
- Files used: `train_images_bNN/<id>.tif` (RGBA scan, converted to RGB), `train_masks_bNN/<id>.png` (binary: 1 = pixel of an *annotated* curve), `train_curves_bNN.csv` (`id, curves, zone`; curves are polylines `[[x,y],...]`, `null` = gap), `test_images_01/02`, `sample_submission.csv`, `metric.py`.
- `find(name)` walks `/kaggle/input` (or `$ROGII_INPUT`) up to depth 3.
- `Image.MAX_IMAGE_PIXELS=None`. Whole images are loaded into RAM as uint8 HxWx3.
- **Only batch b01 is used for training** (`TRAIN_WELLS=500` random wells). **Batch b12 is used for validation** (`VAL_WELLS=60`, sampled; its csv has the same format as the hidden solution).
- The notebook itself warns that the masks mark only the curves the annotators traced. Many real curves are left out, so in training they count as **negatives** (label noise).

## 2. Crop sampling (`crops_of`)
- 64 crops of 256×256 per well, with a deterministic RNG seeded by crc32(id).
- 46 "positive" crops are centred on a random mask pixel, with a random offset in [32, 224) so that the curve pixel is not always in the centre.
- 18 random crops are taken uniformly in x, and in y between the min and max annotated rows (the annotated depth range).
- Padding is white (255). Result: 32,000 crops held in RAM. `curve pixels` share is printed.
- Done in a 4-process `Pool`, which is forked *before* CUDA starts.

## 3. Model
- A plain custom **U-Net with 1.56 M parameters**. Channels are (16, 32, 64, 128, 192), so 4 down-samplings. Each block is a double conv3×3 + BN + ReLU. Down-sampling is maxpool, up-sampling is bilinear interpolation plus concatenation. Output is 1 channel of logits. Input is normalised as `(x-0.5)/0.5`.
- No pretrained encoder, no colour or instance output: a **single binary "curve pixel" map**.
- Mixed precision (bf16 if supported, else fp16 + GradScaler). `nn.DataParallel` over all GPUs, with a fallback to 1 GPU.

## 4. Loss
- `BCEWithLogits(pos_weight=4) + soft Dice` (per-sample Dice, averaged).

## 5. Training schedule
- AdamW, lr 2e-3, wd 1e-4. OneCycleLR (pct_start 0.15), **14 epochs**, batch 64, which is about 500 steps per epoch.
- Augmentation: horizontal flip and vertical flip (each p=0.5, applied per batch), brightness scaling ×[0.85, 1.15]. Nothing else: no colour jitter, scale, blur/JPEG, grid synthesis or dash simulation.
- No validation during training, no EMA, no checkpoint selection. Weights are saved to `unet.pt`, or loaded from `$WEIGHTS`.

## 6. Inference tiling (`predict`)
- Tiles of 1024 px plus a 32-px overlap on each side (an input of 1088×1088, padded white), batched 4 at a time. Only the central 1024×1024 is written back, so it is a hard crop with no blending.
- sigmoid ×255 → uint8 probability map for the whole well. One thread per GPU; the probability map is saved to `/tmp/prob/*.npy`.
- CPU post-processing runs in the worker pool and is pipelined in chunks, so the GPUs work on chunk k+1 while the CPUs finish chunk k.
- No TTA. The evaluation `zone` is **not** used at inference: the whole image is traced.

## 7. Skeletonization and curve linking (`curves_from_mask`) — in detail
Constants: `THRESHOLD=0.15`, `MIN_LINK=20`, `MIN_TRACK=100`, `MAX_CURVES=300` (the metric's cap), `GAP_MAX=1500` rows, `COL_MAX=110` (RGB distance).

1. **Binarise** the map at prob ≥ 0.15, then run `skimage.morphology.skeletonize`, which gives one-pixel-wide skeleton pixels (ys, xs). If there are fewer than 20 skeleton pixels, the result is empty.
2. **Build the 8-neighbour graph** with a vectorised method: the linear key is `y*W+x`, and `searchsorted` is used to find neighbours at (0,+1), (+1,−1), (+1,0), (+1,+1). From this it gets the degree of every pixel.
3. **Connected components** (scipy csgraph) of the whole skeleton give `comp`, with `size` = pixel count per component.
4. **Chains**: remove every edge that touches a pixel of degree ≥ 3 (a junction). The connected components of the remaining edges are the "chains", i.e. the skeleton cut at junctions.
5. For each chain: skip it if it has fewer than 3 px, if its first pixel is a junction, or if its parent component has fewer than 20 px. Otherwise simplify it with Douglas-Peucker (`approximate_polygon`, tol 1 px) and append it to `parts[component]`. **All chains of one connected component become one curve**, even when the component is several crossing curves merged at junctions. Chain points are kept in *raster (key) order*, not walked along the path.
6. **Linking components vertically** (to fix breaks such as dashes and gaps):
   - For each component, take its top pixel (first in raster order) and bottom pixel (last), plus the **mean RGB of the original image under its skeleton pixels**.
   - Candidates for successor j of component i: top_j lies between bottom_i − 15 and bottom_i + 1500 rows. Gap = max(top_j − bottom_i, 0), dx = |x_top_j − x_bot_i|, colour distance cd = ‖rgb_j − rgb_i‖.
   - Accept the pair if `dx ≤ 12 + 0.06·gap` and `cd ≤ 110`. Cost = `dx + 0.05·gap + 0.3·cd`.
   - **Greedy matching**: sort by cost and accept a link if i has no successor yet, j has no predecessor yet, and they are not already in the same union-find set (so no cycles).
7. **Tracks** are the union-find groups. Drop tracks with fewer than 100 skeleton pixels in total, keep the 300 largest, and write each one as its parts joined by `None` (a gap, so the metric does not join across it). Coordinates are rounded to ints.

## 8. Local score
- `metric.score(val, sub_val, "id")` on 60 b12 wells (Curve-PQ, 1600-row windows), with `Usage="Public"`. The value is not stored in the notebook. Only public LB ≈ 0.42 is quoted.

## 9. Runtime / GPU
- 2×T4 via DataParallel (train) and per-GPU threads (inference). 4 CPU workers. Total about 1 h, of which prediction is about 30 min for all test wells, so there is plenty of headroom in a Kaggle limit (presumably 9–12 h — check AGENTS.md).
- Submission: csv written inside a zip (about 3.5× smaller), integer coordinates.

## 10. Weak points / what to improve (ranked by expected impact on Curve-PQ)
1. **No instance separation: merging at crossings.** A connected skeleton component equals one curve, so two curves that cross or touch become one prediction. This hits the metric's main loss (merging) directly. Fix: split at junctions and re-pair branches by direction, colour and line style (good continuation across the junction). Better still, predict instance-aware outputs: per-curve embeddings, colour/style classes, or direction/affinity fields (e.g. a "y→x continuation" field). Alternatively, trace each curve as a monotone path (DP/Viterbi per curve over a cost map, as in ROGII-1).
2. **Linking is greedy and local.** It uses only endpoint dx, gap and *mean* colour. There is no direction/slope extrapolation, no line-style (dashed/dotted) feature, no global optimisation (Hungarian/min-cost flow per window), and no track awareness. The fixed constants (12 px + 0.06·gap, 1500 rows) are untuned. Dashed and dotted curves will fragment, and same-colour neighbours will be confused.
3. **Class-agnostic binary target trained on partial labels.** Unannotated real curves count as background, which teaches the network to suppress real curves (inconsistently). At inference they are detected anyway, and inside the zone they may count as spurious. Ideas: mask the loss outside annotated tracks/zones, use pseudo-labels, and learn "which curves annotators trace".
4. **The zone is ignored at inference.** Gridlines, text and curves outside the zone all produce tracks. The 300-curve cap and spurious counts inside the zone suffer. A zone/track predictor or heuristic (track borders are visible grid frames) would help.
5. **Little training data and context**: only b01 (500 wells), 256-px crops, 14 epochs, no pretrained encoder and weak augmentation. Use all batches, larger crops (dashes need context), a pretrained encoder (smp ResNet/EfficientNet/ConvNeXt), colour/scan-noise augmentation and synthetic curve rendering.
6. **Hard-crop tiling without blending, and no TTA**: there are seams at tile borders, and those breaks cause fragmentation. Use overlap with Gaussian blending and flip TTA.
7. **Threshold + skeletonize are fragile**: spurs, small loops and gaps at faint dots. Use hysteresis thresholds, centreline/heatmap regression instead of a mask, and spur pruning.
8. **Point ordering**: chain points stay in raster order, which is fine for y-monotone curves but wrong for horizontal or retrograde parts. DP simplification on misordered points can create zig-zags. Walk the chain graph instead.
9. **Fragments under 50 px are dropped by the metric**, while MIN_TRACK=100 counts skeleton pixels per track. Tune this against the metric, and also split very long tracks that wrongly merge.
10. **CV**: 60 b12 wells is noisy, and there is no per-component diagnostic. Build a local metric harness that separates merge errors, split errors, missed curves and spurious curves.


## Verified run output (Kaggle, 2026-11-19)
- Local validation (b12) Curve-PQ: **0.4323**; public LB about 0.42.
- Outputs in `baseline_output/` (log, unet.pt, submission.csv.zip 251 MB).
