# TECHNIQUES MASTER (proven techniques vs our pipeline)

One row per technique. **After each experiment, update only the `Status` column** (and add rows for anything new).
Status codes: `USED Ex` (in the current pipeline), `TRIED Ex: result` (tested, outcome), `NOT YET`.
Current pipeline (2026-12-05) = E11/E12 train notebooks (`build_donor.py` on `build_e7.py`) + E3 final decoder + E9 colour_rows + LightGBM filter (B).

Sources (abbreviations):
- **ECG-doc** = `Resources/ECG_digitization_for_ROGII2.md`; ECG writeups in `Experiments/Experiment 11 .../Resources/writeups/` (1st, 2nd, 3rd, 13th, 14th) + E11/E12 donor code.
- **R1-cat** = `ROGII1_techniques_catalog.md`; **R1-sum** = `ROGII1_writeups_summary.md`; **R1-deep** = `ROGII1_deep_dive_for_ROGII2.md` (plan section (c) + passes).
- Our results: `Write-up/FINDINGS.md`, `README.md`.

Effort: L < 1 day, M 1–3 days, H > 3 days. GPU = Kaggle 2×T4 hours for one proof run.

## A. Model / architecture

| # | Technique | Source | Proof (numbers) | Stage | Effort | GPU | Status |
|---|---|---|---|---|---|---|---|
| A1 | Pretrained large encoder (ConvNeXtV2-T, HRNet-W48, EffNetV2) | ECG 3rd/14th/1st; R1 26th | 14th ResNet→HRNet-W48 +2.7 dB; 3rd ConvNeXtV2 > HRNet > EffV2; R1 26th RMSE 7.5→5.1 | train | – | – | USED E4b/E7 (EffV2-S), E11 (ConvNeXtV2-T), E12 (HRNet-W48) |
| A2 | CoordConv decoder (x,y channels in every block) | ECG 2nd/3rd/13th/14th | part of all top ECG; no isolated ablation. **ECG-specific**: ECG pages have a fixed layout; our 512 crops make coords crop-relative | train | – | – | USED E11/E12 (check that it does not hurt on crops) |
| A3 | RGB skip + PixelShuffle + fusion head, GroupNorm, decoder dropout 0.1 | ECG 14th | +0.24 dB (with fusion head) | train | – | – | USED E12 only |
| A4 | Wide decoder ([320×4] instead of [256..32]) | ECG 5th (ablation) | +0.50 dB | train | L | 10–12 h | NOT YET |
| A5 | Stride-1 fine branch (VGG19 stride-1 features) / encoder stride 4→1 | ECG 5th | +0.29 dB | train | M | 10–12 h | NOT YET (E12 RGB skip is a partial version) |
| A6 | DCNv2 in decoder | ECG 5th | +0.18 dB | train | M | 10–12 h | NOT YET |
| A7 | 2.5D cross-row fusion ("series" model) | ECG 2nd | series > whole +0.3–0.5 dB. **ECG-specific** (4 fixed leads) | train | H | – | NOT YET (low transfer) |
| A8 | Muon optimizer | ECG 7th | "Muon ≫ others" (no number) | train | L | 10–12 h | NOT YET |
| A9 | Stacked / re-fed U-Net (belief plane as input, k=3 refeeds) | R1 26th | part of 26th recipe | train | M | 10–12 h | NOT YET |

## B. Labels / loss / representation

| # | Technique | Source | Proof | Stage | Effort | GPU | Status |
|---|---|---|---|---|---|---|---|
| B1 | Thin 1-px GT line (not the thick mask) | ECG 2nd/3rd/8th/14th | 8th: sharp 1-px > blurred; 3rd: Gaussian soft labels did not help | train | – | – | USED E6-S5 (+0.006), E7, E11, E12. E8 ceiling thin 0.851 vs mask 0.811 |
| B2 | BCE pos_weight 10–20 | ECG 2nd (20), 3rd/13th/14th (10) | standard | train | – | – | USED E11/E12 (10) |
| B3 | 2-px sub-pixel soft label (weight split by fractional x) | ECG 2nd, 21st | part of 2nd (no isolated number) | train | L | 10–12 h | NOT YET |
| B4 | Per-row softmax over x + Gaussian target (CoordLoss / column JSD) as extra head | ECG 8th, 5th; R1 1st/8th/26th | 8th **+1.0 dB** (found twice); 5th JSD 22.90 > CE 22.88 > BCE 22.72. Assumes one curve per row: use inside per-curve bands only | train | M–H | 10–12 h | NOT YET |
| B5 | Train longer to "overfit" for thin, confident lines; select by Dice/CV, not loss | ECG 3rd | stated key to thin lines | train | L | 0 (more epochs) | NOT YET (E11 selects best.pth by val **loss**) |
| B6 | Dice + BCE | ECG 3rd (commented out) | not used by donor | train | L | – | NOT YET (low priority) |
| B7 | Hard-example / crossing weighted loss | R1-deep pavel | – | train | L | – | TRIED E6-S6: −0.006 DEV (noise) |
| B8 | Direction / slope / crossing head | R1 2nd AnchorCNN; R1-deep B2 | R1 2nd core | train+decode | H | 12 h | TRIED E8 (C2 ceiling): +0.003 only, rejected |

## C. Data / augmentation / sampling

| # | Technique | Source | Proof | Stage | Effort | GPU | Status |
|---|---|---|---|---|---|---|---|
| C1 | Fresh wells every epoch | R1 top lessons | E1 +0.05 with mode weighting + zone crops | train | – | – | USED E1→E12 |
| C2 | Test-mode-weighted sampling (binary/palette) + zone-centred crops | ours (R1-inspired) | E1 ep43 0.4838 vs 0.4323 | train | – | – | USED |
| C3 | Heavy photometric/degradation aug (Perlin dirt, dropout, blur, JPEG, noise, gray, HSV, shadow, small elastic) | ECG 3rd/14th | robustness on noisy private (no isolated number) | train | – | – | USED E11 (albumentations), E12 (ECGAugmentation). TRIED E6-S7 photometric: +0.003/+0.015 (noise) |
| C4 | Horizontal flip aug (with label) | ECG 13th | **+0.6 dB** (biggest gain in 13th) | train | – | – | USED E11 (h+v flip), E12 (h flip) |
| C5 | Image-type-specific degradation profiles (B/W, palette render of colour pages, binarisation jitter) | ECG 14th; R1 1st "a·GR+b"; R1-deep #3 | 14th segment-aware; R1-deep rank #3 (cheap) | train | L | 10–12 h | IN PROGRESS E13 render (stats of test '1'/'P' vs renderings of colour crops); E12 segment-aware off |
| C6 | Parallel decoy strokes | R1 8th (p 0.25) | R1 8th part of 6.6→5.06 | train | – | – | TRIED E6-S1: +0.010/+0.025, used E7; **OFF in E11/E12** |
| C7 | Train on all data incl. val wells / unused b12 (~355 wells never used) | ECG 14th | +0.1 dB (100/0 split) | train | L | 0 extra | NOT YET |
| C8 | Larger training crops / full-width tiles (match inference tile 1024+64) with grad checkpointing | ECG 14th, 5th, 3rd | 14th resolution **+2.9 dB**; 5th input 512→1024 **+0.67**. Our analogue = context, not output resolution | train | M | 12 h | TRIED E6-S4 (512×256 tall): +0.001 (noise); 512² used E11/E12; 1024+ NOT YET |
| C9 | Hard-well oversampling | R1 | – | train | – | – | TRIED E6-S2: −0.016 DEV, rejected |
| C10 | Row blanking (gap simulation) | ours | – | train | – | – | TRIED E6-S3: −0.005 (noise), rejected |
| C11 | Synthetic page renderer (y-monotone curves, forced crossings, same-colour pairs, decoys, binary renders); keep ~50 % synthetic in training | ECG 9th, 1st (blank pages); R1 2nd/4th/5th/8th/26th | ECG 9th **+1.0 dB**; ECG 8th only +0.17 for 2 GPU-days; R1 8th 6.6→5.06 (50 % mix); R1 4th −1.5 ft | train | H | 12–24 h | NOT YET (`scratchpad synth.py` draft only) |
| C12 | Blank synthetic tracks (stop hallucination) | ECG 1st | part of 1st | train | L | with C11 | NOT YET |

## D. Training recipe

| # | Technique | Source | Proof | Stage | Effort | GPU | Status |
|---|---|---|---|---|---|---|---|
| D1 | AMP fp16 on T4 | ECG 14th; ours | E1 1.6× speed | train | – | – | USED |
| D2 | EMA of weights (0.995–0.999) | ECG 13th, 14th; R1 2nd/26th | in all those recipes | train | L | 0 | USED E12 only; **NOT in E11** |
| D3 | Grad clip 1.0 | ECG 14th | – | train | – | – | USED E12; E6-S8 (zero-init + clip) +0.011 CONF (noise) |
| D4 | Checkpoint selection by competition metric on val wells (not val loss) | ECG 3rd (Dice + CV), 14th (SNR) | stated | train/infer | L | ~1 h (score saved epochs) | NOT YET (E11 best.pth by val loss; E12 last/EMA) |
| D5 | Seeds × folds averaging | R1 26th (7 seeds, 0.2–0.6 ft), R1 9th (−0.15) | R1 8th: same-pipeline seeds corr 0.992 (useless) | train | L | ×N runs | NOT YET |

## E. Inference / TTA / ensembling

| # | Technique | Source | Proof | Stage | Effort | GPU | Status |
|---|---|---|---|---|---|---|---|
| E1 | hflip TTA (prob mean) | ECG 2nd/13th/14th | 14th +0.27 dB; 8th +0.28 | infer | – | – | USED E4→E12 |
| E2 | 4-flip TTA (h, v, hv) | ECG 3rd; 9th +0.15–0.2 | +0.15–0.2 dB | infer | L | ×2 test time | TRIED E5 (prob TTA flip/binary/mask on E6 maps): no reliable gain. Retest on E11/E12 maps only if cheap |
| E3 | Gamma / crop-resize TTA | ECG 1st | TTA total +0.07 | infer | L | ×3 test time | NOT YET |
| E4 | Multi-model ensemble (different backbones) at prob level (2nd) or decoded level (3rd: ConvNeXtV2 0.5/0.3 + HRNet 0.2) | ECG 1st (10 models), 2nd (6), 3rd | 1st/2nd/3rd all ensemble; 3rd: signal-level > prob-level. R1-deep: average probs, decode once, but beware phantom middle at crossings | infer | L–M | ~3 h per extra model on test | NOT YET (E7, E11, E12 maps exist/will exist) |
| E5 | Weighted median instead of mean across models | ECG 4th | **+0.3 dB** (22.69 vs 22.37) | infer | L | 0 (on saved maps) | NOT YET |
| E6 | y-phase / tile-offset TTA (shift tile grid, average) | R1 2nd (MD-phase TTA); R1-deep B8 | part of 2nd | infer | L | ×2 test time | NOT YET (also removes tile seams) |
| E7 | Entropy-weighted TTA views | R1 9th | 6.33→5.86 | infer | L | with E2/E6 | NOT YET |
| E8 | Save val + test prob maps | ours | enables all CPU re-decoding | infer | – | – | USED E4b→ |

## F. Decoding / post-processing

| # | Technique | Source | Proof | Stage | Effort | GPU | Status |
|---|---|---|---|---|---|---|---|
| F1 | Segment tracking + Hungarian linking + banded Viterbi gap bridging (E3) | R1 DP family | E3 0.5597→0.5945; E5 tuned +0.08–0.09 | decode | – | 0 | USED (E5 final: MIN_TRACK 1200, ACCEPT 12, DX_BASE 90) |
| F2 | colour_rows + LightGBM curve filter trained on our own maps | teammate | LB 0.6463→**0.6942**; filter must be retrained per map set | post | – | 0 | USED E9 B. **Must be retrained on E11/E12 maps** |
| F3 | Per-curve full-length banded Viterbi with (x, slope) state, seeded, sequential suppression, mode readout | R1-deep #1 (monim `dp_rate_ens`, 2287, 34th) | R1 38th prior 9.24→7.165; 23rd: Viterbi post-proc alone gains little | decode | M | 0 | NOT YET as a full tracer (E3 Viterbi only bridges gaps). E8 geometric tracer stand-in 0.485 (weak) |
| F4 | Momentum multi-hypothesis tracer + path suppression (recall candidates) | R1-deep #1b (daxiongshu) | template only | decode | M | 0 | NOT YET |
| F5 | Sub-pixel readout (parabolic / top-k expectation) | ECG 3rd, 8th (+0.28 vs argmax) | +0.28 dB. Low value: ±3 px shifts are free in Curve-PQ | decode | L | 0 | NOT YET (low priority) |
| F6 | Low-confidence → NaN → interpolate (never default fill) | ECG 27th (+1.3 dB with despike), 8th (+0.13) | +0.13–1.3 dB. Our analogue = gap bridging | decode | – | 0 | USED in spirit (E3 FILL bridging; straight bridges cost ~0 in EDA) |
| F7 | Per-window / per-well selector between decoders | R1 8th window oracle | E5 window oracle 0.679 | post | M | 0 | **USED E10 sel_win m0.05 on E9-B: LB 0.6942 → 0.7221** (local +0.014, DEV +0.018, CONF +0.010) |
| F8 | Per-well adaptive threshold | ours | – | post | L | 0 | TRIED E10 `-adapt`: kernel hung at 58/90 (Pool deadlock), no result |
| F9 | Recolour B/W inputs / canonical style before model | ECG 97th | +1.0 CV on B/W types | infer | L | test-time | NOT YET |
| F10 | Conditioned per-curve tracer (image + guide/target channel + "others" channel or 3-class target/non-target) | ECG 7th, 9th, 24th; R1 26th hint channel | 7th: what made overlapping leads work; 9th synthetic+3-class | train+decode | H | 12–24 h | NOT YET. E8 C1 undecided (needs a learned tracer). Targets >8-curve windows (0.45–0.59) |
| F11 | Refiner trained on fabricated errors (breaks, swaps at crossings, deletions) | R1 7th (5.30→5.21), 26th | needs fabricated mistakes or it copies input | train+decode | H | 12 h | NOT YET |

## G. Validation / process

| # | Technique | Source | Proof | Status |
|---|---|---|---|---|
| G1 | DEV/CONFIRM split, two seeds before believing a screen | ours, R1 29th | E6 seed noise 0.016 | USED |
| G2 | Paired well-bootstrap gate P(gain) ≥ 0.9; leave-largest-out | R1 14th, 2nd | – | NOT YET |
| G3 | Tiered CV report (crossing / dense / binary) | R1 17th | – | NOT YET |

## Top 10 not-yet-used, ranked by expected gain per GPU hour (2026-12-05)

| Rank | Row | Why | GPU |
|---|---|---|---|
| 1 | F2 retrain + E4/E5 | Retrain the filter on E11/E12 maps (E9 proved a filter only works on its own maps), then ensemble E7/E11/E12 maps (mean vs median, prob vs decoded). All on saved maps | 0 (CPU) once test maps exist |
| 2 | D4 + B5 | Pick the E11/E12 checkpoint by Curve-PQ on the 90 val wells, not val loss; 3rd place trained past min loss for thin lines | ~1 h |
| 3 | D2 | Add EMA 0.999 to E11 (free, in 13th/14th/R1 recipes) | 0 extra |
| 4 | C7 | Train on all wells incl. the ~355 untouched b12 wells (14th: +0.1 dB with full data) | 0 extra |
| 5 | C6 | Turn the S1 decoy back on in E11/E12 (it was the only screen positive on both seeds) | 0 extra |
| 6 | E6 (+E7) | y-phase tile-offset TTA (also fixes seams); entropy weights | ~1.5 h test |
| 7 | C5 + F9 | Mode-specific profiles (binary/palette render of colour crops), B/W recolour | 10–12 h |
| 8 | C8 | Train on 1024 crops with grad checkpointing (14th: resolution +2.9 dB; 5th: +0.67) | 12 h |
| 9 | B4 / B3 | Per-row softmax / 2-px sub-pixel head (8th +1.0 dB). ECG has one curve per column: needs per-curve bands for us | 12 h |
| 10 | F10 / C11 | Conditioned tracer + synthetic pages (7th/9th; R1 most-cited lever). Highest ceiling for dense windows, highest cost | 24 h+ |

ECG-specific, low transfer: A2 coords on crops, A7 series model, Einthoven/lead fusion, FFT resampling, 500 Hz GT, rectification stages, output-width upsampling (+4.1 dB in 8th comes from sample count; our τ = 4 px makes sub-pixel gains small, F5).

## H. Source-level re-check for the E19 tracer (2026-12-07)
Three read-in-full audits of the original write-ups and code (ECG 2nd/3rd/5th/6th/8th/13th/14th; ECG 1st/4th/7th/9th/12th/24th/26th/27th; ROGII-1 0001-0027). Rule: A = cheap + strong evidence + low risk → main run; B = expensive → separate A/B run (A100), compared on DEV/CONFIRM; C = weak → drop or "guess".

| Class | Item | Evidence (file:line, number) | E19 status |
|---|---|---|---|
| A | Grad clip norm 1.0 (unscale under AMP) | ECG 5th final_*.yaml:144, 14th config_predictor.yaml:42, 6th engine.py:69; no ablation number | ADDED E19 `[E19-clip]` |
| A | Adaptive sigma by slope, k 0.4 | 5th ABLATION_STUDY.md:95-106 (+0.07), codecs.py:64-79 | ADDED E19 `[E19-asig]` |
| A | Guide corruption at measured error rates, not more, not on all crops | 5th ABLATION 177-190 (matched σ +0.06, p=1.0 or larger σ worse); R1 7th 0007:28-40 (copy failure 3.20 vs 9.34) | USED (guide-stats v1, 10 % blank) |
| A | Soft CE, σ 2 | 5th ABLATION 109-118 (JSD 22.90 ≈ CE 22.88 > BCE 22.72), 79-92 (σ 1.5-2.5 flat) | USED |
| A (infer) | Checkpoint by Curve-PQ, not val loss | 5th yaml:128-143, 14th, 2nd, 6th by metric; 3rd 3_...md:76; R1 4th 0004:454 | PLAN step 1 (EMA saved every 5 epochs) |
| A (infer) | Sub-pixel readout sweep (argmax / parabolic / top-k) | 8th 8_...md:192 (+0.28); 3rd postprocess.py:21-35 | PLAN step 1 |
| A (infer) | Low-confidence rows → NaN → interpolate (instead of a presence head) | 8th 8_...md:193 (+0.13); no top solution trained a presence head | PLAN step 1 |
| A (infer) | Flip TTA | 6th +0.16, 14th +0.27, 8th +0.28 | PLAN step 1 |
| A (infer) | Coherent path decode (DP) | R1 13th 0013:57 (-0.36); R1 2nd "Viterbi worse" is RMSE-specific | PLAN step 1, measure |
| B | Wider decoder (stride-1 channels) | 5th ABLATION 134-148 ([128..32] → [320×4] +0.50); ours [256,128,64,32] | measure memory first |
| B | Stem stride 4 → 2 | 5th ABLATION 151-162 (+0.21) | – |
| B | Guide from real first-pass outputs / re-feed | ECG 7th digi_5ch.py (real model probabilities), 24th (+0.2 val / +0.4 LB, mixed), R1 26th k=3 | PLAN step 5 two-pass |
| B (guess) | Thick / soft guide vs 1-px | no direct A/B anywhere | – |
| B (guess) | 2× input upsampling | ECG gains come from oversampling a native print; untested for native-res curves | – |
| B (guess) | lr scaling for batch 28 | 5th sqrt rule; ours 24k steps vs 5th 70k | – |
| B | Seed ensemble (equal weights) | R1 26th +0.2-0.6, 8th corr 0.992 → 0 | PLAN step 8 |
| B | Synthetic rendered data | R1 8th 50 % mix (fold gains 0.16-0.49), 4th, 13th; no generator; off-PLAN | needs user OK |
| C | DCNv2, VGG19 branch, stride-1 encoder, JSD, σ 1.5, presence head, 9th 3-class / gate, blank crops, 4th height attention, decoy / EMA / flip rates, "overfit longer" | no number, noise-level, or ECG/RMSE-specific | dropped / guess |
