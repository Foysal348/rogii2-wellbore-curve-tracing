# Methods inventory: everything proven or proposed in our research, and what we did with it

Date: 2026-12-04. Best so far: **E9 B (colour_rows + filter retrained on our maps), LB 0.6942**. E7 full run LB 0.6463.

Source abbreviations:
- **DD** = `Resources/ROGII1_deep_dive_for_ROGII2.md`
- **ECGs** = `Resources/ECG_digitization_for_ROGII2.md`; **ECG n** = `Resources/ECG_digitization_writeups/<n>_*.md` (place n)
- **BEN n** = `Resources/Benetech_writeups/<n>_*.md`
- **CR** = `Write-up/ROGII2_consolidated_research.html`; **P95** = `Write-up/PATH_TO_095.md`; **NB** = `Resources/ROGII1_public_notebooks/NOTEBOOKS.md`
- **TM** = the teammate repo (`Resources/teammate_repo`, as ported in E9)

`:L` is a line number in that file. Section names are given where a single line would mislead.

Status values:
- **USED** (in E#, with result);
- **TESTED-REJECTED** (E#, with result);
- **PARTIAL** (partly done, a stand-in, or running now);
- **NOT USED**.

Applicability: H/M/L. Cost: GPU h or CPU h on Kaggle (estimates).

## 1. Inventory

| # | Method | Source | Category | Claimed gain in source | Status in our work | Applicability to ROGII-2 | Est. cost |
|---|---|---|---|---|---|---|---|
| 1 | fp16 instead of emulated bf16 on T4 | own profiling (E1 README) | infra | 1.6× faster epochs | USED E1 (all later runs) | H: T4 has no bf16 | 0 |
| 2 | Crops in memmap A/B slots, prefetch next epoch | E1 README | infra | stops OOM | USED E1 → E7 | H: RAM limit | 0 |
| 3 | Fresh wells every epoch | ROGII-1 1st/2nd/24th (DD) | data | diversity | USED E1 | H | 0 |
| 4 | Image-mode-weighted well sampling (test has 37 % binary/palette) | EDA (E1 README) | data | match test mix | USED E1 | H | 0 |
| 5 | Crops centred inside the annotated zone | E1 README | data | cleaner labels | USED E1 | H | 0 |
| 6 | Checkpoint every epoch | E1 lesson | infra | crash safety | USED E1, E7 | H | 0 |
| 7 | Tune the host skeleton + greedy-linking parameters | host baseline | decoder | – | USED E2: +0.015 (0.4953 → 0.5106) | M: superseded by E3/CR | 8 CPU h |
| 8 | Banded per-curve Viterbi / Hungarian linking with slope continuity | DD B1 (:201), ROGII-1 14/23/34 | decoder | core of ROGII-1 top 5 | USED E3: 0.5597 → 0.5945 | H (now second to colour_rows) | 4 CPU h |
| 9 | Viterbi re-trace of gaps through the map | DD B1 | decoder | – | USED E3 (switching it off costs −0.018) | H | 0 |
| 10 | Colour distance in the link cost | own (E3) | decoder | – | USED E3 (switching it off costs −0.023) | H | 0 |
| 11 | Spurious control: MIN_TRACK 1200, ACCEPT 12, DX_BASE 90 | E5 #15 (DD plan) | decoder | – | USED E5: +0.076 DEV / +0.093 CONF | H | 2 CPU h |
| 12 | Robust capped / Cauchy emission | DD B1, ROGII-1 3rd/21st (DD :188) | decoder | ROGII-1 robustness | TESTED-REJECTED E5 #9: +0.0003 | L: emissions are not our bottleneck | – |
| 13 | Stiffer slope prior (LAM, W_SLOPE, W_SMAG) | DD B1 / κ ladder (Pavel) | decoder | – | TESTED-REJECTED E5 #10: −0.0006 to −0.014 | L | – |
| 14 | Two-witness link/fill | CR §12 (23rd) | decoder | – | TESTED-REJECTED E5 #11: −0.003 to −0.019 | L | – |
| 15 | Temperature / n_eff emission scaling | NB (n_eff), DD 21st (:188) | decoder | fixes overconfident FB | TESTED-REJECTED E5 #13: ≈0 | L | – |
| 16 | Ink / stroke-width terms in the cost | own (E5 #14) | decoder | – | TESTED-REJECTED E5 #14: p10 −0.028 | L | – |
| 17 | Relative-probability / length filters (REL_PMIN/REL_LEN) | E5 | post | – | TESTED-REJECTED E5: ≤ +0.005 | L | – |
| 18 | Horizontal flip TTA (probability mean) | ECG 2/3/6/9/14 (+0.15–0.3 dB), ECG 8 :183 (+0.28 dB) | TTA | +0.15–0.6 dB | USED E4 → E7 (E5 measured flip vs no flip +0.004 / 0.000) | M: kept, ~neutral | 0.5 GPU h test |
| 19 | Binary-view TTA (Otsu) | CR §12, DD | TTA | – | TESTED-REJECTED E5 #12: DEV +0.010 / CONF −0.011 | L | – |
| 20 | Mask-TTA (blanked row bands) | DD 23rd (:881) | TTA | ROGII-1 23rd | PARTIAL E5 #12: tested with positive weights only, rejected; the 23rd's −0.05 weight was never tried | M | 1 CPU h on saved views |
| 21 | Entropy-weighted / geometric vs arithmetic TTA fusion | DD Pavel (likelihood fusion) | TTA | – | NOT USED | M: the E6 S0a views exist on Kaggle | 1 CPU h |
| 22 | Four-flip TTA (h, v, hv) | ECG 3, ECG 9 :389 (+0.15–0.2 dB) | TTA | +0.15–0.2 dB | NOT USED | M: a vertical flip changes x(y) monotonicity only by order; cheap to check | 1 GPU h |
| 23 | Pretrained encoder U-Net (EffNetV2-S) | DD B4, ROGII-1 1st/26th | model | ROGII-1 large | USED E4 → E7 | H | – |
| 24 | Binary / palette / grayscale augmentation | EDA, ECG 14 (segment-aware aug) | aug | – | USED E4 → E7 | H | – |
| 25 | Parallel decoy curve augmentation | DD 23rd cycle distractor, P95 | aug | – | USED E6 S1 (+0.010 DEV / +0.025 CONF, S1b CONF +0.012), E7 | H | – |
| 26 | Thin 1-px GT target | ECGs, ECG 8 :170, ECG 27 :550, ECG 3 | target | "thinner lines consistently better" | USED E6 S5 (+0.006 / +0.004), E7; E8 ceiling thin 0.851 vs mask 0.811 | H | – |
| 27 | Photometric augmentation + robust median/MAD input normalisation | DD 23rd, ECG 14 | aug | – | USED E6 S7 (CONF +0.015), E7 | H | – |
| 28 | Hard-well oversampling | DD 23rd (hard-image oversampling) | data | – | TESTED-REJECTED E6 S2: −0.016 DEV, median −0.032 | L | – |
| 29 | Row-band blanking augmentation (labels kept) | DD 23rd | aug | – | TESTED-REJECTED E6 S3: flat (the GT leaves those gaps null) | L | – |
| 30 | Tall crops 512×256 | own / ECG context | data | – | TESTED-REJECTED E6 S4: median −0.018 | L | – |
| 31 | Crossing-weighted BCE | own / DD hard-example CE | loss | – | TESTED-REJECTED E6 S6: median −0.018 | L | – |
| 32 | Zero-init head + gradient clipping | DD Pavel zero-init adapter (:909), BEN 2 grad clip | train | stability | TESTED-REJECTED E6 S8: −0.001 / +0.011, not adopted | L | – |
| 33 | glibc mallopt / malloc_trim / persistent DP threads / worker recycling | own (E7) | infra | stops the RAM leak | USED E7 | H | 0 |
| 34 | DDP one process per GPU + DataLoader persistent_workers | ECG 2/3/7/14 code (E7 README) | infra | proven route | NOT USED (fallback only) | M: needed only if the RAM leak returns | 3 dev h |
| 35 | DEV / CONFIRM split + noise floor from a second seed | own, CR §6 | validation | stops selection bias | USED E5 → E10 | H | 0 |
| 36 | Save probability maps from every run | E2 lesson | infra | saved 4 CPU h each time | USED E4 → E9 | H | 0 |
| 37 | Representation ceiling tests (GT mask, thin GT, slope+cut) | P95 §3 T0–T1 | analysis | – | USED E8: mask 0.811, thin 0.851, slope+cut +0.003 | H | 3 CPU h |
| 38 | Direction / crossing head (C2) | P95 C2, DD B2 | model | – | TESTED-REJECTED E8 T1 (ceiling +0.003 over mask, −0.037 vs thin) | L | – |
| 39 | Geometric per-curve tracer (hand prior, forward DP) | DD tatamikenn dp_expected_level (:480) | decoder | – | TESTED-REJECTED E8 T2 as a stand-in: 0.485 (0.67 even on 1-curve windows) | L as hand-set; see #40 | – |
| 40 | **Learned conditioned tracer** (guide channel + "others" channel, rollout per curve) (C1) | P95 C1, ECG 7 :39 (5-channel target/others input), ECG 24 :124 (guide σ15) | model | ECG 7: robust on overlapping leads; ECG 24: +0.4 | PARTIAL: only the geometric stand-in was run (E8), so C1 is undecided | H: dense >8-curve windows are stuck at 0.45–0.59 | 15–25 GPU h |
| 41 | colour_rows candidate generator (splits touching curves by ink) | TM `src/colour_rows.py` | decoder | teammate LB 0.647 | USED E9 A0: 0.689 vs our decoder 0.646 | H | 1 CPU h |
| 42 | LightGBM curve filter (26 curve features), keep threshold 0.15 | TM `work/crows_filter.py` | post | spurious 2.55 → 0.88 | USED E9 A1: 0.741 local | H | – |
| 43 | Filter retrained on our maps (cross-fit DEV ↔ CONF, then on all 90) | E9 B | post | – | USED E9 B: 0.732 local, **LB 0.6942 (best)** | H | 1 CPU h |
| 44 | Filtering our own decoder chains | E9 C1/C2 | post | – | TESTED-REJECTED E9: 0.645–0.649 | L | – |
| 45 | Union of decoder and colour_rows candidates + filter | E9 D, P95 (candidate pool + ranker) | post | – | TESTED-REJECTED E9 D: 0.681 (duplicates flood the filter) | M: would need dedup/NMS first (#77) | – |
| 46 | colour_rows knob sweep + per-config filter + match-oracle ceiling + miss-cause analysis | E10 sources | post | – | PARTIAL E10 (sweep kernels built and pushed, no README or results yet) | H | 3–6 CPU h |
| 47 | Window oracle over decoder variants | E5 #16 | analysis | – | USED E5: oracle 0.679 vs 0.605 best single | H: shows selector headroom | – |
| 48 | **Per-window selector between candidate outputs** (label-free features) | NB k256 selector / disagreement gate, CR §11 | post | ROGII-1 public notebooks | NOT USED | H: oracle headroom +0.07 (E5); FIN vs CR vs A1/B differ by window | 3 CPU h |
| 49 | Bimodality / disagreement flag to fall back to another candidate | NB, CR §11 | post | – | NOT USED | M | 1 CPU h |
| 50 | Self-calibrated emission (per-well quantile scaling of p) | NB (ahmad), CR §11 | decoder | – | NOT USED | M: colour_rows takes a fixed 0.4 threshold; a per-well threshold may help | 1 CPU h |
| 51 | **Per-well adaptive mask threshold** | ECG 51 :635 (thr tuned), CR §11 z-score | post | – | NOT USED (E10 sweeps global thresholds only) | H: binary/palette wells differ | 1 CPU h |
| 52 | **Filter trained on many more held-out wells** (more of b12 never trained on) | E9 lesson (B < A1 from a small train set) | post | – | NOT USED | H: CPU only, B was limited by 90 wells | 4–6 CPU h |
| 53 | More filter features (map statistics, neighbours, colour, crossings) | TM curve_feats, P95 ranker | post | – | NOT USED | H | 2 CPU h |
| 54 | **Checkpoint averaging (SWA) / EMA of weights** | ECG 5 :64 (EMA .999), ECG 13 :94, ECG 14 :314, ECG 26 :249 (SWA top-3), BEN 2 :313 | train | standard; ECG 26 used SWA | NOT USED (E7 keeps every epoch checkpoint) | H: SWA of E7 epochs 20–26 needs no retraining | 1 GPU h inference |
| 55 | **Seed / model ensemble in probability space** (mean or median) | ECG 4 :87 (median +0.32 dB over the best single), ECG 8 :184 (+0.18), ECG 21 :34 (10 seeds), BEN 6 (4 seeds), DD B9 | ensemble | +0.2–0.6 dB | NOT USED | H: seed noise ±0.016 means a 2–3 model average should be worth about that | 8–10 GPU h per extra model |
| 56 | Ensemble of diverse pipelines, aligned before averaging | ECG 8 :283 (+0.6 dB), ECG 7 :71 | ensemble | +0.6 dB | NOT USED | M: curves are sets, so averaging needs matching; use #48 instead | – |
| 57 | **Higher input resolution / upsampled width** | ECG 8 :162 (+4.1 dB), ECG 14 :376 (+3 dB), ECG 5 :144, ECG 21 :32 (1×2 best), ECGs | resolution | the largest single ECG gains | NOT USED (256 crops at native scale) | H: >8-curve windows have curves a few px apart; thin GT gained most there | 10–15 GPU h |
| 58 | Stride-1 / wide decoder head, PixelShuffle, RGB skip to head | ECG 14 :240–244 (+0.24 dB), ECG 5 :143, ECGs (+0.29 / +0.5) | model | +0.2–0.5 dB | NOT USED | M | 8 GPU h |
| 59 | **Stronger encoder** (HRNet-W48, ConvNeXt-L, dual encoder with VGG19 fine branch) | ECG 14 :368 (+2.7 dB), ECG 11 :452 (+0.6), ECG 5 :157 | model | +0.6–2.7 dB | NOT USED (EffNetV2-S only) | H | 12–20 GPU h |
| 60 | Gradient / activation checkpointing for big inputs | ECG 8 :171, ECG 14 :317, ECG 2 | infra | halves memory | NOT USED | H as an enabler for #57/#59 | 0 |
| 61 | GroupNorm or frozen BatchNorm for batch-1 training | ECG 14 :246, ECG 8 :252 | train | stability | NOT USED | M | – |
| 62 | CoordConv (x, y channels in the decoder) | ECG 13 :48, ECG 14 :240, ECG 51 :617, ECG 21 :73 | model | part of several top pipelines | NOT USED | L: page position carries little meaning in a log | – |
| 63 | **Per-row softmax CoordLoss / column-wise JSD** (Gaussian target, separate head) | ECG 8 :53–65 (+1.0 dB), ECG 5 :142 (JSD > CE >> BCE), ECGs | loss | +1.0 dB | NOT USED | M: needs a per-curve representation (band refiner #66 or tracer #40); x-precision matters little at τ = 4 | in #66 |
| 64 | Top-k soft-argmax / parabolic subpixel read-out | ECG 8 :193 (+0.28 dB), ECG 27 :398, ECG 3 | read-out | +0.28 dB | NOT USED | L: τ = 4 px forgives sub-pixel error | 0.5 CPU h |
| 65 | NaN + interpolation instead of baseline fill for low-confidence rows | ECG 27 :401 (+1.3 dB with #64), ECG 8 :34, ECG 51 :637 | post | +1.3 dB | NOT USED | M: GT keeps null gaps (E6 S3 check), so only short gaps should be filled; E3 already re-traces gaps ≤ 600 rows | 1 CPU h |
| 66 | Per-curve band refiner (per-row x softmax in a ±32 px band) | DD plan #8 (:338), ROGII-1 18th/1st | refine | ROGII-1 tail errors | NOT USED | M: helps only the τ tail | 6 GPU h |
| 67 | **Stage-2 refiner trained on fabricated errors** (breaks, shifts, swaps, deletions) | DD B6 (:274), ROGII-1 7th/29th/20th, ECG 27 :499 (+0.4–0.6 dB), ECG 13 :67 (1D ResUNet) | refine | +0.4–0.6 dB | NOT USED | H: aims at identity and swap errors | 15 GPU h |
| 68 | Hint channel: found curves rendered as Gaussians, fed to stage 2 | DD Pavel (:871, :1045), ECG 24 :124 (guide σ15) | refine | – | NOT USED | H: lets stage 2 find curves stage 1 missed (missed is still 1.3–1.6 per well) | in #67 |
| 69 | Cross-row / cross-curve attention refiner | ECG 24 :120 (+0.4 dB) | refine | +0.4 dB | NOT USED | M | 10 GPU h |
| 70 | 1D RAFT iterative refiner / CosineTrajectoryRefiner (GRU snapping to the ridge) | DD :187 (20th), :564/:794 (14th), P95 rev 3 | refine | 7.55 → 5.94 RMSE (ROGII-1) | NOT USED | M | 8 GPU h |
| 71 | Shifted-path rank loss / shift-contrastive loss (hard negatives next to the true path) | P95 rev 3, DD Pavel | loss | – | NOT USED | M: aims at near-parallel confusion | 6 GPU h |
| 72 | Differentiable banded forward-backward CRF over U-Net logits | DD :114 (BandedJointPathDecoder), P95 rev 3 | model | – | NOT USED | M | 12 GPU h |
| 73 | AnchorCNN P(Δx \| x, y) direction head + DP | DD B2 (:216, :480), plan #6 | model | ROGII-1 2nd | NOT USED (E8 says slope information adds +0.003 at the ceiling) | L | – |
| 74 | Heatmap / SDF output representation | DD B3, ROGII-1 4th (:179) | target | ROGII-1 4th | NOT USED | M: thin GT already showed the target matters (+0.04 ceiling) | 8 GPU h |
| 75 | 3-class output (background / target / other curves) or instance embedding | ECG 9 :356, ECGs | target | – | NOT USED | H for identity in dense windows; see #40 | 12 GPU h |
| 76 | y-clustering mask from the segmentation head to fix label swaps | ECG 8 :70 | post | – | NOT USED | L: colour_rows already groups by ink | – |
| 77 | Greedy-diverse top-k / NMS over candidate curves | DD Pavel, DD momentum PF + NMS | post | – | NOT USED | M: prerequisite for unioning candidate sets (#45) | 2 CPU h |
| 78 | Segment-mosaic DP stitching of the best candidate segments | DD Pavel chunks, P95 | post | – | NOT USED | M | 4 CPU h |
| 79 | Guide-tube re-decode around found curves | DD Pavel | decoder | – | NOT USED | M | 2 CPU h |
| 80 | Skip-gap factors / corridor transitions | DD Pavel | decoder | – | NOT USED | L | – |
| 81 | PCA shape prior on curve segments | DD Pavel | decoder | – | NOT USED | L | – |
| 82 | Likelihood-ratio calibration of emissions | DD Pavel | decoder | – | NOT USED | L (emission tricks gave ≈0 in E5) | – |
| 83 | Mode-preserving particle filter / momentum particle sampler | DD :318, Pavel | decoder | – | NOT USED | L: exact DP dominates on a pixel grid (DD :318) | – |
| 84 | Message passing between curves | DD Pavel | decoder | – | NOT USED | L | – |
| 85 | Cycle-ratio router (route hard wells to another pipeline) | DD Pavel | post | – | NOT USED | M; overlaps #48 | – |
| 86 | Label-free QC: nudge probe | DD Pavel | validation | – | NOT USED | M: a test-time gate | 1 CPU h |
| 87 | Pseudo-cut self-calibration | DD Pavel, DD :579 | validation | – | NOT USED | L | – |
| 88 | False-shift gate | DD Pavel | post | – | NOT USED | L | – |
| 89 | Closed-form α sweep for blending | DD Pavel | ensemble | – | NOT USED | M once there are 2+ maps | 0.5 CPU h |
| 90 | **Synthetic log-page generator, pretrain then fine-tune with 50 % synthetic** | DD B5 (:257, :335), ECG 9 :367 (+1.0 dB), ECG 8 :125 (+0.17), ECG 24, ECG 26 | data | +0.17 to +1.0 dB | NOT USED | H but costly: no ROGII top solution had an image renderer (DD :712) | 20 dev h + 15 GPU h |
| 91 | Synthetic data harder than real in geometry, matched to real noise statistics | DD :138, :1320, :1363 | data | – | NOT USED | M (with #90) | – |
| 92 | Blank-template / empty-page synthetic channel | ECG 5 :158, ECG 1 | data | – | NOT USED | L: there is no fixed page template in ROGII-2 | – |
| 93 | **Mode-specific handling: recolour or grid-line removal for B/W and palette pages** | ECG 97 :803 (+0.8 / +1.2 on B/W types), ECG 27 :338 (+0.3), ECGs recolour B/W (+0.5 CV) | preproc | +0.5–1.2 dB on B/W types | NOT USED | H: 37 % of test is binary/palette | 3 CPU h for a check |
| 94 | Image-type classifier + type-specific fine-tune / router | ECG 9 :382 (+0.2 dB), ECG 26 :282 (+0.2), ECGs type router | model | +0.2 dB | NOT USED | M | 4 GPU h |
| 95 | Dual-path preprocessing with a quality gate (pick the better of raw / enhanced) | ECG 27 :323 (+0.3 dB) | preproc | +0.3 dB | NOT USED | M | 2 GPU h at test |
| 96 | Moiré / illumination / CLAHE preprocessing per source | ECG 97 :810 (+2.1 on screen photos), ECG 51 :596 | preproc | type-specific | NOT USED | L: few phone photos in ROGII-2 | – |
| 97 | OOD detector that switches ensemble members (ArcFace embedding distance) | ECG 7 :73 (22.54 → 22.80), ECGs | ensemble | +0.26 dB | NOT USED | L–M: needs 2+ diverse models | – |
| 98 | Train the final model on 100 % of the data | ECG 14 :369 (+0.11), ECG 13 :95, BEN 6 (+0.01) | train | +0.1 dB | NOT USED (E7 keeps 30 b11 wells out and never trains on b12) | H for the final model: free once the recipe is fixed | 10 GPU h (the full run) |
| 99 | Longer training (more epochs, constant LR then decay) | ECG 6 :95 (100 → 150 ep +0.07), ECG 7 :43, DD :94 (WSD) | train | – | PARTIAL: E7 = 26 epochs (budget bound) | M | 10 GPU h |
| 100 | Progressive resolution schedule | ECG 7 :63 | train | – | NOT USED | M (with #57) | – |
| 101 | Muon optimizer | ECG 7 :79, ECGs | train | "significantly outperformed" | NOT USED | M: cheap to swap in | 2 GPU h screen |
| 102 | GLS multi-task loss weighting | ECG 5 :61 | loss | – | NOT USED | L | – |
| 103 | SNR / metric-shaped loss through a differentiable read-out | ECG 4 :119, ECG 11 :448 (+1.6 dB), ECG 9 :358, ECG 13 :77, ECG 26 :266 | loss | +1.6 dB | NOT USED | M: Curve-PQ is not differentiable; a soft-argmax x(y) loss per curve is possible only with a per-curve head | – |
| 104 | Smoothness / gradient loss on the extracted path | ECG 24 :180 | loss | – | NOT USED | L | – |
| 105 | Masked pretraining (FCMAE) on unlabelled pages | ECG 4 :100 | pretrain | faster convergence | NOT USED | M: we have test and train TIFFs | 10 GPU h |
| 106 | Iterative pseudo-labelling / self-training | ECG 5 :69, ECG 12 :519, BEN 1 :62, BEN 2 :251, BEN 6 :548 | data | – | NOT USED | M–H: pseudo-label high-confidence filtered curves on more wells | 10 GPU h |
| 107 | Label noise handling (discussion 760111) | ROGII2_discussions | data | – | NOT USED (E6 S3 found GT nulls even where ink continues) | M: GT gaps cap recall | – |
| 108 | Domain-randomised geometric aug (elastic, grid, optical distortion) | ECG 12, ECG 15 :586, ECG 5 :62 | aug | – | NOT USED | L–M: scans are flat; light grid distortion only | 2 GPU h screen |
| 109 | Coarse dropout / thin occluders (pen marks) | ECG 7 :43, ECG 15 :621, BEN 6 (PixelDropout +0.01) | aug | +0.01 | NOT USED | L–M | – |
| 110 | Noise added to the geometry stage outputs during training (imperfect-upstream aug) | ECG 5 :162, ECG 8 :172, ECG 12 :576 | aug | key aug in ECG 5 | NOT USED | M: the analogue is training the refiner on real stage-1 errors (#67) | – |
| 111 | Resampling-method ensemble | ECG 13 :136 | post | – | NOT USED | L: no resampling in ROGII-2 | – |
| 112 | Physics redundancy (Einthoven, II strip fusion) | ECG 8 :197, ECG 14 :335 | post | +0.05 dB | NOT USED | L: logs have no such constraint | – |
| 113 | Savitzky–Golay / top-hat sharpening of the output | ECG 8 :196, ECG 27 :470 | post | +0.04 dB | NOT USED | L: τ = 4 | – |
| 114 | Edge-artifact trimming at crop and tile borders | ECG 8 :195, ECG 15 :480 | post | +0.05 dB | NOT USED | M: check tile seams in the 1,024-row tiling | 1 CPU h |
| 115 | Large-window soft read-out (±100 px around argmax) | ECG 21 :33 | read-out | – | NOT USED | L | – |
| 116 | Rule-based tick/label association + longest increasing sequence | BEN 7 :719, BEN 13 | post | – | NOT USED | L: no axes to read | – |
| 117 | Per-chart-type specialist fine-tunes after one general model | BEN 1 :102, BEN 5 :485 | train | +0.03 public | NOT USED | M (= #94) | – |
| 118 | Detection head for a hard sub-task instead of one end-to-end model | BEN 1 :159 (scatter 0.13 → 0.30), BEN 4/5/6 | model | large on hard types | NOT USED | M: a dense-window specialist (crossing / identity) is the analogue | – |
| 119 | Count-head consistency fix (predict N, trim or pad candidates) | BEN 6 :563 (+0.05) | post | +0.05 | NOT USED | M: a per-window curve-count head could gate the filter's keep threshold | 6 GPU h |
| 120 | Synthetic data built from error analysis ("add the failing pattern, retrain") | BEN 5 :476 (0.74 → 0.82), BEN 4 :402 | process | +0.08 | NOT USED | M | – |
| 121 | Oversampling the scarce real data in the mix (×8–16) | BEN 2 :256 | data | – | NOT USED | L | – |
| 122 | Auxiliary reversed decoder / auxiliary classification head | BEN 6 :544 | loss | – | NOT USED | L | – |
| 123 | Split inference across 2 GPUs as 2 processes | ECG 8 :81 | infra | 2× inference | NOT USED (DataParallel) | M: test inference is 2.4–3.3 h | 0 |
| 124 | Test-time selection guard: never submit a partial (3-well) file | E1/E4 lesson | process | – | USED E4 → E9 | H | 0 |

## 2. Status counts (124 items)

| Status | Count |
|---|---|
| USED | 26 |
| TESTED-REJECTED | 16 |
| PARTIAL | 4 |
| NOT USED | 78 |

## 3. Top-15 shortlist: NOT USED, high applicability (ranked by expected gain per cost)

1. **#52 + #53: filter trained on many more held-out wells, with more features** (CPU). B was limited to 90 wells and still gave the best LB. Plan:
   - score the E7 model on 300+ b12 wells it never trained on;
   - build colour_rows candidates on those wells;
   - add map, colour and neighbour features;
   - retrain LightGBM and confirm on the 90 wells.
2. **#54: SWA of the E7 checkpoints (epochs ~18–26)**. No retraining. Plan: average the weights, regenerate the 90 val maps, run colour_rows + B. Adopt if DEV and CONF both improve.
3. **#48: per-window selector** between FIN, CR + A1 and CR + B outputs (E5 oracle headroom +0.07). Plan: train LightGBM on label-free window features (curve counts, disagreement, mean p) to pick the source per 1,600-row window. Evaluate cross-fit on DEV/CONF.
4. **#51: per-well adaptive mask threshold for colour_rows** (quantile or z-score of the map). Plan: add it to the E10 sweep as one config family and score with B.
5. **#93: mode-specific preprocessing for binary/palette pages** (ECG 97: +0.8–1.2 on B/W types). Plan: per-mode score breakdown of E9 B first. If binary/palette wells lag, test recolouring and grid-line removal before inference on those wells only.
6. **#55: 2–3 seed ensemble of the E7 recipe, mean of probability maps** (seed noise is ±0.016). Plan: rerun E7 with seeds 1 and 2, average the maps, then colour_rows + B.
7. **#57 + #60: higher resolution** (2× width upsample or a stride-1 head) with gradient checkpointing. This targets the >8-curve windows. Plan: a 6-epoch screen against E6 S0, judged on >8-window scores.
8. **#59: stronger encoder** (ConvNeXt-B/L or HRNet). Plan: an E6-protocol screen. Take it only if DEV gains more than the noise (0.016).
9. **#67 + #68: stage-2 refiner with a hint channel**, trained on fabricated errors (breaks, shifts, swaps). Input is the image, the stage-1 map and the found curves as Gaussians. Plan: build the error synthesiser from DD B6, then a smoke run.
10. **#40: learned conditioned tracer (C1)** with guide and "others" channels (ECG 7, ECG 24). Plan: train on GT-seeded crops; the first check is the T2 test with the learned tracer (target ≥ 0.90 on 1-curve windows).
11. **#75: 3-class / instance target** (this curve vs other curves) for identity in dense windows. Plan: an auxiliary head on the U-Net, scored on >8-curve windows.
12. **#98: train the final model on 100 % of the wells** (including the 30 b11 and the 60 b12 val wells) once the recipe is frozen. Validate only via the LB.
13. **#106: pseudo-labelling.** Plan: use the B-filtered high-confidence curves on unlabelled and test pages as extra labels, then fine-tune for 5 epochs.
14. **#90: synthetic log-page pretraining** (ECG 9 +1.0 dB). It is high-cost: start with a generator that renders train-CSV curves onto blank scanned backgrounds with decoys and crossings.
15. **#20: mask-TTA with negative weight (−0.05)**, as the ROGII-1 23rd place used it. It is CPU-only on the existing S0a views. Plan: weights {−0.05, −0.1}, scored through colour_rows + B.

## 4. Files read

### Read fully in this task (every line)
- `Resources/ROGII1_deep_dive_for_ROGII2.md`: 3,345 lines.
- `Resources/ECG_digitization_for_ROGII2.md`: 152.
- `Write-up/ROGII1_methods_and_gains.html`: 307.
- `Write-up/ROGII2_consolidated_research.html`: 790. The link appendix (L773–781) was read after stripping the HTML tags.
- `Write-up/PATH_TO_095.md`: 311.
- `Write-up/FINDINGS.md`: 144.
- `PUBLIC_APPROACHES.md`: 22.
- `Resources/ROGII1_public_notebooks/NOTEBOOKS.md`: 336.
- ROGII2_discussions files: 17, 2, 3 and 11 lines.
- `Resources/teammate_repo/README.md`: 1.
- ECG write-ups:

  | Place | Lines | Place | Lines | Place | Lines | Place | Lines |
  |---|---|---|---|---|---|---|---|
  | 1st | 128 | 7th | 92 | 13th | 170 | 26th | 54 |
  | 2nd | 226 | 8th | 287 | 14th | 287 | 27th | 296 |
  | 3rd | 98 | 9th | 119 | 15th | 216 | 51st | 81 |
  | 4th | 145 | 10th | 24 | 17th | 78 | 97th (669553) | 95 |
  | 5th | 214 | 11th | 33 | 21st | 78 | 97th (669817) | 61 |
  | 6th | 103 | 12th | 147 | 24th | 153 | 98th | 25 |

- Benetech write-ups: 1st 154, 2nd 179, 4th 86, 5th 74, 6th 83, 7th 123, 13th 29.
- Experiment READMEs: E1 75, E2 33, E3 49, E4 26, E5 84, E6 118, E7 55, E8 55, E9 91, and the template 17.

### Read in part
- Experiment 10 has no README. I read the headers of `e10_sweep_src.py` (lines 1–60 of 119) and `e10_fit_src.py` (lines 1–50 of 345) to learn what E10 tests. No E10 results exist locally beyond the `sweep1-k1..k5` folders.

### Not read
- `Resources/teammate_repo` beyond the README: the PDF, `kaggle/`, `src/` and `validate_submission.py`. The parts ported in E9 are summarised in the E9 README.
- The builder code: `build_e4.py`, `build_e6.py`, `e6_aug.py`, `build_e7.py`, `e3_decoder.py`, `e5_decoder.py`. The status of each method was taken from the experiment READMEs and FINDINGS, which document each `[E#]` tag. The builder diffs themselves were not re-checked.
- `Resources/ROGII1_techniques_catalog.md`, `ROGII1_writeups/`, `ROGII1_writeups_summary.md`, `ROGII1_vs_ROGII2_comparison.md`, `ROGII1_top_code/`, `ECG_digitization_code/`, `ROGII2_public_notebooks/`. These were not on the task list; their content reaches this file through DD and CR.
