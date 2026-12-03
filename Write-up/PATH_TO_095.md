# Path to 0.95: changing the representation, not the training

Date: 2026-12-01. Status: plan only. Nothing pushed, nothing submitted.

## 0. The short version
- Even when we give our decoder the **ground-truth mask**, it only scores **0.772**. More than 80 % of that lost score comes from **windows with more than 4 curves**, where it misses about 6 curves per window.
- The problem is the representation. A binary mask has no curve identity: curves that touch, cross or run side by side become one blob. Training changes (Experiment 6) cannot fix that.
- Every proven fix on disk does the same thing. It **emits one x per row for each curve** and gets curve identity from **conditioning**, not from linking pieces afterwards. The sources are ECG 7th / 9th / 24th / 5th place and ROGII-1 2nd place (AnchorCNN) plus B1 seeding.
- **Plan:** (1) a CPU ceiling test on GT-derived inputs, then (2) a cheap direction/crossing head on the E4b U-Net, then (3) a conditioned per-curve tracer (the main bet).

## 1. Where the 0.772 GT-mask ceiling loses score

Data: `Experiments/Experiment 5 - Decoder and TTA improvements (CPU)/Experiment Results/p2-s0a/*/windows.csv`. That is 90 wells and 3,876 scored windows. "GT curves" per window = pairs + missed.

I re-grouped the windows by the number of GT curves in each one (computed 2026-12-01 with pandas on those files):

| GT curves / window | windows (share) | GT-mask E3 score | missed | spurious | E5 final decoder on S0a maps |
|---|---|---|---|---|---|
| 1 | 709 (18 %) | 0.97 | 0.01 | 0.07 | 0.80 |
| 2 | 1185 (31 %) | 0.94 | 0.06 | 0.11 | 0.85 |
| 3–4 | 460 (12 %) | 0.88 | 0.30 | 0.45 | 0.64 |
| 5–8 | 599 (15 %) | 0.71 | 1.35 | 1.80 | 0.57 |
| > 8 | 923 (24 %) | **0.45** | **6.13** | 3.06 | 0.42 |
| all (window mean) | 3876 | 0.783 (well mean 0.772) | 1.72 | 1.11 | 0.669 |

What the table shows:
- **Dense windows hold the ceiling loss.** Windows with more than 4 curves are 39 % of all windows. They cause (599·0.29 + 923·0.55)/3876 = 0.176 of the 0.217 lost, which is 81 % of the gap.
- In those windows the GT mask itself merges curves. The mask is drawn about 2.2 px wide (`Write-up/FINDINGS.md`, Advanced EDA), and near-parallel or crossing curves inside 4 px become one blob.
- The E3 decoder then ends a segment at every merge or split (`e3_decoder.py` lines 4 and 174: it drops "short pieces that start at a merge and end at a split"). In a dense track the curves stay merged for long runs, so whole curves disappear (missed 6.1/window) or come back as pieces (spurious 3.1).
- The metric punishes exactly this. In the EDA (`FINDINGS.md`), cutting a curve every 800 rows scores 0.45 and merging pairs of curves scores 0.76.
- **Sparse windows (1–2 curves, 49 % of windows) are nearly perfect on the GT mask (0.94–0.97), but only 0.80–0.85 on our maps.** There the loss is model quality: spurious 0.45–0.51 per window, from decoys, grid lines and curves outside the annotation.
- So two separate problems remain:
  - (a) **Identity and separation in dense, crossing tracks.** This is the representation ceiling, worth up to about 0.18.
  - (b) **Precision in sparse tracks.** This is detector quality, worth about 0.12 on half of the windows.
- A 0.95 target needs both. No mask-plus-linking variant can fix (a). The E5 oracle (best of 70 decoder variants per window) reaches only 0.679.
- Caveats:
  - The GT-mask run used the **E3 default** decoder (MIN_TRACK 100, DX_BASE 15), not the final one. Test T0 below re-measures it.
  - Part of the >8-curve loss may be annotation noise (`Resources/ROGII2_discussions/760111.md`: traces that do not follow the plotted line or jump between lines).

## 2. Ranked candidates (proven sources only)

Gains are my estimates, scaled from the diagnosis above. Before any GPU spend, they must be checked by the ceiling tests in §3.

### C1 (main bet): a conditioned per-curve tracer that emits x(y) per row
- **Sources:**
  - ECG 7th place: 5-channel input "RGB + target-lead probability + max of other leads" helped "on crops with overlapping leads" (`Resources/ECG_digitization_writeups/7_669548_7th_place_solution.md` line 39). Code-verified: the prior can be coarse (`Resources/ECG_digitization_for_ROGII2.md` §5b, lines 214–222).
  - ECG 9th place: 3-class segmentation "background, target signal, non-target signals" (`9_670169_9th_Place_Solution.md` line 68).
  - ECG 24th place: a Gaussian guide channel (σ = 15 px) from the previous prediction, then a refiner (`24_670060_24th_Place_Solution.md` lines 50–51).
  - ECG 5th place: a per-column Gaussian heatmap codec with adaptive σ and a column softmax with CE/JSD loss (`Resources/ECG_digitization_code/kaggle_ecg_digitization/src/ecg/utils/codecs.py` lines 17–74, `src/ecg/loss/signal_heatmap_loss.py` line 101). Its ablation: JSD > CE > BCE, σ 1.5–2 best.
  - ROGII-1 B1 seeding plus sequential suppression (`Resources/ROGII1_deep_dive_for_ROGII2.md` line 209). B3 option 2, a per-curve x softmax in a ±32 px band (line 228).
  - The recipe consolidated in `Resources/ECG_digitization_for_ROGII2.md` §4 items 1–2 (lines 190–196).
- **Why it removes the ceiling:**
  - The network outputs exactly one x per row **for one curve**, so fragmentation cannot happen by construction. This is ECG's key property (`ECG_digitization_for_ROGII2.md` line 188).
  - Identity through a crossing or a near-parallel run comes from the guide (where this curve came from) plus image context: colour, line style, slope. Pixel overlap no longer decides it.
  - It works directly on the dense windows, which hold 81 % of the gap.
- **Expected gain:** the ceiling moves from about 0.77 to about 0.95+, if seeds are found. The realistic gain is +0.10 to +0.20 over 0.60–0.67, most of it in windows with more than 4 curves.
- **Cost:**
  - Tracer training is about 6–10 GPU h. It is a small model on narrow strips: input is a crop of H = 512 rows × full track width, with 5 channels (RGB + guide + "others"). Output is H × W logits, with a softmax over W per row and a presence logit per row.
  - Inference cost is about 1 tracer pass per curve per 512 rows. With ~4 curves per window × 39 windows per well, that is ~1,000 × ~160 crops. In fp16 at ~5 ms per crop it takes about 15 min per 1,000 wells on 2×T4, which fits the time limit.
- **Minimal change on top of E4b (`build_e6.py`, `make_s0`):**
  1. Keep the E4b U-Net (binary curve probability), unchanged. It gives the "others" channel and seeds.
  2. Seeds:
     - Take the first rows of every E3-final chain plus the zone top. Each window start gets the x positions of chains that cross it.
     - A later option is a seed heatmap head (ECG §4 item 2, stage A).
  3. Tracer dataset (new `[E8]` cell):
     - Sample a GT curve and a start row y0. Crop rows y0…y0+512 at full width.
     - Guide = Gaussian (σ 15 px) around the GT x over the first 32 rows only, then blank. This mimics "we know where it was".
     - Others = the U-Net prob, or the GT mask of the other curves with dropout.
     - Target = per-row Gaussian (σ 2) at the GT x, using the 5th-place codec. Presence = 1 where the GT is non-null.
     - Corrupt the guide (shift ±3 px, wrong-curve guide 5 %), following ROGII-1 7th-place fabricated errors (`ROGII1_deep_dive_for_ROGII2.md` line 277).
  4. Tracer model: the same smp Unet `tu-tf_efficientnetv2_s` with `in_channels=5`. Head: 1 logit map → softmax over W per row. A second head: pooled per-row presence. Loss: JSD/CE (masked to present rows) + BCE on presence.
  5. Decoding:
     - Roll the tracer down the well in 512-row steps with a 32-row overlap. The guide for the next step is the last 32 rows of the current x.
     - Stop when presence < 0.5 for more than 600 rows. A gap becomes null.
     - Run curves one at a time, with "others" updated by the curves traced so far (sequential suppression, as in B1).
     - Deduplicate chains closer than 4 px for 80 % of rows.
  6. Score with the same 90-well DEV/CONFIRM protocol and the final-decoder baseline.

### C2 (cheap, do first on GPU): direction and crossing heads on the existing U-Net, used by the E3/E5 linker
- **Sources:**
  - ROGII-1 2nd place AnchorCNN, P(Δx | x, y) learned continuity "which a binary mask cannot express" (`ROGII1_deep_dive_for_ROGII2.md` lines 213–223). It was ranked #6 in that file's plan (line 336), and its source code is local.
  - B3 option 3: an orientation field plus a crossing/junction heatmap (line 229).
  - The slope state carries identity through a crossing (line 208).
- **Why:** the E3 decoder already links with slope continuity, but it fits the slope from the mask. That is exactly what fails while two curves share pixels. A learned per-pixel dx/dy (with the curve's slope even inside the blob) and a "crossing here" map let the linker do two things:
  - split a merged run into one x per curve (the slope field is two-valued inside a junction only at the crossing point itself);
  - bridge a crossing by direction rather than by the end-slope of the mask.
- **Expected gain:** +0.03 to +0.08, bounded by the T1 ceiling below. It is weaker than C1 for long near-parallel runs, which no per-pixel field separates when curves overlap for hundreds of rows.
- **Cost:** about 1 GPU h for a 6-epoch screen (E6 protocol, 0.8–1.3 h per run), about 4.5 h for a full run.
- **Minimal change (`[E8-dir]` tag in a `build_e8.py` derived from `build_e6.py`):**
  - The model gets 3 output channels: prob, dx/dy as tanh × 4, and a crossing heatmap.
  - Targets are rasterised from the train-CSV polylines, with the same code path as S5 thin GT:
    - per-curve slope at each thin-GT pixel, computed by finite difference over ±8 rows;
    - crossing = Gaussian σ 4 at points where two GT curves are closer than 4 px.
  - Losses:
    - masked L1 on slope at GT pixels only;
    - BCE on crossings;
    - prob loss unchanged.
  - Decoder (`e5_decoder.py`, new switch `SLOPE_SRC='head'`):
    - use the head slope in the segment end slopes and in the link cost;
    - in merged runs (run width > 1.5 × stroke), split candidates by slope sign or magnitude.

### C3: per-row sub-pixel heatmap codec (replaces BCE thin mask)
- **Sources:** ECG consensus item 2: CoordLoss +1.0 dB, measured twice (8th); JSD > CE > BCE (5th) (`ECG_digitization_for_ROGII2.md` lines 171–173). Thin and sharp GT (line 173). Our S5 thin GT was the second-best E6 screen (positive on every final-decoder metric).
- **Why:** it is needed inside C1 (the tracer head). On its own, for the multi-curve map, a single per-row softmax is wrong, because there are K curves per row (`ROGII1_deep_dive_for_ROGII2.md` line 230). So it is **not** a standalone fix: expected ≤ +0.01 alone (see S5).
- **Cost:** none extra; it is part of C1.

### C4: K learned queries, each emitting a per-row x distribution plus existence (DETR-like)
- **Source:** ECG 4th place height-attention queries, one per lead (`ECG_digitization_for_ROGII2.md` line 185 and §4 item 2, "alternative", line 196). 6th place found a query-attention head worse (21.91 vs 22.25, line 229).
- **Why:** it is one pass with Hungarian-matched curves. But in ECG the leads have a fixed count and a fixed layout. Here the count is variable (up to 95 per well), and the source evidence is mixed.
- **Cost:** 10–20 GPU h, high risk. Try only if C1 seeding fails.

### Not recommended (no proven source on disk)
- Associative or instance embeddings per pixel: no write-up we have uses them.
- More training tweaks (E6): all were within seed noise (DEV noise 0.016).
- More decoder tuning: the oracle of 70 variants reached only 0.679, and ROGII-1 decoder tricks did not transfer (E5 key lessons).

### Separately, for the sparse-window precision problem (b)
- Keep the S1 decoy and S7 photometric changes (E7), which are positive on CONFIRM.
- C1 also helps here: the tracer predicts presence per curve, which is a learned spurious filter. E5 #15 showed spurious removal is worth +0.08.

## 3. Cheap first tests (CPU, no GPU), before any GPU spend

These run in one CPU Kaggle kernel (train data is on Kaggle only) on the same 90 E5 wells. They reuse `p2_eval_src.py` plumbing and `metric.score_per_well`. Every test decodes inputs **built from the GT**, so each one gives a representation's ceiling. Report everything per GT-curve-count bucket (the §1 table) and per DEV/CONFIRM.

| Test | Input built from GT | Decoder | What it tells us | Go/no-go |
|---|---|---|---|---|
| T0 | GT mask PNG | E5 final (MT 1200, ACC 12, DX 90) | baseline ceiling of the current pipeline (only E3 default measured, 0.772) | – |
| T0b | thin 1-px GT rasterised from the polylines, no identity (S5 code) | E5 final | how much of the dense-window loss is mask thickness alone | if ≥ 0.88, thin-target training (S5) deserves a full run before C1 |
| T1 | thin GT + **true per-pixel slope** + crossing map | E5 decoder with `SLOPE_SRC='gt'` | ceiling of C2 | C2 is worth GPU if T1 − T0 ≥ +0.05 |
| T2 | thin GT (no identity) + **seeds only**: each GT curve's x at its first row in the window; tracer emulated by a per-curve (x, slope) banded Viterbi on the thin GT map, sequential suppression | the C1 decoding loop with a geometric stand-in for the tracer | lower bound of C1: identity from geometry alone, without the colour or style a learned tracer would see | C1 is worth GPU if T2 ≥ 0.90 on dense buckets or overall ≥ 0.92 |
| T3 | as T2, but seeds from the **E3-final chains on S0a maps** (real seeds) | same | seed recall cost of C1 | if T3 ≪ T2, add a seed head (ECG §4 item 2, stage A) first |
| T4 | as T2, with the guide shifted ±3 px and 5 % of the guides swapped to a neighbour | same | robustness of rollout to guide errors | sets the corruption strength for C1 training |

Implementation:
- New `Experiments/Experiment 8 - Representation ceilings (CPU)/` with `ceil_src.py`:
  - the T0–T4 builders;
  - `trace_viterbi(thin, seed_x, y0, slope0)`: numba banded Viterbi with (x, slope-bin) state, as in ROGII-1 B1, deep dive lines 201–215;
  - `build_nb.py` (E5 style).
- Timing: E3 decode is 11 s/well, so 5 tests × 90 wells is about 1.5–2 CPU h. No maps are needed (all inputs come from the GT), so nothing has to be loaded except masks, CSVs and the 30 b11 / 60 b12 images for colour.

Decision after the tests:
- C2 screen (1 GPU h) if T1 passes.
- C1 tracer screen (about 3 GPU h: 200 wells × 6 epochs, tracer only, U-Net frozen at E4b/E7 weights) if T2/T3 pass.
- Full C1 run (6–10 GPU h) only if the screen beats the final decoder on DEV by more than 0.016 (E6 noise) and CONFIRM is not worse.

## 4. Budget summary
| Step | Compute | Expected gain (estimate) |
|---|---|---|
| T0–T4 ceilings | ~2 CPU h | decides everything below |
| C2 screen + full | 1 + 4.5 GPU h | +0.03–0.08 |
| C1 screen + full | 3 + 6–10 GPU h | +0.10–0.20 (main route towards 0.85–0.9; 0.95 also needs (b)) |
| C4 (fallback) | 10–20 GPU h | uncertain |

## 5. Revision 2 (2026-12-01): after the full reading pass

The ranking is unchanged: C1 > C2 > C3 (folded into C1) > C4. Below are the corrections and additions from the reading pass. Line numbers marked Lxxx are lines of `Resources/ROGII1_deep_dive_for_ROGII2.md`. Paths without a prefix are relative to `Resources/ROGII1_top_code/` or `Resources/ECG_digitization_code/`.

### C1 is better supported, and its design changes

**New evidence for C1:**
- **ECG 24th place guide-channel refiner:** +0.4 LB on its own (V16 19.1 → V16+V18 19.5; `24_670060` L134-139). Their segmentation "failed" because of overlapping traces (L9).
- **ECG 7th place:** the 5-channel target/other-channel models "excelled on crops with overlapping leads" (`7_669548` L71). The code is `PhysioNet-Competition/src/data/digi_5ch.py` L146-151: target mask plus max of the other masks. The stem copies the RGB weights into the extra channels (`layers/seg.py` L204-241).
- **ROGII-1 2nd place AnchorCNN is a conditioned tracer too.** Its known-path Gaussian prompt channel (σ 4) is in `02_tatamikenn_weights_dataset/src/gr2tvt_model.py` L58-61 and L64-107. The heads are zero-initialised 2n+1 move logits plus a sub-bin offset (L505-507, L539-541). The loss is CE only at the GT cell (teacher forcing, L788-823). The exact forward-DP decode, `dp_expected_level`, is L747-785.
  - This is the most portable code on disk: about 15 lines of decode.
  - **C1 option B:** predict P(Δx | x-bin, y) in a band around the prompt and decode by forward DP from the seed. This replaces the per-row softmax and has the slope built in.
- **ROGII-1 23rd place:**
  - "visible_path" prompt channel: `23_daxiongshu_github/rogii/alignment.py` L574-576.
  - Curve-centred strip refiner (±32): `c016/kernel/infer.py` L1119-1219.

**Design changes forced by the evidence:**
1. **Readout.** Use the mode, or the mean within ±3 px of the mode. Do not use the soft-argmax mean: it creates phantom curves at crossings (L21, L212, L316, L1318; 36th-place hard commit L192). Parabolic sub-pixel refinement around the argmax is fine (`physionet-ecg-image-digitization-3rd-place/utils/postprocess.py` L15-61).
2. **Corrupt the guide hard, or the tracer learns to copy it** (7th place L181, L277). Training guides get shifts, swaps at crossings and breaks.
3. **Add synthetic distractors:** the ROGII-1 23rd-place cycle distractor copies the curve band to a parallel offset at 72-97 % strength (`rogii/alignment.py` L289-353). Our E6 S1 decoy already does this, so keep it.
4. **Add an auxiliary 3-class head** (background / target / other curves; ECG 9th place `9_670169` L68).
5. **Use a separate coordinate head.** Sharing logits with the BCE head failed (ECG 8th place `8_669740` L44). That writeup measured a per-row Gaussian-CE "CoordLoss" at +1 dB (L52-64).
6. **Use the JSD loss with the adaptive-σ codec:** `kaggle_ecg_digitization/src/ecg/utils/codecs.py` L65-77 and `yagm/loss/heatmap_2d.py` L81-134.

**Seeding and recall are the main risk.** No ROGII-1 method addresses curve count (L20, L321). Test T3 is therefore mandatory, and two candidate seed sources are on disk:
- the ROGII-1 26th place "belief plane" / "others" channel, re-fed to find curves that are still missing (L135-136, L279);
- the ROGII-1 23rd place particle sampler with path NMS and suppression of curves already found (`run4/pipeline/limited_query_cv/v5_batch3_residual_path.py` L127-253; L1235-1245, L1329-1333).

### C2 caveats
- A direction head is bimodal at an X-crossing unless it is conditioned on the previous move. AnchorCNN's `HistoryHead` (`gr2tvt_model.py` L412-437) exists but was not deployed; see L223.
- The 23rd place rejected Viterbi refinement under clean CV (−0.016; L1323, L1407).
- If the learned transition is added to the hand-set prior, count it once, as a likelihood ratio (L2881).

So C2 stays second. Its decoder should use a slope state, as in monim's (x × 25 rates) banded Viterbi with a Bresenham remainder carry: `65_monim_github/kernel/chassis-v36d-capgamble.ipynb` cell 27.

### Proven additions to consider after C1
- **1D refiner on the traced x(y):** +0.4–0.6 dB in ECG 27th place (`27_670511` L216-232). A 1D ResUNet beat a BiLSTM by 0.9 dB (ECG 13th place L159).
- **Cross-curve fusion near crossings:**
  - ECG 2nd place `CrossSeriesFusion` (`physionet-image-digitization/src/models/series_model.py` L116-189, L258-295);
  - ECG 24th place cross-row attention.
- **Per-curve confidence and spurious filters:**
  - forward/backward disagreement (`207_dragoshh_github/driftinf/deploy_infer.py` L101-123; corrected in rev. 3);
  - two-peak ambiguity ratio p2/p1 per row (`connortynan_rogii-k16-spline-kernel-knn-adaptive-kappa` L561-569).
- **Multi-hypothesis loss for ambiguous identity:** Pavel's RAFT K-mode loss, min over modes plus selection CE (`29_pavel_github/.../nn_raft_like_jul28/model.py` L786-869). Note that multi-hypothesis heads collapsed in the 35th and 14th places (L191, L798).
- **Avoid candidate re-rankers:** selection is the hard part (L286, L968-971).

### Not found in any source
None of the sources has a method built for many crossing curves of one class:
- ECG has at most 4 leads, each tied to a fixed band.
- Benetech line charts were solved by image-to-text models; multi-series charts were filtered out or not separated (`Benetech_writeups/2_418430` L70, `4_418604` L29).
- Grid-line index classifiers work only for ordered lines that never cross (ECG 4th and 10th places).

Instance embeddings: still no source on disk.

## 6. Revision 3 (2026-12-01): keithtyser, the public notebooks, and a citation spot-check

### What I read myself, every line
- `14_keithtyser_github/src/rogii_research/trajectory_refiner.py` (303 lines)
- `complete_path_modes.py` (352 lines)
- `joint_path_decoder.py` (528 lines)
- `shifted_path_rank_loss.py` (132 lines)
- keithtyser `README.md` (150 lines) and `docs/RECIPE.md` (139 lines)
- `ROGII1_public_notebooks/NOTEBOOKS.md` (337 lines)
- Both sankalpsthakur notebooks, all cells:
  - `rogii-u-net-anchor-dp-blend-5-570-private`
  - `rogii-alignment-u-net-re-run-5-639-private`

### Findings
**The sankalpsthakur "U-Net anchor DP blend" is not a new method.** It runs the ROGII-1 1st-place pipeline (Ruby) and the 2nd-place pipeline (tatamikenn) unchanged in one session. It then averages their outputs with fixed weights from inverse MSE of the private scores, 0.5142 / 0.4858 (cell 32, L517-519), which gives private 5.639 → 5.570. The two pipelines' per-well errors correlate at 0.79-0.90 (cell 0, L6). For us, averaging coordinates would create phantom curves at crossings. The only transferable parts are:
- ensemble in probability space instead;
- the guarded second pipeline with an atomic write (cells 25 and 32).

**keithtyser (14th place):**
- **`BandedJointPathDecoder` (`joint_path_decoder.py` L110-442)** is a differentiable banded forward-backward decoder. Its transition is Gaussian, centred on prior step + learned residual, with a learned σ in 2-8 (`JointPathTransitionHead`, L36-107).
  - Its training loss `target_nll` (L444-528) is the negative log-likelihood of the whole true path. That is a CRF loss.
  - Port: train the C1 tracer (or the C2 transition head) with this path-level loss, so the network learns to keep its own curve through a crossing over the whole path, not row by row.
  - Status: the README/RECIPE (`decode mode = mean`, RECIPE L60) and the deep dive (L114) say it was not in the final recipe. It is a proven implementation, not a proven gain.
- **`CosineTrajectoryRefiner` (`trajectory_refiner.py` L20-302)** is in the final recipe (RECIPE L66).
  - It runs 4 iterations. Each one samples the cost (log-prob) around the current path at 4 row scales (±4 bins), plus the decoder feature at the path and motion features. Motion features are the first and second differences, entropy and confidence.
  - A biGRU along the path then predicts a bounded residual from a zero-init head.
  - **This is the best on-disk template for the C1 "1D refiner on x(y)" step:** it refines one curve along its whole length using local cost context, and it cannot jump to a neighbouring curve because the residual is capped at ±8 per iteration.
- **`CompletePathModeHead` (`complete_path_modes.py` L328-607)** predicts 3 residual modes plus a score. Loss: best-mode MSE + 0.25·CE on the best mode (L610-655). The deep dive (L798) says it collapsed. Not adopted.
- **`shifted_path_rank_loss` (`shifted_path_rank_loss.py` L35-105)**: the true path's mean log-probability must beat whole-path shifts of ±4/8/16/32 by a margin of 0.25 (softplus). Weight 0.10.
  - **Added to C1 training:** for us, shift the true x(y) by ±4/8/16 px. This directly penalises the tracer for preferring a parallel neighbour curve.
  - It is cheap: no extra parameters and no inference cost.

**Public notebooks:** NOTEBOOKS.md (a previous full-read summary) lists them. Its own conclusion (L336) is that no ROGII-1 public notebook touches curve count or instance detection. 22 of the top 30 are forks of one tabular particle-filter notebook with leaderboard probing (L30-37).

**Ranking: unchanged** (C1 > C2 > C3 > C4). Two additions to C1:
- the shifted-path rank loss;
- an optional keithtyser-style biGRU path refiner as a stage after tracing.

### Citation spot-check
I checked these against the files.

**Correct:**
- `gr2tvt_model.py` L58-61 `known_path_map` (σ 4), L747 `dp_expected_level`, L805 CE at the true cell, `HistoryHead` at L412.
- daxiongshu `alignment.py` L289 `_add_cycle_distractor`, L574-576 `visible_path` (σ 3).
- PhysioNet-Competition `digi_5ch.py` L146-151: the target mask and the max of the other masks.
- 5th-place `codecs.py` L65-70: adaptive σ.
- 3rd-place `postprocess.py`: parabolic δ at L31-33, confidence 0.15 at L38, PCHIP at L52 (inside the cited L15-61).
- PID `series_model.py` L116: conv3d fusion.
- Deep dive L223 and L1318.

**Wrong, now corrected:** dragoshh `driftinf/deploy_infer.py` is only 125 lines, so "L262-338" was wrong. Its forward/backward disagreement is at L101-123.

## Source-reading status (revision 3; supersedes the revision 2 list below)

**Now read in full** (in addition to the revision 2 list):
- keithtyser's `trajectory_refiner.py`, `joint_path_decoder.py`, `complete_path_modes.py`, `shifted_path_rank_loss.py`, `README.md`, `RECIPE.md`;
- `NOTEBOOKS.md` and both sankalpsthakur notebooks.

**Still NOT read line by line, so the caveat stays:**
- **keithtyser:**
  - the other ~22 modules (`tucker_unet.py` 99 KB, `scripts/train_unet.py` 258 KB, features/stack/submissions scripts);
  - by the README these are a tabular 1-D U-Net stack, XGB and gates.
- **Other ROGII-1 top code:**
  - `03_tereka` (111 KB `.py`);
  - `25_gufanmingmie` (40 KB);
  - `301_hujile` (2,323 code lines);
  - `53_ywkim22` (1 MB `.py`);
  - `x_vignesha1` (2,600 lines).
- **The other 28 public notebooks:**
  - about 6,000 code lines each;
  - 22 are forks whose diff against the AmgedAlfaqih base is 2-3,400 lines; k256net differs by 11,523.
  - Only NOTEBOOKS.md's summary of them was read.
- **Partial reads from revision 2:** pavel, and the Ruby/daxiongshu sections.

All of these are ROGII-1 single-path tabular (TVT) pipelines. NOTEBOOKS.md and INDEX.md record no multi-curve or instance method in them. Reading them is unlikely to change the ranking, but under the read-fully rule they remain open.

## Source-reading status (revision 2)

**Read in full, every line:**
- This project's own files: the E1–E7 READMEs, `FINDINGS.md`, `PUBLIC_APPROACHES.md`, `ECG_digitization_for_ROGII2.md`, `competition_files/AGENTS.md`, and the E5 results files.
- `ROGII1_deep_dive_for_ROGII2.md`, all 3,345 lines.
- All 4 `ROGII2_discussions` files.
- All 24 ECG write-ups and all 7 Benetech write-ups.
- ECG code: every model/target/loss/decode/inference file of the 8 repos and the 9 notebooks. Skipped: image-only augmentation, synthetic generators, rectification/keypoint front-ends and infrastructure (listed in the subagent report).
- ROGII-1 2nd-place code: `gr2tvt_model.py`, `gr2tvt_data.py`, `anchor_deploy.py` and the inference notebook. Exception: `zlayer_mlp.py` was read only to L60; it is unused by the winner.

**Read in part:**
- Ruby: `seq_NN_models.py` in full; train/dataset/data_prep only in sections.
- daxiongshu: core files in full.
- pavel: about 17 of 967 files.
- monim, chinozor, dragoshh: the core files.
- tuckerarrants and connortynan: in full.

**NOT read (the read-fully rule is not yet met here):**
- `14_keithtyser_github`, `03_tereka`, `25_gufanmingmie`, `301_hujile`, `53_ywkim22`, `x_vignesha1` (the subagent was interrupted).
- All of `Resources/ROGII1_public_notebooks` (both subagents were interrupted).

Read these before implementing. keithtyser's `trajectory_refiner.py`, `joint_path_decoder.py` and `complete_path_modes.py` and the sankalpsthakur "U-Net anchor DP blend" notebook are the most likely to matter.

Original note (revision 1): the following were read in full for this plan:
- E1–E7 READMEs, `FINDINGS.md`, `PUBLIC_APPROACHES.md`, `ECG_digitization_for_ROGII2.md`, `competition_files/AGENTS.md`;
- the E5 `analysis.txt`, `results.csv` and `windows.csv`.

Only the cited sections of these were read: `ROGII1_deep_dive_for_ROGII2.md` (lines 1–21, 195–235, 325–345 and grep hits), the ECG 7th / 9th / 24th write-ups, and the 5th-place codec/loss files. Read the remaining parts in full before implementation, per the read-fully rule.
