# Experiment 9: teammate colour_rows + LightGBM curve filter on E7 maps (CPU), plan

Status: plan only. Nothing built, pushed or submitted.
Source: teammate repo `Resources/teammate_repo/` (hamidhosen42, commit 0bb00df, depth-1 clone). It is not added to git and none of its code was run.

## 1. Their pipeline and why c5_k20 scores 0.6474

### Chain
1. **Model.** The host's public U-Net, with weights from kernel `asimandia/rogii-baseline-unet-2gpu-local`.
   - `hosen42/rogii2-crows` (`kaggle/crows_infer.py`) writes a uint8 prob map for each test well as PNGs in `prob_part0-3.zip`.
   - `hosen42/rogii2-crows-variants` (`kaggle/crows_variants.py`) is a CPU-only kernel. It re-decodes those maps with `kernel_sources`. This is the same pattern we want for E9.
2. **Mask.** `prob >= round(0.4*255)`.
3. **colour_rows** (`src/colour_rows.py`), in four steps:
   - **Palette.** Skeletonize the mask. Run k-means (k=10) on the Lab colours of the skeleton pixels, with L weighted 0.5. Merge centres that are within ΔE 25. Each skeleton pixel goes to its nearest ink layer.
   - **Groups.** In each layer, dilate with an anisotropic rectangle (±4 px in x, ±40 rows in y) and take connected components. Drop groups with fewer than 300 px or spanning fewer than 100 rows.
   - **Row read-out** (`_rows_to_curve`). Read each group row by row, taking the run cluster nearest the last x. A cluster wider than 6 px is treated as a spike: the curve enters at the near end and leaves at the far end.
     - If at least 30 % of a group's rows hold two runs more than 20 px apart, the group is read up to 20 times. Each pass takes one curve, which handles several same-ink curves in one group.
   - **Merge.** Pieces from different layers (light and dark parts of one ink) are merged with union-find when two conditions hold:
     - at least 30 shared rows;
     - at least 50 % of the shared rows within `merge_px`.
     - **c5 setting:** `merge_px 10` when the inks are within ΔE 40, `merge_px_far 5` when they are further apart. This is the "(merge 10px same ink / 5px other ink)" in the submission name.
   - **Output.** Pieces are cut at row gaps over 60, simplified with RDP at 1 px, and split under the 1.9 M length limit. At most 300 curves, longest first.
4. **LightGBM filter.**
   - **Features.** `src/curve_feats.py`, 26 per curve:
     - length and coverage: rows, npts, row_cover, rank_len, frac_rows_well;
     - x geometry: x_min/max/range/std/rel, jag (mean |dx|), lin_resid;
     - prob along the curve: p_mean, p10, p50;
     - median ink colour: L, a, b, chroma;
     - well context: n_curves, W, H;
     - **duplicate features:** `dup10` and `dup5` (share of rows within 10 / 5 px of a longer curve), `dup_len_ratio`, and `dup_de` (ink ΔE to that longer curve). These are the "duplicate features" in the submission name.
   - **Labels.** From `work/crows_filter.py` `build()`:
     - Each GT label is expanded to all pixels within 3 px (EDT).
     - A curve is "on" a label if at least 50 % of its points land on labelled pixels. The dominant label id is recorded.
     - **Positive** = the longest "on" curve per (dominant label, 1600-row window). Every other curve is 0, including the shorter duplicates, which is why the dup features matter.
     - About 27-38 % of curves are positive.
   - **Model.** binary objective, lr 0.05, num_leaves 15, min_data_in_leaf 20, feature/bagging fraction 0.8, 300 rounds, seed 0.
   - **Keep threshold** (`keep`): 0.2 in c5_k20, 0.15 in c5_k15.
5. **Validation and training data.** Two b12 well sets, `val40` and `hold40`, with host maps cached in `data/prob_host`. The filter is cross-fitted (train on val40 → score hold40, and the reverse) and scored with the official metric at keep None/0.1/0.15/0.2/0.25/0.3/oracle.
   - **Submitted model.** c5 = `work/crows_cache/v5_mixed/filter_all.txt`. The script that wrote `filter_all.txt` is **not in the repo**: `crows_filter.py` only saves `filter_val40/hold40.txt`. Presumably it is the same recipe trained on val40+hold40 together with the c5 colour_rows kwargs.
   - **Recovering the model.** The model text is inlined (zlib + base64) in `kaggle/kernel_rogii2-crows-variants/run.py`. It can be extracted by reading, without executing that file.

### Local numbers (their logs; S / missed / spurious per window)
| config (host maps) | hold40 | val40 | mean | LB |
|---|---|---|---|---|
| host decoder thr 0.15 | 0.343 | 0.485 | 0.41 | - |
| tour t4 (thr 0.4, join_r 10, group_min_pix 800, dup 0) | ~0.59 (0.5925 at g1200) | 0.6812 / 1.87 / 0.37 | ~0.64 | **0.6156** |
| colour_rows c5, unfiltered | 0.5771 / 1.68 / 3.56 | 0.6794 / 1.04 / 3.12 | 0.628 | - |
| c5 + filter keep 0.2 (cross-fit, `sweep_feats.txt` "C + dup feats") | 0.6352 / 2.02 / 1.65 | 0.7373 / 1.30 / 1.08 | **0.686** | **0.6474** |
| c5 + oracle filter | 0.6852 / 1.97 / 0.96 | 0.7636 / 1.25 / 0.64 | 0.724 | - |

Source files: `work/sweep_tour.txt`, `sweep_combo.txt`, `sweep_hold.txt`, `sweep_host.txt`, `sweep_crows.txt`, `sweep_k.txt`, `sweep_merge.txt`, `sweep_merge2.txt`, `sweep_feats.txt`.

### Why it scores
- **colour_rows has the best recall they have.** Missed is 1.04 / 1.68, against 1.87 / 2.6 for tour.
  - Splitting by ink separates touching curves. `src/colour_link.py` notes that touching GT curves have a median Lab distance of 117.
  - Their mask oracle (`src/eval_maskoracle.py`) gives 0.91 / 0.85 with perfect grouping of the host mask, against 0.68 / 0.59 for tour. The loss was in grouping, not in the mask.
- **But colour_rows is very noisy.** It produces 3.1-3.6 spurious per window: duplicate reads of one ink and fragments.
- **The filter removes 55-65 % of the spurious** for a small loss in pairs. That is worth +0.06 locally, and it gets 60-75 % of the way to the oracle filter.
- **Thresholds are noisy.** Between keep 0.1 and 0.3 the score moves by about ±0.01. Their cross-fit runs vary by about 0.01 from run to run.
- **Local-to-LB gap.** Local 0.686 became LB 0.647 (−0.04). Tour went from ~0.64 to 0.616 (−0.02).

Other things they tried:
- `work/hybrid.py` replaces tour curves with the filtered colour_rows curves they contain. No log of its result is in the repo.
- k = 16 / 24 makes no difference.
- `merge_col_de 40` is worse (more spurious).

## 2. Our side and the comparison
- **E7 with the final decoder** (E3 + MIN_TRACK 1200, ACCEPT 12, DX_BASE 90) on the 90 E5 wells: **0.646**.
  - DEV 0.703 / CONF 0.590; b12 0.641 / b11 0.656.
  - missed 1.54, spurious 1.77 per window.
- **Same failure as their unfiltered output:** too many spurious curves. Their filter brings spurious down to 1.1-1.65.
- **Missed is similar** to unfiltered colour_rows on their val40, so the two candidate sources may be complementary.
- **The numbers are not on the same wells or maps.** We have no apples-to-apples number yet. That is step A.
- **Available inputs (Kaggle output of `foysalemonshanto/rogii2-e7-full`):**
  - `val_prob/<id>.npz`: 90 wells, uint8 flip-TTA map, 0.52 GB;
  - `test_prob/<id>.npz`: 1000 wells, 5.8 GB.
- **Ground truth:** `train_masks_<part>/<id>.png` label masks from competition data, read the way `p2_eval_src.py` does.
- **Training wells for the filter:** only these 90 labelled wells have unbiased E7 maps.
  - The E7 training wells (b01-b11 minus 30) would give over-confident maps, so they must not be used for the filter.
  - b12 has at least 80 wells (their val40+hold40). Our E7 val uses 60 b12 wells and never trains on b12, so at least 20 extra unbiased b12 wells could be inferred later. That needs GPU, or slow CPU inference, and is optional (step F).

## 3. Plan (CPU-only Kaggle kernels, kernel_sources = `foysalemonshanto/rogii2-e7-full` + competition data)

Shared code for all steps:
- Copy `colour_rows.py` and `curve_feats.py` verbatim into `e9_src.py`, after reading them (done). Both depend only on cv2, skimage and numpy.
- Use our `e3_decoder.py` / `e5_decoder.py` with the final parameters.
- Use the label builder from their `crows_filter.build()`: EDT 3 px, ≥50 % on-label, longest per (label, window).
- Score with the official metric per window, on the same 90 wells and the same DEV/CONFIRM split as E5/E8 (`sample_wells` from `p2_eval_src.py`).
- **Cross-fit:** train on DEV and score CONF, then the reverse. This mirrors their val40↔hold40.

| step | what | retrain? | expected |
|---|---|---|---|
| **A0** | colour_rows (thr 0.4, c5 kwargs) on E7 val maps, unfiltered | no | about 0.60-0.63 (their unfiltered output is about −0.06 below filtered). Gives the candidate recall: missed should be below our 1.54 |
| **A1** | A0 + their c5 filter as is (model text extracted from `kernel_rogii2-crows-variants/run.py`), keep 0.1-0.3 | no | a probe only. p_mean/p10/p50 are calibrated on host maps, and the E7 maps are sharper (S5 thin GT), so expect a smaller gain than locally |
| **B** | A0 candidates + a LightGBM filter **retrained** on our maps, cross-fit DEV↔CONF, same 26 features and hyper-params, keep sweep 0.1-0.35 | yes (90 wells, ~6-8 k curves) | +0.04-0.06 over A0. If the gain matches theirs: **0.66-0.69**, i.e. +0.01-0.04 over 0.646 |
| **C** | filter on **our** decoded curves. Run the final decoder with a looser candidate set (MIN_TRACK 400-800, ACCEPT 12) so the filter replaces the length gate, then `curve_feats.feats` + a retrained filter | yes | our spurious 1.77 drops toward about 1.1 while misses stay. +0.01-0.03 over 0.646 |
| **D** | **union** of C candidates and A0 candidates, plus a `source` feature (0 = ours, 1 = colour_rows). Duplicates across sources are handled by the dup10/dup5/dup_de features (longest = positive). Optional extra features: `ours_cover` (share of rows within 5 px of a curve from the other source) | yes | the most likely winner, because the two sources miss different curves. Target ≥0.68 locally |
| **E** | (cheap, only if D shows a gain) their `hybrid.py` rule with our curves in place of tour: an E3 curve that holds ≥2 accepted colour_rows curves is replaced by them | no | small. It is a fallback without the learned union |
| **F** | (later, needs approval) GPU inference of E7 `unet_ep26` on the b12 wells outside our 60, to get more filter training data | - | a steadier filter, more data than 90 wells |

### Decision rule
Take the best of A1-E only if both conditions hold:
- the cross-fit **mean exceeds 0.646 by at least 0.01**;
- it does not lose on either DEV or CONF.

The keep threshold is chosen on the combined cross-fit curve and rounded to 0.05, as they did.

### Test (after the decision)
Process:
1. Train the final filter on all 90 wells, with the same rounds.
2. Run a CPU kernel over the 1000 `test_prob` npz files plus test TIFFs:
   - Use a Pool of 4 and process small wells first.
   - Apply the 11 h 30 time guard and write `[]` for wells that are not reached.
   - Validate every cell with `metric._parse_curves`.

Budget and memory:
- **Time.** Our decoder takes 11.5 s/well. colour_rows + feats take a few s/well (their CPU variant kernel did 1000 wells at several variants in one session). That is about 1.5-2.5 h at 4 procs.
- **Memory.** Per worker: one RGB image + one prob map + the skeleton. That is about 4 x (1-2 GB) on the largest wells. The `feats` dup loop is O(n²) in curves (at most 300 per well), which is fine. Keep the E7 malloc settings and recycle workers every 20 tasks.

### What must be retrained / rebuilt
- **LightGBM filter.** Their model was trained on host-map candidates. It must be retrained on E7-map candidates: A0 for B, C for C, the union for D. Training uses only the 90 val wells; there are no unbiased non-val wells until F.
- **colour_rows parameters.** Keep the c5 kwargs first. If B works, sweep thr (0.3 / 0.4 / 0.5) and merge_px on A0+B: our maps have different stroke widths and confidence levels.
- **No model retraining and no GPU.**

### Kernel layout (to build later, not now)
- `rogii2-e9-val-k1..k3`: 30 wells each. Writes per-well candidate pickles (curves, X, y, source) and the scores of A0/A1/C, plus the candidates for B/D.
- A merge step (small CPU kernel or local) for cross-fit training and the keep sweep. Only features and labels leave Kaggle; no train data is stored locally.
- `rogii2-e9-test`: final filter inlined (zlib + base64, as their builder does), writes `submission.csv.zip`.

## 4. Files read in full
Teammate repo:
- `README.md`, `.gitignore`
- `src/colour_rows.py`, `src/colour_link.py`, `src/curve_feats.py`, `src/link.py` (tour linking: `trace_window_tour`, `_tour`, `_n_curves`, `_color_split`, `join_r` / `group_min_pix`, `mask_to_curves`, `pack`), `src/eval_host.py`, `src/eval_maskoracle.py`, `src/sweep_tour.sh`, `src/watch_c5.sh`, `src/dl.sh`
- `work/crows_filter.py`, `work/crows_oracle.py`, `work/hybrid.py`
- `work/sweep_combo.txt`, `sweep_crows.txt`, `sweep_feats.txt`, `sweep_hold.txt`, `sweep_host.txt`, `sweep_k.txt`, `sweep_merge.txt`, `sweep_merge2.txt`, `sweep_tour.txt`, `eval_dup2.txt`, `eval_dup2colorfalse.txt`, `hold40_best.txt`, `hold40_parts.txt`, `tol1.txt`, `tomorrow_variants.json`
- `kaggle/crows_infer.py`, `kaggle/build_crows.py`, `kaggle/crows_variants.py`, `kaggle/build_crows_variants.py`
- `kaggle/kernel_rogii2-crows-variants/kernel-metadata.json`

Not read in full:
- the generated `kernel_*/run.py` / `rogii2_cpu_lgbm.py` copies. These are build outputs of the files above with modules and models inlined. I only grepped the c5 variant JSON from them.
- `src/host.py`, `track.py`, `mono.py`, `pixfeat.py`, `train_pix.py`, `eval_oracle.py`, `shrink_submission.py`, other `watch_*`/`sweep_host.sh`/`chain_variants.sh`, `kaggle/pipeline.py`, `cpu_infer.py`, `gpu_variants.py`, `kaggle/kernel/rogii2_unet.py`, `work/pix_*.txt`, `tol2/3.txt`, `colour_sep.py`, `inst_oracle.py`, `miss_why.py`, `draw_curves.py`, `validate_submission.py`, the PDF.
- These belong to other paths (host decoder, pixel LightGBM, track/mono linkers) and are not needed for colour_rows / the filter / tour. They must be read before any of them is reused.

Ours: `Experiments/Experiment 7 .../README.md` and `Experiment Results/full-v1/e7_summary.json` (e3/e3final blocks), plus the E8 README setup and results sections. Only the function list of `e3_decoder.py` was checked.
