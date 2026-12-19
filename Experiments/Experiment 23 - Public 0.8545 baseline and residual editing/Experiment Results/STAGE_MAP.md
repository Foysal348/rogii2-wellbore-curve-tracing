# STAGE_MAP: can the public 0.8545 pipeline run on training wells?

Source: `x_detectors` (87 unique files, all read in full), `x_editors`, and a name/size listing of `checkpoints.bin`. Nothing was
imported, executed or unpickled. Paths are relative to `work/pub8545/`; `D/` = `x_detectors/`, `E/` = `x_editors/`.
Labels: **[code]** = stated by the code or a file; **[checked]** = I verified it from bytes, names or hashes; **[inferred]** = my reading.

## 0. Answer
- **Almost, not exactly.** Code and weights exist for every stage from TIFF to final curves, except two feature blocks:
  - 55 of the 121 columns in `{i}_profile` (columns 66-120);
  - all 28 columns of `{i}_links`.
- No released file computes those 83 columns (not stages 01-11, not notebook v2). 14 of the 24 LightGBM files read them directly.
- Everything else in the capture can be rebuilt for a training well with a small adapter. Each step can be checked on test wells, because
  the published capture holds the author's own values for all 1,000 of them.
- The exact 0.8545 system therefore cannot be reproduced on validation wells until those columns are rebuilt or replaced.

## 1. Stages

### 01_graph: encoder maps, slab graph, first selector
- **Entry:** `fields()` D/01_graph/network.py:47-75; `slab_curves()` decoder.py:42-90; `make_window()` proposals.py:96-169;
  `predict_window/selected/assemble` selection.py:59-90, 107-159. Batch drivers: test_batches.py:77, :188.
- **Input:** TIFF (PIL); `model.pt`; `graph.ipynb`, from which one cell is executed, pinned by SHA 415457c6... (research/embedding_graph.py:11, 57-63).
- **Output:** `prob` uint8 HxW; `y`,`x` int32 and `e` float16 Nx6 for pixels with p >= .3 (network.py:69-75; npz keys test_batches.py:67-74);
  slab polylines; a bank per 1,600-row window (`paths, sources, anchor, x` 53 cols, `pairs, xp, overlap`).
- **Weights:** `model.pt` SHA 37d2af42... checked at research/embedding_inference.py:61-69 (outside item); `selector.joblib` (released,
  SHA dff71f07..., D/02_fields/confirm_fields.py:23); two small logistic filters in `research/*.json`.
- **Device / size:** maps on GPU, autocast only on CUDA; core 1024 + halo 64, batch 3 (network.py:50-57). The rest is CPU, Pool(3).
  Slabs 6,400 rows with 256 overlap (decoder.py:46-48).
- **Tied to test/private:** `discover()` network.py:31-44, `protocol.json`, `batch.json`, parent archive SHA. Not used inside the functions above.

### 02_fields: 32-query set tracer plus residual edits ("third" parent)
- **Entry:** `trace()` D/02_fields/field_inference.py:14-55. With `cached=None` it also runs the stage-01 selector.
- **Input:** scan, `NativeFields` (fields.py:10-23), slab polylines, selector, edits, 6-value `mean`/`scale`, guarded graph.
- **Output:** `(old, new, changes)`; `new` is the "third" parent.
- **Weights:** `fields.pt` (released, SHA ad1ad6a1..., large.py:34); `field-edits.joblib` (released, SHA 2f028cf7..., policy (.03, 1),
  confirm_fields.py:22, 74). `mean`/`scale` come from `training.json` (not released); the same 6+6 numbers are in `parameters.json` "scale" [inferred].
- **Device / size:** CPU float32, Pool(2), 2 torch threads (large.py:56-61). One window at a time, 400x768 view + 11 field channels.
- **Tied to test/private:** field_test.py:29-43, 70-95 (`deploy.json`, `confirmation.json`, `shard.json`).

### 03_seeds: curves grown from ink seeds
- **Entry:** `trace()` D/03_seeds/seed_evaluate.py:88-111, after `initializer()` fit_selection.py:56-60.
- **Input:** scan, `NativeFields`, "third" polylines, ranker, mean, scale. **Output:** `(curves, moves)`.
- **Weights:** `head.pt` (released, SHA 838ffa13..., fit_selection.py:35); `seed-ranker.joblib` (released, SHA eb52e334..., policy (.03, 3)); `fields.pt`.
- **Device / size:** CPU, Pool(2) (production.py:126). At most 48 seeds per window (benchmark.py:24), 8 at a time (seed_proposals.py:81).
- **Tied to test/private:** production.py:28-56, 95-116 (parent submission 59806566, `approved.json`).

### 04_sector: 12-slot model for the narrow multi-sensor track
- **Entry:** `detect()` D/04_sector/inference.py:25-32; `sensor_paths()` :42-77; `replace()` :88-128. Merge with stage 03: deploy.py:83-105.
- **Input:** scan; view uint8 800x384x6 of x = .375-.715 of the width (geometry.py:9-33). **Output:** the combined parent = NPZ `graph`.
- **Weights:** `sensor.pt` in checkpoints.bin; SHA 902d00a0... equals `parameters.json` 04_sector.model [checked].
- **Device / size:** driver requires CUDA (evaluate.py:60-63); `detect()` follows the model's device. Batch 6 windows. It samples 9 windows and
  skips the well if P(count >= 5) < .24 everywhere (inference.py:27-30). Policy (.25, .62, .55).
- **Tied to test/private:** deploy.py:70-79, `approved.json`, seed archives.

### 05_detectors: whole-chart and narrow-track detectors, both depth directions
- **Entry:** `collect(full, local, scan, device)` D/05_detectors/view_cache.py:42-54, calling consensus.py:40-62 and local_query.py:40-62; compaction :27-39.
- **Input:** scan; view uint8 800x1024x6 (fast_features.py:36-51).
- **Output:** `{top: (whole, local)}`; each = coordinates int16 nx400 (-1 = unseen), meta float32 nx9, counts float32[4], ink uint8 (400x512 / 400x1024).
- **Weights:** `chart.pt` (WholeTracer, contains the ResNet-34 encoder) and `local.pt` (8 slots x 6 lateral views), both in checkpoints.bin.
  Their expected SHAs are in unreleased receipts.
- **Device / size:** driver requires CUDA (view_cache.py:84-86); the functions take a `device`. 4 windows read together; whole net 2 windows x 2
  directions; local net 6 views x 2 directions per window.
- **Tied to test/private:** `views.json`. `find_images()` already supports training wells (view_cache.py:63-70).

### 06_features: candidate table, first edits, line evidence
- **Entry:** `replay()` and `collect()` D/06_features/catalogue.py:31-46, 61-72: `windows()` joint.py:153-166, `existing()` residual.py:10-34,
  `paths()` trim_run.py:13-24, `revise()` utility.py:82-101, `evidence()` observations.py:60-83, `export_queries()` export_queries.py:7-20.
- **Input:** combined parent, stage-05 output, width, height, mode. **Output per window:** `top`, `nodes` nx152, `print` nx**66**, `grid` nx400,
  `overlap`, `base`, `keep`, `query` {x nx257, actions, global_ids, overlap, forecast, rejection}.
- **Weights:** `dual-model.joblib` (checkpoints.bin), `trim-model.npz` (released), payoff `gain/risk` (E/weights/payoff, 187 features).
  Policies: dual (.04, 3, true), trim (.025, 1).
- **Device:** CPU, Pool(3).
- **Tied to test/private:** `initialize()` dual_predict.py:122-195 needs `joint-plan.json` and several receipts. Call the functions directly instead.

### 07_strips: recentred pixels per candidate
- **Entry:** `combine(image, entries)` D/07_strips/strips.py:28-38. **Output:** rgb uint8 nx128x25x3, geom int16 nx128x2, tops, offsets, meta nx12.
- No weights. CPU, Pool(3). Driver needs `reading.json`; it supports training images (scan.py:65-70).

### 08_reader: four appearance readers
- **Entry:** `estimate(models, rgb, geom, device)` D/08_reader/inference.py:33-40, `predict()` net.py:62-66. **Output:** nx6 float16 (3 means + 3 direction gaps).
- **Weights:** `reader-0..3.pt` (checkpoints.bin; tensor bytes equal the `Reader` class [checked]). Batch 384.
- The driver insists on two GPUs (:45-46) and picks nets per well from `inference.json` (:95). Test wells probably use all four [inferred].

### 09_search: two tuned readers
- **Entry:** same `estimate()` with `ModularReader(config)` D/09_search/modules.py:77-121; driver device_read.py:22-99. **Output:** nx6 float32.
- **Weights:** `check0-candidate.pt`, `check1-candidate.pt` (checkpoints.bin). Config = `parameters.json` "reader" [inferred; tensor bytes match].
- Device: any CUDA count in the driver; the function takes a `device`.

### 10_density: expected number of annotated lines
- **Entry:** `fields(image, rows, meta, net)` D/10_density/inference.py:39-54. **Output:** x int16 nx50, values uint8 nx50x6.
- **Weights:** `density.pt` (checkpoints.bin; tensor bytes equal `LineDensity` [checked]). CPU, Pool(3), batch 8, input 6x200x384.

### 11_detail: sub-window position refinement
- **Entry:** `extract()` D/11_detail/patches.py:24-36, then `inference()` dispatch.py:32-40 with `CurveHead(True)`. **Output:** shift float16 mx800, support uint8 mx800.
- **Weights:** `native-2000.pt` (checkpoints.bin); tensor bytes equal `CurveHead(True)` exactly, 543,868 [checked]; the name mapping is [inferred].
- **Input lines:** the sets in `dispatch.json` "selection". They must equal the FIRST value returned by `Ensemble.decide()` (E/infer.py:83, 144),
  because `rearrange()` rejects any other length (E/geometry.py:351-353). So this stage runs after the editors, not before.
- CPU, Pool(3), batch 48.

### Final editors (x_editors)
- `decode(w)` E/infer.py:123-149: rebuild tables, `decide()`, `reconstruct()`, `join_interruptions()`. CPU.
- Tied to test: `reference.json` (mode, width, height and expected SHA for the 1,000 test wells). For training wells pass mode and size, and drop the SHA check.

## 2. Producer table
| NPZ key | Read at | Computed at | Depends on |
|---|---|---|---|
| `graph` | E/infer.py:128 | D/04_sector/deploy.py:94-101 (stage 03 or "third" row if no sector) | 01, 02, 03, 04 |
| `tops` | :131 | D/06_features/joint.py:121, observations.py:81 | 05, 06 |
| `{i}_actions` | :135 | joint.py:107-113; export_queries.py:17 | graph, 05 |
| `{i}_overlap` | :135 | joint.py:100, 121; export_queries.py:18 | graph, 05 |
| `{i}_x` (257) | :135 | joint.py:118-119 (193 cols) + 149 (24) + edits.py:146 (40) | graph, 05 |
| `{i}_forecast` | :135 | residual.py:13, 18-20; export_queries.py:19 | `dual-model.joblib` |
| `{i}_rejection` | :135 | residual.py:20, 25-32; export_queries.py:19 | `trim-model.npz` |
| `{i}_global_ids` | :136 | joint.py:159-162; export_queries.py:18 | graph |
| `{i}_base` | :137 | residual.py:19, 32; observations.py:83 | dual + trim |
| `{i}_grid` | :137 | observations.py:70-75, 82 | graph, 05 |
| `{i}_profile` 0-65 | :138 | observations.py:9-57, 77 [inferred: the 121 columns start with these 66] | TIFF, grid |
| **`{i}_profile` 66-120** | :138 | **NOT RELEASED** (E/editor.py:193 requires 121; 66-88 "print", 89-120 "temporal") | unknown |
| **`{i}_links`** (28) | :139 | **NOT RELEASED** (width from track-links model: 476 = 14 + 2 x (135+32+28+36)) | unknown |
| `reader_quality` | :100 | D/08_reader/inference.py:33-40, 103-108 | 07 |
| `fast_quality` | :94 | D/09_search/device_read.py:79-84 | 07 |
| `mass_x`, `mass_values` | :105-106 | D/10_density/inference.py:39-54 | 06 |
| `detail_shift`, `detail_support` | :145 | D/11_detail/dispatch.py:32-40, 59-61 | 06 + `decide()` |

The script that packs these arrays into one NPZ is not released either, but E/infer.py:123-149 fixes its format.

## 3. Missing pieces
**checkpoints.bin, all 12 names [checked]:** chart.pt, local.pt, sensor.pt, density.pt, native-2000.pt, reader-0.pt, reader-1.pt, reader-2.pt, reader-3.pt,
check0-candidate.pt, check1-candidate.pt, dual-model.joblib. With D/weights (fields.pt, head.pt, selector, field-edits, seed-ranker, trim-model) **no weight is missing.**
`sensor.pt` matches its published SHA; native-2000, reader-0, check0/1, density and local match their classes in tensor bytes. `chart.pt` was not
opened (92 MB); its size fits WholeTracer [inferred].

**Outside items, both still public today [checked]:** Simon Makumi's notebook (version 3 is current) has `model.pt` (97,909,011 bytes; SHA not
checked, not downloaded) and its cell 3 still has the pinned graph SHA. It also publishes `valdump/`: prob, y, x, e for 100 b12 wells.

**Not released:**
- Feature code for the 83 columns above. Share of total split gain that comes from them, per model [checked]:

| Model | print 66-88 | temporal 89-120 | links | total |
|---|---|---|---|---|
| stroke-quality-v2 model-0..3 | 2.9-4.4 % | 12.4-14.8 % | - | 15.3-18.7 % |
| stroke-value/local value / safety | 2.2 / 5.2 % | - | - | 2.2 / 5.2 % |
| stroke-value/context value / safety | 2.0 / 4.5 % | 3.0 / 7.2 % | - | 5.0 / 11.7 % |
| stroke-quality-v2 value / safety | 1.2 / 3.5 % | 1.7 / 5.3 % | - | 2.9 / 8.8 % |
| track-links value / safety | 1.1 / 2.8 % | 1.9 / 4.8 % | 1.3 / 3.0 % | 4.3 / 10.6 % |
| exchange pair 0 / 1 | 0.1 / 0.4 % | - | - | 0.1 / 0.4 % |

  The stroke-quality nets feed most later models, so the real effect can be larger than these shares.
- Run manifests: protocol, batch, selector-protocol, allowed, field-stats, field-samples, training, deploy, approved, evaluation, data, views,
  population, chart-validation, joint-plan, dual-receipt, evidence, reading, inference, reader-proof, transfer, result, infer, dispatch (.json).
  The functions do not need them; only the drivers do.
- Eight modules imported in 06_features but absent: score, fallback, sequence_run, model_set, slots, matching, optical_run, visual_run and their
  artefacts. They belong to other revision kinds, not to the "payoff" path used here (revision.py:131-139).
- Training code for the final editors and for chart.pt, local.pt, sensor.pt, density.pt and the readers.

## 4. Training / validation wells named by the code
| Set | Rule (file:line) | Exact IDs recoverable? |
|---|---|---|
| Encoder training | b01-b11; b12 held out (Makumi notebook, cells 1 and 4) | **Yes**, by batch |
| `valdump` (100) | `train_curves_b12.csv.sample(100, random_state=0)` (Makumi cell 14) | **Yes**; the rule reproduces all 100 file names [checked] |
| Two logistic filters | `training_wells: 24`, `fit_wells: 24` (research/*.json) | **Yes** [inferred]: `cohorts/validity_fit` in the Aeterna repo, docs/validation-cohorts.json @ ba18bea; all 24 in valdump |
| Graph selector | train + discovery + holdout = 100 wells, each present in valdump (D/02_fields/experiment.py:152-155) | Population **yes** (= valdump). Partition no: 68 / 12 / 20 from field_edits.py:127-130 and large.py:171-172 |
| 24-well confirmation | b12, disjoint from the holdout 20 (confirm_fields.py:75-81) | No |
| Notebook v2 demo (16) | listed in its cell 10 | **Yes**; all 16 in valdump [checked] |
| Residual edits (72) | `sha256("residual-fit/"+w)`, first 72 of an eligible pool (field_edits.py:126-127) | No, pool not released |
| Query ranker (180) | `sha256("query-big/"+w)` (large.py:170) | No, pool not released |
| Set-tracer pre-training | b01-b09: first 64 per batch by `sha256("set-20261211:"+w)` (prepare.py:21-22, 125-127, 154); b10 dev: 24 IDs listed at :160-162 | **Yes** if the default `--per-batch 64` was used: 576 + 24 |
| Seed ranker (143) | per mode, `sha256("seeded-ranker-split/"+w)`, 13 % discovery, 13 % holdout (fit_selection.py:142-147) | No, pool not released |
| 100-well panel | development + confirmation (D/04_sector/evaluate.py:151-154; D/06_features/fit_edits.py:152-158) | No |
| Dual model (100) | `model["fit_ids"]` (D/06_features/dual_predict.py:150-157) | **Yes**: the IDs are inside dual-model.joblib (read as raw bytes) [checked]. 49 in b10, 51 in b11. List in the appendix |
| chart.pt / local.pt | `data.json` roles "fit"/"development" (D/05_detectors/prepare.py:93-107); `population.json` (fit_edits.py:155-158) | No |
| 500- or 622-well panel | disjoint from the dual model's wells (dual_predict.py:155-157) | No |
| Readers | 4 folds, `proof["models"][k]["fit"]` (D/08_reader/inference.py:95-97) | No |
| Final editors | `roles[w]["fold"]`, else fold -1 (E/editor.py:536). Only the `--1-` files are released = fitted on all labelled wells [inferred] | No |

**Consequence:** no training well can be proven unseen by the final editors, readers, chart.pt or local.pt.
**Least exposed pool [checked]:** b12 outside valdump, 315 wells, unseen by the encoder and outside every list recovered above.
32 of them are in our held-out split: DEV 15, CONFIRM 7, SEL 10 (RGB 15, '1' 9, P 5, RGBA 3).
The Aeterna repo also evaluated on many b12 wells outside valdump, but fitted only on valdump wells (validation-cohorts.json) [inferred].

## 5. Smallest runnable chain
Run each stage in its own process: `geometry`, `inference`, `model`, `prepare`, `features`, `residual`, `selection` and `scan` are different files under
the same name in different stages.

| # | Step | Device | Adapter to write |
|---|---|---|---|
| 1 | Maps: `fields()` (or `valdump` for its 100 wells) | GPU | load model.pt, loop over wells |
| 2 | `slab_curves()` with the guarded graph | CPU | supply graph.ipynb |
| 3 | `field_inference.trace(cached=None)` -> third | CPU | set `large.STATE["paths"]`, mean/scale from parameters.json |
| 4 | `seed_evaluate.trace()` | CPU | `engine.STATE["paths"]` |
| 5 | `detect` + `sensor_paths` + `replace` -> **graph** | GPU (or CPU) | 10-line loop |
| 6 | `view_cache.collect()` | GPU | load two nets |
| 7 | `windows`, `existing`, `paths`, `revise`, `evidence`, `export_queries` | CPU | replace `initialize()` |
| 8 | `combine()`, 4 readers, 2 tuned readers | GPU or CPU | pass net lists |
| 9 | density `fields()` | CPU | pass meta dict |
| 10 | **profile 66-120 and links** | - | rebuild, or a neutral fill |
| 11 | `Ensemble.decide()` -> first return value | CPU | build the in-memory capture |
| 12 | stage 11 on those lines -> detail_shift, detail_support | CPU | small |
| 13 | `geometry.reconstruct`, `join_interruptions`, official metric | CPU | drop the SHA check |

**Built-in test:** run steps 1-9 and 12 on a few TEST wells and compare every key with the published capture. The `graph` bytes, `x`, `grid`, `forecast` and
`base` should match exactly or nearly (GPU rounding).
**Cheap test for step 10:** on the published test captures, replace the 83 columns with neutral values, rerun the editors and count how many windows
change against the reference submission. No labels needed. It measures agreement, not score.

**Risks**
1. The 83 missing columns. With a stand-in, the validation score is that of a weakened system, not of the 0.8545 one.
2. Contamination: see section 4. A score on training wells can be too high by an unknown amount.
3. Four pickles need scikit-learn 1.6.1 [checked] and run third-party code when loaded: load them only on Kaggle with internet off.
4. Order and rounding matter (the notebook pins NumPy 2.1.3, SciPy 1.14.1, LightGBM 4.6.0, Numba 0.61.2). Small drifts can change tie-breaks.
5. `valdump` was written by Makumi's own inference code. The author used it as native maps (experiment.py:34-36), but equality with stage 01 `fields()` is not checked.
6. Which readers the author averaged on test wells is [inferred]; the published `reader_quality` can confirm it.
7. Every adapter step is new code; nothing here has been run.

## 6. Cost per stage
| Stage | Stated in code or comments |
|---|---|
| 01-07, 09-11 | not stated (the code prints elapsed time, but no log or receipt is released) |
| 08 | not stated; the driver expects two T4s (D/08_reader/inference.py:45-46) |
| Final editors | published notebook log: 1,000 test wells in 3,281 s on CPU with 4 workers |

## Appendix: the 100 wells in dual-model.joblib
```
c6fad4a3 c78c9f8b c7a2efec c94aff3b c9a4445a c9c04106 c9e08117 ca20858f caf80d19 cb50069d cb9d60b8 cbf0409d cc42597c cc91e351
cd2ee352 cd84d6aa cde07fa2 ce729c77 ce9bcbe9 cedfdb47 cf5c59a1 cf7c32ab cf8d49e9 d1181db5 d14e8583 d1886303 d18fe8d9 d23db9ad
d24fe310 d3321599 d3ba2cab d3bed513 d4235149 d4682ab6 d4ea7d3e d5013722 d52520e1 d5ae9dcd d62bd631 d6945140 d69d818a d6d21851
d7ac5f20 d83006eb d860b0da d952f793 da64c997 da661efc db097426 db5e71bc db714c54 dbe1dcea dc252a3c dc5e6615 dc838bad de1c26a0
de99bf6c deb253cd df0a15f9 e009cff2 e0ae1635 e0cfee54 e12c0de1 e2627d34 e2dcec12 e3b94175 e3d160f0 e4f3844b e4fa991a e503d96c
e5aed571 e5c7e41e e5da4e69 e644311c e6a0ba57 e6f1fb5f e7244e24 e79e4c49 e86f2f5f e8767fb3 e8868d41 e8d625a3 e8d75cef e98f1e79
e99a6688 e9c10d47 e9c5203e e9e61e1b ea863a14 ec2a61ac ec73ffb6 ed3fec4f ed50cb46 edf3f42a eecef499 ef1bb271 ef9d2908 efb8b4ca
efd7dd87 efe11692
```
