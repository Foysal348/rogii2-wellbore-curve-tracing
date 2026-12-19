# Public 0.8545 chain: status (2026-12-16)

`e23_chain_src.py` runs the public solution from the TIFF to the final curves with the author's modules unchanged.
**It reproduces the published captures on the 3 test wells checked, provided the encoder maps come from a T4.**
The 83 feature columns without released code are the main known deviation on any other well.

Tables: `e23_chain_check.csv` (every key), `e23_chain_final.csv` (final curves), both from the kernel `rogii2-e23-chain-verify`.

## 1. Against the published captures, from T4 maps

| | 0122b4c7 ('1') | 006edb3a (RGB) | 0176a9bf (P) |
|---|---|---|---|
| Detector views (stage 05) | identical | identical | identical |
| Parent graph: vertices shared (Jaccard) | 1.0 | 0.999977 | 0.999991 |
| Parent graph: Curve-PQ agreement | 1.0 | 1.0 | 1.0 |
| Identical candidates | 187 of 187 | 357 of 358 | 494 of 495 |
| Final row hash, published 83 columns | match | match | **no match** |
| Final agreement, published 83 columns | 1.0 | 1.0 | 1.0 |
| Final agreement, surrogate fill | 1.0 | 0.969 | 0.995 |
| Final agreement, mean fill | 1.0 | 0.932 | 0.956 |
| Final agreement, zero fill | 1.0 | 0.952 | 0.930 |

Key by key, when the published inputs go into each step:

| Keys | Exact share | Largest difference |
|---|---|---|
| tops, actions, global_ids, base, grid, overlap, x, forecast, rejection, profile 0-65 | 1.0 | 0 |
| mass_x, mass_values, detail_shift, detail_support | 1.0 | 0 |
| reader_quality | 0.9986 to 0.9991 | 4.9e-4 |
| fast_quality | 0.24 to 0.58 | 3.9e-7 |
| profile 66-120, links | no released code | filled (surrogate, mean or zero) |

- The two reader keys ran on a GPU in the author's run and on CPU here. On 0122b4c7 and 006edb3a the final hash matches with our own reader values.
- Stages after the capture (editors, stage 11, geometry) are exact: with the published capture as input the final hash matches on all 3 wells.
- 0176a9bf from the TIFF: three small differences are left that could break the hash (the graph vertex, the reader values, and the published 83 columns of one window taken from the nearest row). Which one does it is not known.

## 2. Why the parent graph did not match before

- The mismatch came from encoder maps computed on CPU. Agreement on 006edb3a: 0.885 (float32), 0.786 (emulated float16), 1.0 (T4).
- CPU and T4 maps are almost the same. On 21 wells, 80 to 95 % of the ink pixels are equal in float32 (largest difference 11 of 255 grey levels) and 96 to 98 % in emulated float16 (largest 2). The slab graph barely reacts (mean agreement 0.995 and 0.997).
- The first step that really differs is the **graph selector** (stage 01, `1select`). It chooses between near-duplicate versions of each curve with boosted trees and hard thresholds, so a tiny input change can swap the winner.
- The code is deterministic: the same maps gave the same graphs in two kernels.
- The stage-01 parent is "slab", not "ranked".

Ruled out as causes: image conversion, tiles, halo and batch size (the author's own `fields()` is used unchanged), mean and scale (read from `parameters.json`), policy values (asserted when the models load), sklearn (no version warning when the pickles load), fallback row (our code uses the seeds row if the sector stage changes nothing, as `04_sector/deploy.py:83-105` does).

**The last differing vertex** (`rogii2-e23-chain-vertex`). On 006edb3a and 0176a9bf exactly one graph vertex differs, by 1 px and by 25 px. Both first appear after stage 03 (seeds). That stage runs a small network on CPU, takes the strongest column per row and rounds (`03_seeds/seed_proposals.py`, `generate`). A near tie between two columns can give a jump of many pixels, and a value near .5 gives 1 px. So a small arithmetic difference between two CPUs or library versions would explain both. This fits, but it is not proven: the author's values before rounding are not published.

## 3. Development wells

`rogii2-e23-chain-cpu`: 32 of 32 wells, 0 failures. Maps and views come from a T4 (`rogii2-e23-chain-gpu`, 35 of 35 wells).

- `final/`, `final_mean/`, `final_zero/`: curves with the surrogate, mean and zero fill of the 83 columns.
- `cap/<id>.npz`: candidates and features in the format of `x_editors/infer.py`.
- `cache/graphs/`: parent graph after stages 1slab, 1select, 2fields, 3seeds, 4combined.
- `final*/<id>_sets.npz`: kept candidates after every editor stage. The trace equals the author's `decide()` on all 96 runs.

## 4. Measured time

| Step | Hardware | Measured |
|---|---|---|
| Maps + views, 35 wells (2,689 tiles, 936 windows) | 2xT4 | 4.33 min for the script |
| Maps | CPU, 4 threads | 3.2 to 3.3 s per tile |
| Views | CPU, 4 threads | 12.7 to 13.0 s per window |
| Everything after the views, 32 wells (887 windows), 3 fills | CPU, 4 processes | 53.3 min |

The CPU part takes 12.4 process-seconds per window: selector and field edits 4.5, seeds 2.5, sector 1.7, three fills with editors and geometry 2.2, slab graph 0.5, all other steps 1.0.

## 5. How much a graph mismatch matters

Curve-PQ against the labels after stage 04, for graphs built from slightly different encoder maps. Wells are from valdump, at most 26,000 rows; the public selector was trained on valdump wells, so only the differences count.

| T4 maps against | Wells | Mean change | 90 % interval over wells | Mean absolute change | SD over wells | Largest single well |
|---|---|---|---|---|---|---|
| float32 on CPU | 21 | -0.0002 | -0.0032 to +0.0028 | 0.0055 | 0.0085 | +0.019 (f1bc2c1e) |
| emulated float16 on CPU | 21 | -0.0031 | -0.0091 to +0.0022 | 0.0089 | 0.0162 | -0.052 (f3934b03) |

- The mean does not move measurably, but a single well can move by 0.02 to 0.05.
- This is the sensitivity to the encoder maps. It is **not** the error of the development curves, which come from T4 maps.
- Simulated noise of the same size (`rogii2-e23-chain-sens`) gave a similar spread: mean change -0.006 and -0.002 in two draws, largest single well -0.093.

On the same 21 wells, stage 03 (seeds) lowers the parent graph score by 0.024 (0.860 to 0.836, 90 % interval -0.049 to -0.005). One well causes about half of it (-0.264). The sector stage changed nothing on these wells. Later editors can drop the added curves, so the effect on the final score is not known from this.

## 6. Open points

1. **The 83 unreleased columns.** Filled, not computed. On 006edb3a the surrogate fill gives 0.969 agreement with the published curves.
2. **Only 3 test wells** were compared with published captures, none longer than 35,314 rows. Development wells go up to 198,469 rows.
3. **0176a9bf** does not match the final row hash (agreement 1.0), see section 1.
4. **Cause of the differing vertex** fits a near tie in stage 03 but is not proven.
5. **"slab" as stage-01 parent** is inferred from the match on the test wells; the author's gate result is not published.

Sources: `e23_chain_src.py` (chain), `e23_enc_src.py` (maps and noise), `e23_parent_src.py` (slab or ranked), `e23_vertex_src.py` (last vertex), entries `chain*` in `build_e23.py`.
