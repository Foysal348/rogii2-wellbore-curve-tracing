# Experiment 15: instance embedding head (GPU) + embedding-aware colour_rows (CPU)

**Status (2026-12-07):** the full GPU run is done. The best decoder gives +0.007 raw over CR on the E7 maps, which is
below the +0.010 bar. Nothing submitted.

## GPU runs (Kaggle `hosen42/rogii2-e12-*`, the old slug)
- **What the model is:** the E7 recipe (EfficientNetV2-S U-Net, 500 wells × 26 epochs) plus an 8-dim embedding head
  trained with a discriminative loss on the GT curve ids. Builder: `Experiment Notebooks/Claude Notebooks/build_e12.py`.
- **smoke (v4):** 0.26 h, 0 failed.
- **full (v1):** 8.9 h on 1×T4 (train 4.9 h, val 0.4 h, test 3.7 h), 0 failed. Val and test outputs: prob maps
  (5.7 GB for test) and embeddings (2.8 GB).
- **Prob map cost:** with the E3final decoder on 90 val wells, E15 scores 0.6308 vs E7 0.6464 (−0.016; 35 wells win,
  55 lose). Adding the head costs a little segmentation quality.
- **Does the embedding separate curves?** On local b12 val wells, a nearest-centroid check per 1600-row window puts
  73–100 % of pixels on the right curve, against a 20–66 % majority baseline. Where two curves touch, it gets 60–94 %
  (smoke: 30–90 %).

## Decoder (`Decoder (CPU)/colour_rows.py`, all options off by default)
- **Regression check:** without the embedding the output is identical to the old colour_rows.
- **Options:**
  - `emb_w`: when several run clusters share a row, the choice costs `x distance + emb_w × ‖cluster embedding − running
    mean‖`.
  - `emb_veto`: no piece merge when the median embedding distance over the shared rows is > `emb_veto`.
  - `emb_r`: the embedding is looked up from another map's skeleton (nearest pixel ≤ r px).
  - `emb_split`: splits each colour layer into embedding tracks.

**Raw score with no filter, 44 local b12 val wells (`eval_smoke.py`):**

| decoder | map | score | vs CR on E7 |
|---|---|---|---|
| CR | E7 | 0.7124 | — |
| CR | E15 | 0.6917 | −0.021 |
| CR + emb (w20, veto 1.0) | E15 | 0.6973 | −0.015 |
| CR + E15 emb (w40, veto 1.0, r 2) | E7 | **0.7190** | **+0.0066**, CI90 [+0.0015, +0.0127] |
| CR + emb_split 1.0 / 1.5 / 0.7 | E7 | 0.62 / 0.67 / 0.53 | −0.09 / −0.04 / −0.18 |

- The best setup uses the E7 map with the E15 embedding. Its gain is DEV +0.0064 and CONFIRM +0.0070, with 28 wells
  winning and 14 losing.
- `emb_split` cuts curves into fragments: the curve count grows from 76 to 120–145, so the embedding is too noisy or
  drifts too much along the depth to define tracks on its own.

## Verdict so far
The embedding carries real signal, but the soft use only gives +0.007 raw, which is below the +0.010 bar. A decisive test
would be the E14 pipeline on 90 wells: cand with a CRE set, then filter B, then the selector.
