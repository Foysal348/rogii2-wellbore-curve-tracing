# ROGII 2 curve tracing: independent second opinion wanted (2026-12-04)

Competition: https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing — trace every log curve in tall well-log
raster images as polylines. Metric Curve-PQ: per 1600-row window, Hungarian matching with 4 px tolerance; fragmenting one
curve inside a window is very costly; spurious curves cost too. Public LB = 30 % of 1000 test wells, private = 70 %.
Deadline 2026-12-20. Kaggle 2×T4, 12 h, no internet in runs. Leaders ≈ 0.905; we are at **0.6942**.

## Our pipeline and measured facts
- E7: EfficientNetV2-S U-Net (pretrained), 500 wells/epoch × 26 epochs over b01–b11, thin 1-px GT + decoy + photometric
  aug → curve probability map. Its own Viterbi decoder: local 0.646, LB 0.6463 (local ≈ LB for decoder changes).
- E9-B (best, LB 0.6942): same maps → "colour_rows" grouping (skeleton → k-means ink colours in Lab → per-colour anisotropic
  grouping → one x per row → merge pieces of one ink; merge 10 px same ink / 5 px other ink) → LightGBM curve filter
  (26 features: length, coverage, prob stats, ink, jaggedness, duplicate overlap with a longer curve) retrained on our
  90 validation wells. Local 0.732 → LB 0.6942. Learned-filter gains are overestimated locally by 0.04–0.06.
- Ceilings: the model's mask with PERFECT grouping (every mask pixel gets the nearest GT curve id) scores 0.85–0.91
  locally; mask recall ≈ 1.0. GT mask + our decoder 0.811, thin GT 0.851. **The loss is in instance grouping**, worst in
  dense windows (>8 curves within ~50 px: 0.45–0.59 in every variant). 48 % of curves are black; touching GT curves differ
  in ink 87 % of the time. GT curves are functions of depth (never go up).
- Misses of colour_rows (hold-out): merged with another curve 29 %, not produced 18 %, fragmented 15 %.
- Training screens (11 GPU runs, 200 wells × 6 epochs) are all within seed noise (~0.016).

## New facts from the Kaggle forum / notebooks (2026-12-04)
- The training mask PNGs carry a separate id per curve (values 0, 1, 2, …); we use them only as curve/not-curve.
- Host (topic 760111): a curve that leaves its track and re-enters on the other side is ONE curve (wrap-around).
- Public notebook mufasasimon/rogii-u-net-pixel-embeddings (LB 0.5999): ResNet34 U-Net + 6-d pixel embedding trained on
  the mask ids (pixels outside the zone ignored); row-run chains merged by mean embedding. Another public notebook with
  an embedding model + weak-curve pruning reports LB 0.6818. No public notebook above 0.69; 4 teams ≥ 0.90.

## Candidate next steps (from a literature/GitHub search)
1. Add an instance-embedding head (discriminative loss, De Brabandere 2017 / LaneNet; SpatialEmbeddings-style x,y,colour
   concat) + tangent/crossing auxiliary heads (cf. crossing-aware ECG digitisation, CEUR Vol-4346 p16) to the U-Net;
   retrain (~7.5 h GPU); cluster skeleton pixels per window with one-x-per-row splitting; keep colour_rows + filter as
   fallback/hybrid.
2. Replace the "merge pieces" step with a row-wise min-cost-flow tracker + learned LightGBM piece linker (CPU only).
3. CondLaneNet-style row-wise instance head (start-point heatmap + per-instance row softmax), 1–2 weeks, risky.
4. Mask2Former/LineFormer-style query instance segmentation per tile.

## Questions
1. Which of these (or something else) is most likely to close 0.69 → 0.85+ in 16 days with 2×T4?
2. What would leaders at ~0.90 most plausibly be doing differently?
3. Any risk that a change raises public but lowers private LB, and how to guard against it?
4. Concrete design details for the embedding approach on 1-3 px lines in very tall images (crop size, embedding dim,
   loss weights, clustering per window, linking across windows).
Please separate confirmed facts from guesses and cite sources you actually opened.
