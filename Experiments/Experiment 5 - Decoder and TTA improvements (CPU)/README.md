# Experiment 5 — Decoder and TTA improvements (CPU)

**Status:** done on the E6 S0a maps (E4 EfficientNetV2 screen model, 200 wells × 6 epochs, flip-TTA). **Final decoder: E3 + MIN_TRACK 1200, ACCEPT 12, DX_BASE 90**: DEV 0.6572 (+0.076), CONFIRM 0.5522 (+0.093), all 0.6047 vs E3 default 0.5812 / 0.4597 / 0.5204. Not submitted.

## Idea
Tune the E3 Viterbi decoder and probability-level TTA on saved maps from the E1 epoch-43 U-Net (CPU only), with a DEV/CONFIRM
split against selection bias. Techniques #9–#16 come from ROGII-1 (8th/23rd place, public notebooks; see
`Write-up/ROGII2_consolidated_research.html` §12 and `Resources/ROGII1_public_notebooks/NOTEBOOKS.md`).

## Wells
The 90 wells of the E2 sampling (`train_curves_b12/b11`, `sample(n, random_state=0)`: 60 b12 + 30 b11).
DEV = first 30 b12 + first 15 b11 (tuning). CONFIRM = the other 30 b12 + 15 b11 (reported once per chosen config).
Note: E3 tuned on the first 30 b12 + **20** b11, so CONFIRM b11 ranks 15–19 were seen by E3 (5 of 45 CONFIRM wells).

## Phase 1 — maps (`p1_maps_src.py`, kernels `rogii2-e5-maps-k1..k5`, 18 wells each)
uint8 maps saved as `maps/<id>_v<k>.npz` + `manifest.csv/json`:
v0 original; v1 horizontal flip (flipped back); for the first 6 wells of each kernel (20 DEV + 10 CONFIRM):
v2 binary (gray, Otsu, black on white), v3–v6 mask-TTA (seed `int(id,16) ^ (0x9E3779B9*(m+1))`).
**Deviation:** the 2 blanked row bands (height U[8,32], image median colour) are drawn **per 1,024-row tile row**, not once
per image: 2 bands of ≤ 32 rows in a 50,000-row well would change < 0.2 % of the map (23rd place masked per crop).
Order: v0 for all wells, then v1, then the extra views; time guard stops new work with < 40 min left of 11.5 h.

## Phase 2 — decoder (`e5_decoder.py`) and evaluation (`p2_eval_src.py`, kernels `rogii2-e5-dec-*`)
`e5_decoder.py` = `e3_decoder.py` + optional switches, all off by default; with the defaults the output is identical to E3
(asserted on 6 synthetic wells with/without image in `e5_synthetic_test.py`, and on the real maps inside the kernels).
Options: #9 `EMIT_CAP`, `EMIT_KIND` (hard cap / log1p soft cap in the fill Viterbi), `LINK_PROB` cap|cauchy (bridge cost);
#10 `W_SLOPE`, `LAM`, `W_SMAG`, `SMAG_FILL`; #11 `WITNESS_LINK`, `WITNESS_FILL`; #13 `TEMP`, `TEMP_NEFF`;
#14 `W_INK`, `W_INKE`, `W_WIDTH`(+`WIDTH_GRAY_ONLY`); #15 `MIN_TRACK/ACCEPT/DX_BASE`, `REL_PMIN`, `REL_LEN`.
TTA (#12) is combined at the probability level before decoding. Each kernel writes `results.csv`, `per_well.csv`, `windows.csv`;
`e5_analyze.py` merges them, computes deltas vs `e3 default` on the same wells, the accept rule and the window oracle (#16).

Accept rule: DEV improves; CONFIRM, per-well median and p10 (all wells of the config) drop by at most 0.001.

## Phase 1 outcome (abandoned)
CPU maps were too slow; the 5 kernels were cancelled by the user after ~1 h: 58 wells with v0 only (44 DEV + 14 CONFIRM), no extra views.
Cancelled kernels' outputs do not mount through `kernel_sources`, so they were uploaded as dataset
`foysalemonshanto/rogii2-e5-maps-ep43-partial` (285 MB) for the early runs. Phase 2 decisions use E6 S0a (`val_prob` for 90 wells,
`val_views` v0–v6 for 30 wells: 20 DEV + 10 CONFIRM; S0a's mask bands are drawn once per image).

## Results (decision run: S0a maps, `Experiment Results/p2-s0a/`, kernels rogii2-e5-dec-a/b/d/e/f)
E3 default: DEV 0.5812, CONFIRM 0.4597, all 0.5204. Window oracle (#16), per 1,600-row window the best of all 70 variants:
DEV 0.733 / CONFIRM 0.624 / all 0.679; #15 alone 0.638 (before F). Decoder ceiling (E3 on the GT mask): all 0.772 (DEV 0.791).

| # | Best DEV config | DEV | CONFIRM | Δ DEV / Δ CONF | Decision |
|---|---|---|---|---|---|
| 9 robust emission | EMIT_CAP 5.6 (no cap) | 0.5815 | 0.4608 | +0.0003 / +0.0011 | passes the rule, negligible |
| 10 stiffer prior | LAM 3 (W_SLOPE, W_SMAG hurt −0.01 to −0.014) | 0.5806 | 0.4592 | −0.0006 / −0.0005 | reject |
| 11 two-witness | WITNESS_FILL tol 1.0 (WITNESS_LINK −0.019) | 0.5785 | 0.4576 | −0.0027 / −0.0020 | reject |
| 12 TTA (30 wells) | bin 0.25 + mask 0.25 | 0.6190 | 0.4746 | +0.010 / −0.011 | reject (flip=0 vs flip avg: +0.004 / 0.000, median −0.025) |
| 13 temperature | TEMP 0.75 (n_eff −0.0003) | 0.5811 | 0.4600 | −0.0001 / +0.0004 | reject |
| 14 ink | W_WIDTH 2 (p10 −0.028); gray-only width / W_INKE ≤ +0.001 | 0.5830 | 0.4634 | +0.0018 / +0.0037 | reject (all-image width) |
| 15 spurious | MIN_TRACK 1200, ACCEPT 12, DX_BASE 90 | **0.6572** | **0.5522** | **+0.076 / +0.093** | **accept** (median +0.10, p10 +0.066) |
| combo | MT 1200, DX 60 + EMIT 5.6 + gray width 2 + INKE 1 | 0.6562 | 0.5534 | +0.075 / +0.094 | ≈ #15 alone (+0.002 at DX 60); not adopted |

DX_BASE 60–90 is a plateau (MT 800/1200 × DX 60/90 all DEV 0.650–0.657); the gain is fewer spurious (−0.9/window) and fewer missed (−0.18).
REL_PMIN/REL_LEN filters: ≤ +0.005.

Early ep43 run (58 wells, `Experiment Results/p2-early-ep43/`) gave the same picture: #15 +0.052 DEV / +0.059 CONFIRM; #10, #11 hurt; #9, #13 ≈ 0.

## Key lessons
- On real maps the decoder loses mostly to spurious short chains and over-strict linking: much looser x tolerance (DX_BASE 15 → 60–90) plus
  a long MIN_TRACK is worth +0.08–0.09; the remaining oracle headroom (0.68) and the GT-mask ceiling (0.77) say linking choices still matter.
- ROGII-1 decoder tricks (robust emission, stiffer priors, two-witness, temperature) do not transfer: our emissions are not the bottleneck.
- Probability-level TTA (mask, binary, flip) gives no reliable gain on 30 wells.
- Cancelled Kaggle kernels keep files but cannot be attached as kernel_sources.

## Kernel failures
- rogii2-e5-dec-a..d-early v1: maps found 0 (cancelled map kernels do not mount) → re-pushed v2 against the uploaded dataset, OK.
- Local test once wrote 3 csv files into the unrelated `D:\kaggle\working` (moved out; local output now goes to `p2_out`).

## Re-scoring the E6 screens with the final decoder (`rogii2-e5-dec-r1`, `Experiment Results/rescore-e6-r1/`)
MIN_TRACK 1200, ACCEPT 12, DX_BASE 90 on each run's `val_prob`. 85 of 90 wells (40 DEV + 45 CONFIRM): 5 DEV b12 wells failed because
of a bug in the identity check in re-score mode (it compared E5 defaults with the first config, which was not the default). Fixed for
later batches. Deltas are against mean(S0a, S0b) on the same wells.

| Run | DEV | CONFIRM | median | missed | spurious | Δ DEV | Δ CONF | Δ median |
|---|---|---|---|---|---|---|---|---|
| S0a | 0.6609 | 0.5522 | 0.5756 | 1.83 | 1.87 | +0.008 | +0.009 | +0.007 |
| S0b | 0.6447 | 0.5337 | 0.5797 | 1.90 | 2.13 | −0.008 | −0.009 | +0.011 |
| S1 | 0.6631 | 0.5683 | 0.5771 | 1.80 | 1.88 | +0.010 | +0.025 | +0.009 |
| S2 | 0.6364 | 0.5394 | 0.5452 | 1.92 | 1.95 | −0.016 | −0.004 | −0.023 |
| S3 | 0.6481 | 0.5476 | 0.5828 | 1.87 | 2.00 | −0.005 | +0.005 | +0.014 |

Seed noise floor (S0a vs S0b): ±0.008 DEV, ±0.009 CONFIRM.
