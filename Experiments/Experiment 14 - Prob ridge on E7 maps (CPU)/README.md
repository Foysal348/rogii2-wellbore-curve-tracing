# Experiment 14: prob ridge in colour_rows, on the E7 maps (CPU)

**Status (2026-12-06):** ran on Kaggle (hosen42, CPU) on the E7 maps. **Result: NO.** The gate fails and the selector does not beat E10. Test kernels not run; nothing submitted.

## Idea
colour_rows reads curves from the skeleton of the thresholded mask. Where two curves touch, the mask merges them into one
blob and the skeleton keeps a single centre line, so one curve loses its points.

The change adds the row-wise ridge of the probability map to the skeleton:
- the ridge is the set of local x-maxima per row, after a sigma-1 horizontal smoothing, with prob >= 102;
- in code it is `colour_rows.ridge(prob, 102)`, passed as `extra=` to `colour_row_curves`;
- everything else in colour_rows is unchanged.

## Evidence so far (host U-Net maps, 80 b12 wells: val40 / hold40)
**Where GT pixels are lost.** Share of GT pixels within 3 px of each stage:

| stage | val40 | hold40 |
|---|---|---|
| mask | 0.975 | 0.952 |
| skeleton | 0.930 | 0.889 |
| colour_rows points | 0.893 | 0.842 |
| skeleton ∪ ridge | 0.956 | 0.933 |

**Grouping is not the bottleneck.** Oracle cut + relink of our own points gives no gain: base 0.764 → 0.768 on val40 and
0.685 → 0.684 on hold40.

**Score with the filter retrained cross-fit, keep 0.15:**

| split | CR | CR + ridge |
|---|---|---|
| hold40 | 0.6275 | 0.6488 |
| val40 | 0.7292 | 0.7532 |

Paired gain +0.023, CI90 [+0.011, +0.035], P(gain) 0.999.

**Public LB (host maps).** c5_k20 scored 0.6474 and c7_k15 (ridge) scored **0.6663**, a gain of +0.019 against +0.021
predicted locally. Kernel: `hosen42/rogii2-crows-ridge`.

## Kernels (account foysalemonshanto; they need `rogii2-e7-full`)
Built with `python build_nb.py`, `python build_nb.py test` and `python build_nb.py sel`.

| kernel | what | inputs |
|---|---|---|
| `rogii2-e14-cand-k1..k3` | per val well: CR (E9 colour_rows c5), CRR (CR + ridge) and FIN, with features, labels and c5 probabilities. Logic of `e9_cand_src.py` | E7 |
| `rogii2-e14-fit` | CR vs CRR: raw, oracle, A1 (c5 filter) and B (retrained cross-fit DEV ↔ CONFIRM). Writes `gate.csv`, a paired gate per keep | e14-cand |
| `rogii2-e14-sel` | the E10 selector (`e10_sel_src.py`, unchanged logic) with CR replaced by CRR. Compare its `per_well.csv` with E10 `r2-sel/per_well.csv` | E7 + e14-cand |
| `rogii2-e14-test-k1..k5` | test: CRR + filter B retrained on the 90 wells' CRR, keep 0.15. Port of E9 test2 | E7 + e14-cand |

## Run order and decision rule
1. Run the 3 cand kernels in parallel.
2. Run `fit` and `sel`.
3. Build test kernels only if `fit` gate B_CRR vs B_CR is SUBMIT **and** `sel` beats E10 sel_win m0.05 (0.7460) on both
   DEV and CONFIRM.
4. If both pass, a selector-test port (E10 `seltest` with CRR) is the next step. It is not written yet.

Rule: gain ≥ 0.010, CI90 lower bound > 0, P(gain) ≥ 0.95, no split drop. Expect the LB gain to be below the local gain;
filter gains are overestimated by about 0.04.

## Local test (2026-12-05, Mac, PASSED)
- Setup: host maps standing in for E7 maps, `E9_LOCAL=1` / `E10_LOCAL=1` (serial).
- 27 wells: shard 0 of the cand kernel, all DEV + CONFIRM.

**What ran:**
- **cand:** 27/27 wells, 0 failed, 0.11 h.
- **fit:** wrote `results.csv`, `per_well.csv` and `gate.csv`.
- **sel:** all policies ran, and the window/metric alignment was ok in 27/27 wells.
- **test:** 3 wells, 0 failed, shard_A1 and shard_B written.

**Numbers.** They come from the host maps and 27 wells, so the filters are trained on about 1,000 curves; use them only as a
plumbing check.

| comparison | delta | DEV | CONFIRM |
|---|---|---|---|
| B_CRR vs B_CR, keep 0.15 | +0.019 | +0.040 | −0.007 |
| A1_CRR vs A1_CR, keep 0.10 | +0.020 | | |

- **Oracle:** CRR 0.711 vs CR 0.692.
- **Selector:** it picked almost no FIN windows with these small training sets (sel_win m0.05 0.6748 vs CRB 0.6743).
- The real decision needs the 90-well run on E7 maps.

## Kaggle run on E7 maps (2026-12-06, 90 val wells, kernels `hosen42/rogii2-e14-*`)
cand: 90/90 wells, 0 failed. Outputs of fit and sel below.

**Filter B (retrained cross-fit):** the gain is small and the gate says NO at every keep.

| keep | B_CR | B_CRR | delta | CI90 | P(gain) |
|---|---|---|---|---|---|
| 0.10 | 0.7319 | 0.7376 | +0.006 | [−0.002, +0.012] | 0.90 |
| 0.15 | 0.7323 | 0.7356 | +0.003 | [−0.003, +0.010] | 0.82 |
| 0.25 | 0.7252 | 0.7311 | +0.006 | [−0.002, +0.013] | 0.90 |

- Filter A1 (c5 filter, not retrained): +0.006 to +0.009, CI90 above 0, but below the +0.010 bar. A1 also looked better
  than B locally in E9, yet B won on the LB, so A1 is not used for the decision.
- Oracle: CRR 0.7574 vs CR 0.7530 (+0.004). On host maps it was +0.019.

**Selector (E10 logic, CR replaced by CRR):**

| policy | all | DEV | CONFIRM |
|---|---|---|---|
| E10 sel_win m0.05 (reference) | 0.7460 | 0.7852 | 0.7068 |
| E14 sel_win m0.05 | 0.7442 | 0.7809 | 0.7075 |
| E14 sel_win m0.0 | 0.7484 | 0.7875 | 0.7093 |
| E14 oracle_window | 0.7668 | 0.8080 | 0.7256 |

The chosen policy (m0.05) drops on DEV. m0.0 is higher on both splits, but picking it after seeing the result is
selection on the validation set, and the margin (+0.002) is far below the 0.04 local-vs-LB optimism.

**Why the gain shrank:** the ridge helped host maps by +0.02, but on E7 maps only by about +0.004. A likely reason is that
E7 is trained on thin GT (S5), so its skeleton already sits on the ridge and few GT pixels are lost there.

**Decision:** stop E14. Do not build the test or selector-test kernels.
