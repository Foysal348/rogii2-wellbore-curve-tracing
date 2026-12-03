# Experiment 3 — Viterbi curve decoder

**Status:** done (v1, CPU kernel `foysalemonshanto/rogii2-e3-decoder-eval`, E1 ep43 weights). **Best:** 0.5945 on 30 b12 + 20 b11 vs host E2-tuned 0.5597 (+0.035). Not yet submitted.

Caveats: the combo is the best of 14 configs scored on the same 50 wells (selection bias), so confirm on new wells. The 50 wells are the first 30 b12 + 20 b11 of the E2 sample, so 0.5597 is not comparable with E2's 0.5106 (90 wells). The probability maps had to be recomputed on CPU (~4 h) because E2 did not save them.

## Idea
Replace the host's skeleton + greedy linking with a decoder built for y-monotone curves: one x per row, global (Hungarian)
linking with slope continuity so crossings keep their identity, and gaps re-traced through the probability map.

## Method (`Experiment Notebooks/Claude Notebooks/e3_decoder.py`, `curves_from_prob(prob_uint8, image, **params)`)
1. **Runs**: threshold (0.35), horizontal runs of every row (numba).
2. **Segments**: runs tracked row to row; a segment continues only while the overlap is one-to-one, so it ends at every
   merge/split. Short pieces that start at a merge and end at a split (the shared part of a crossing) are dropped.
3. **Linking**: 3 rounds (gap ≤ 40, 400, 2000 rows). Cost = mean slope-extrapolation error of both ends / tolerance
   (8 + 0.04·gap) + gap + colour distance + (1 − mean probability along the straight bridge) + slope difference.
   Min-cost assignment with a reject option, per connected block of the candidate graph (top-6 candidates per end).
   Chain-level end slopes (fit over 30 rows) are recomputed between rounds.
4. **Bridging**: every gap ≤ 600 rows is re-traced by a banded Viterbi (x state, penalty on deviation from the bridge
   slope, capped −log p emission); filled if ≤ 25 rows or mean p ≥ 0.25 along the path, otherwise left as a `null` gap.
5. **Output**: MIN_TRACK 100 covered rows, longest 300, `approximate_polygon(1.0)`, safe split at 1.9 M px.
   The zone is not used (test has no zone).

Files: `e3_decoder.py`, `e3_synthetic_test.py` (synthetic wells: crossings, gaps, dashes, blobs, noise),
`host_linking.py` (host stage A/B copied from E2), `e3_eval_src.py` + `build_nb.py` → `e3-decoder-eval.ipynb`.

## Versions and runs
| Version | Change | Data | Host (E2-tuned) | E3 |
|---|---|---|---|---|
| synthetic | 20 wells, 4–8 curves, 8000×700 | local | 0.469 (pairs 2.73, missed 3.07, spurious 0.86) | 0.900 (pairs 5.77, missed 0.03, spurious 0.62) |
| v1 default | ACCEPT 5, DX_BASE 8, MIN_TRACK 100 | 30 b12 + 20 b11 | 0.5597 (b12 0.5795, b11 0.5301; pairs 1.87, missed 2.06, spurious 1.17) | 0.4986 (spurious 4.82) |
| v1 combo (now defaults) | ACCEPT 8, DX_BASE 15, MIN_TRACK 400 | same | same | **0.5945** (b12 0.6273, b11 0.5454; pairs 2.43, missed 1.51, spurious 2.31) |

Decode time on Kaggle CPU (one process, image loading excluded): E3 11.0 s/well (max 29.7), 14.5 s per 100k rows;
host stage A+B 31.1 s/well (max 255). Single-variant results are in `Experiment Results/v1/eval.csv`: MIN_TRACK 400 (+0.054),
DX_BASE 15 (+0.039), ACCEPT 8 (+0.011) helped; the threshold barely matters; no Viterbi fill (FILL_MAX 0, −0.018),
no colour (−0.023), ACCEPT 3 (−0.037) hurt.

## Key lessons
- E3 finds more curves (missed 2.06 -> 1.51, pairs +0.55) but on real maps it produces many short spurious chains: MIN_TRACK
  400 and looser linking were needed. Spurious (2.3 vs host 1.2) is now the main thing to fix.
- Viterbi gap filling and colour both help on real wells.

## Next steps
- Second grid around the combo (MIN_TRACK 600/800, DX_BASE 25, ACCEPT 12); a spurious filter (mean prob, width, colour);
  then a (x, slope) Viterbi for whole chains if crossings remain the main loss.

## For E4
Run the E3 decoder next to host linking in the E4 inference and save the val/test probability maps, so E3 can be re-tuned on E4 maps on CPU.
