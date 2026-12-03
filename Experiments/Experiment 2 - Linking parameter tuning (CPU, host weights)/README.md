# Experiment 2 — Linking parameter tuning (CPU)

**Status:** done (v1, 2026-11-28, `foysalemonshanto/rogii2-e2-linking-sweep`). **Best:** 0.5106 on 60 b12 + 30 b11 (b12 0.4958, b11 0.5403) vs host linking 0.4953. Not submitted.

## Idea
Tune the host's skeleton + greedy linking parameters on cached probability maps, on CPU (no GPU quota).

## Method
- Weights: despite the folder name, the log shows `unet_ep43.pt` from E1 full_11h50 (not the host weights). "host" below means the host's *linking parameters*.
- Probability maps for 60 b12 + 30 b11 wells on CPU (23,805 s), then stage A (skeleton, per threshold) and stage B (linking) for one-at-a-time variants and a combination. Scored with the official metric.

## Versions and runs
| Config | all | b12 | b11 | pairs | missed | spurious |
|---|---|---|---|---|---|---|
| host params | 0.4953 | 0.4838 | 0.5182 | 1.90 | 2.48 | 1.42 |
| DX_BASE 60 | 0.5031 | 0.4918 | 0.5256 | 1.90 | 2.49 | 1.29 |
| THRESHOLD 0.25 | 0.5008 | 0.4875 | 0.5273 | 1.93 | 2.45 | 1.45 |
| combo, THRESHOLD 0.35 (best) | **0.5106** | 0.4958 | 0.5403 | 1.93 | 2.46 | 1.33 |

MIN_TRACK, GAP_MAX, DX_SLOPE, COL_MAX and ABOVE never beat the host values. Best params in `Experiment Results/v1/best_linking_params.json`. Total 7.76 h CPU.

## Key lessons
- Linking parameters give +0.015; missed curves stay at ~2.46 per well. The gain is the size of selection noise.
- The probability maps were not saved, so E3 had to recompute them (~4 h). Always save prob maps.

## Next steps
Done in E3 (new decoder). Re-tune THRESHOLD/DX_BASE on E4 maps.

Folders:
- `Experiment Notebooks/Claude Notebooks/` — notebooks written by Claude (user does not edit)
- `Experiment Notebooks/GPT Notebooks/` — GPT notebooks/zips placed by the user for Claude to read
- `Experiment Results/` — notebook + output zip downloaded after each Kaggle run
- `Experiment Review/` — zip bundles prepared for GPT review
