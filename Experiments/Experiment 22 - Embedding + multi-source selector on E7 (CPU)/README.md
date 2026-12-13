# Experiment 22: embedding + multi-source window selector on E7 maps (CPU, 2026-12-13)

**Path:** old (E7 maps + E15 embedding). This is NOT split_v1. The user allowed old artefacts for this run in chat on
2026-12-13 ("হ্যাঁ, চালাও (CPU)"), under CLAUDE.md §5. Owner: hosen42. CPU only.

## What changes vs E10 (LB 0.7221)
- **New source CRE:** colour_rows with the E15 instance embedding (`colour_rows.py`, options `emb_w=40, emb_veto=1.0, emb_r=2`).
  - Without embedding, the code gives the same output as the old code (checked on 3 wells).
- **One window selector per source:**
  - Sources: CR, CRR (prob ridge, E14), CRE.
  - Each selector predicts S_FIN − S_source per 1600-row window (LightGBM, cross-fit DEV ↔ CONFIRM).
- **k-way rule:**
  - Pick the source with the lowest prediction.
  - Use FIN if that prediction is > thr.

## Kernels
| kernel | job |
|---|---|
| `hosen42/rogii2-e22-cand-k1..k3` | CRE candidates on the 90 val wells |
| `hosen42/rogii2-e14-sel-cr` | selector on CR; reproduces E10 (0.7457 vs 0.7460) |
| `hosen42/rogii2-e22-sel-cre` | selector on CRE |
| `hosen42/rogii2-e22-test-k1..k5` | 1000 test wells, 200 per shard; writes 6 policies |

## Val results (90 val windows; filters and selectors cross-fit)
| policy | sources, thr | all | DEV | CONFIRM | vs E10 |
|---|---|---|---|---|---|
| E10 | CR, 0.05 | 0.7459 | | | 0 |
| CRE | CRE, 0.05 | 0.7504 | 0.7879 | 0.7130 | +0.0045, CI90 [−0.002, +0.011] |
| K3 | CR + CRR, 0 | 0.7519 | 0.7890 | 0.7147 | +0.006 |
| K4 | CR + CRR + CRE, 0 | 0.7536 | | | +0.0077 |
| K3E | CRE + CRR, 0 | 0.7552 | | 0.7214 | +0.0093 |
| CRE0 | CRE, 0 | **0.7566** | 0.7951 | 0.7182 | **+0.0107**, CI90 [+0.005, +0.017] |

**Other numbers:**
- CRE + filter B: 0.7412. CR + filter B: 0.7323.
- Window oracle with the 4 sources: 0.787.
- Threshold 0 for CRE0 was picked after seeing the results, so the gain is mildly optimistic.

## Test run
**Run:**
- 1000/1000 wells, FAILED 0.
- 1.8–2.2 h per shard, 145 s per well on average.
- One well (4190dbdf) hit the 900 s selector cap and used FIN for the whole well.

**FIN windows per well (mean):**

| E10 | CRE | K4 | K3E | K3 | CRE0 |
|---|---|---|---|---|---|
| 6.0 | 5.7 | 8.5 | 9.3 | 9.7 | 12.3 |

**Merge:** `Claude Notebooks/merge.py`
- Concatenates the shards.
- Rounds every coordinate to an integer. Window-boundary points are interpolated floats, and the format needs whole numbers; this
  moves points by ≤ 0.5 px, well inside the 4 px tolerance.
- All 6 files pass `validate_submission.py`.

## LB
| policy | val all | LB |
|---|---|---|
| CRE0 | 0.7566 | 0.7304 |
| K3E | 0.7552 | **0.7348** |
| K4 | 0.7536 | 0.7318 |
| K3 | 0.7519 | 0.7334 |
| CRE | 0.7504 | 0.7224 |

Team best before E22: 0.7355 (E14 mix, Foysal). E10 on E9-B: 0.7221.

**Reading:**
- No policy beats 0.7355. Best: K3E 0.7348 (−0.0007). Fails the submit rule (+0.01).
- **Threshold 0 is the gain, not the embedding.**
  - Same CRE source: CRE m0.05 0.7224 vs CRE0 0.7304, so thr 0 gives +0.008.
  - Same rule: K3 (no embedding) 0.7334 vs K3E 0.7348, so the embedding gives +0.0014.
  - CRE m0.05 (0.7224) ≈ E10 (0.7221).
- Val ranks CRE0 first, but LB ranks it 4th. On val, CRE0's +0.0107 came partly from picking thr 0 on the same wells.
- Local overestimates LB by 0.016–0.028 here, about as in E10/E14.
- Next: apply the k-way rule with thr 0 (K3 or K3E) to the E14 mix (E11-FIN instead of E7-FIN). This needs access to
  `rogii2-e11-infer` / `rogii2-e14-mix`.

## Files
- `Claude Notebooks/`: build script `build_e22.py`, kernel sources, `merge.py`, `PUSH_CHECKLIST.md`.
- `Experiment Results/`: selector results and windows, test logs.
