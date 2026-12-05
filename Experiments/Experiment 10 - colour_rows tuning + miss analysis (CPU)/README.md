# Experiment 10: colour_rows tuning, filter, selector, adaptive threshold, miss analysis (CPU)

**Status (2026-12-04): BLOCKED. No results yet.**
- **sweep1 (k1–k5) is done.** It holds candidates for 20 configs × 90 wells: `Experiment Results/sweep1-k*`.
- **Round 2 v1 hung on Kaggle.** It used 4 kernels: `rogii2-e10-fit2`, `-adapt`, `-rich` and `-sel`, pushed at about 20:15.
  - **Bug in all four:** each Pool was forked before the worker functions were defined. `-adapt` shows `AttributeError: Can't get attribute 'stats'`. The lost tasks make `imap` wait forever (sel and rich stop at 86/90).
  - **`-fit2` also stalled** after the first line, at its first child LightGBM training. That ran while a Pool was alive. The cause is not confirmed.
  - **Needs a manual cancel of all 4 in the Kaggle web UI.** The CLI cannot cancel, and all 5 CPU slots are taken, so v2 cannot be pushed.
- **v2 fixes, tested locally** (fake input, `D:/DevCache/e10_local`, all four exit 0):
  - Every Pool is created after the functions it runs.
  - No Pool is alive while the child LightGBM trainings run.
  - The local `Local` pool now raises an error if a job function was defined after the pool was made. Before this fix, the local test could not catch the bug.

## Kernels (built by `build2.py`; v2 ready to push)
| kernel | what | inputs |
|---|---|---|
| `rogii2-e10-fit2` | 20 sweep1 configs: raw / label oracle / A1 / B (cross-fit, keeps 0.1–0.3), native metric, per-window rows. Match-oracle (perfect-filter) ceiling for the top 3 configs, 90 s cap per well | E7 + sweep1 |
| `rogii2-e10-adapt` | #51 per-well threshold: rel, relsq, q25 and z variants, clipped to 0.25–0.55, + B. Per-well oracle over variants | E7 + sweep1 |
| `rogii2-e10-rich` | #53: 15 new features (map, colour, neighbours, FIN agreement) + B, in groups. Also counts b12 wells (#52) | E7 + E9 cand |
| `rogii2-e10-sel` | #48: per-window and per-well selector FIN vs CR+B (LightGBM regression of the window score difference). Window and well oracles, composed via `clip_rows` | E7 + E9 cand |
| `rogii2-e10-miss` | miss causes for c5@0.15 (`e10_fit_src.py` miss mode, now with a 300 s cap per well and a progress line per well) | E7 + sweep1 |
| `e10_test_src.py` | E9 test kernel port for the chosen config (not built until a config passes) | |

## b12 (#52)
E7 trained on b01–b11 only (E7 log: 5,468-well pool, of which 4,638 were seen). So every b12 well except the 60 val wells was never used for training. The exact b12 count is printed by `-rich` (`b12_count.json`).
