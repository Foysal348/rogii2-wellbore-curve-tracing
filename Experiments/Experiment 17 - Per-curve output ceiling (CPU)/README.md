# Experiment 17 — Per-curve output ceiling (CPU, GT only)

**Status:** done 2026-12-06. Kernel `rogii2-e17-ceil`: 90 E5 val wells, 0 failures, 67 min. Results in `Experiment Results/v1/`.

**Question:** suppose a model outputs each curve separately as one x per row. How much score is lost to output stride, x error, a cap of K curves per window, crop breaks, and identity swaps where two curves touch?

**Reference:** E8 T0b scores 0.851 overall and 0.588 on >8-curve windows. That is thin GT decoded by our current linking decoder.

| config | all | 1 | 2 | 3-4 | 5-8 | >8 |
|---|---|---|---|---|---|---|
| exact | 0.9999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| s2q2 | 0.9957 | | | | | 0.9998 |
| s4q4 (stride 4, x quantised to 4 px) | 0.9817 | 0.989 | 0.988 | 0.990 | 0.995 | 0.999 |
| s8q8 | 0.9110 | | | | | 0.971 |
| s4, 1 px error | 0.9815 | | | | | 0.999 |
| s4, 2 px error | 0.9669 | | | | | 0.975 |
| s4, 4 px error | 0.8521 | | | | | 0.791 |
| K8 / K16 / K32 slots | 0.955 / 0.982 / 0.982 | | | | | 0.845 / 0.997 / 0.9995 |
| breaks every 512 / 256 rows | 0.9816 / 0.9813 | | | | | ~0.998 |
| swaps at touch 10 / 30 / 50 % | 0.912 / 0.884 / 0.873 | 0.989 | 0.979 | 0.920 | 0.894 | 0.807 / 0.762 / 0.746 |
| realistic guess (s4, 2 px, K32, 10 % swaps) | **0.8958** | 0.975 | 0.966 | 0.901 | 0.873 | 0.778 |

## Conclusions
- A per-curve output has a ceiling of about **0.98** at stride 4. Our decoder's ceiling is 0.851. On dense windows the gap is 0.999 vs 0.588.
- Breaks at crop borders cost nothing, so crop-wise tracing with no stitching is fine.
- Slots: K=16 is enough.
- What matters:
  - **x error must stay ≤ 2 px.** At 4 px the score falls to 0.85.
  - **Identity at touching points.** Even 10 % swaps cost 0.07 overall and 0.19 on dense windows.
- Design: the tracer needs (x, slope) momentum through crossings, "others" conditioning, and a stride-4 or finer output with a 1–2 px error target.
