# PUSH_CHECKLIST: rogii2-e20-oracle-conf1

- experiment: E20 readout oracle (PLAN step 1), split_v1 CONFIRM, half 1 (~76 of 152 wells, sorted ids [1::2])
- what changes: v4 = (1) fix: S4 correlated jitter window min(30, n) (np.convolve "same" returned 30 values for segments < 30 rows; v3 crashed ~5-10 % of wells, Kaggle logs 2026-12-08); (2) split in 2 kernels (v3 measured 4.4-5.4 min/well on Kaggle: 152 wells > 12 h); (3) time guard 11.3 h + partial save of scores.csv / rows.csv every 10 wells. Rest = v3
- proven source (file:line): as v3 (readouts ECG 5th / 2nd-3rd postprocess.py:21-35 / 8th; windows() = E17 e17_src.py:28-41)
- measured vs guessed: per-well time measured (v3 logs); S1-S4 error levels and DP lambda 0.5 are guesses
- leakage check: no model, no old artefacts; DEV/CONFIRM GT only as GT
- open gaps: fix tested by unit test only (heat(), 5 scenarios, n = 1..300 rows), not a new local real-well run (user asked to push now); v3 real-well local run passed earlier
- smoke / local test: build OK, notebook syntax OK, split + half values checked in all 4 notebooks; heat() unit test passed
- expected run time: ~5.5-7 h (76 wells x 4.4-5.4 min); guard at 11.3 h
- success criteria: kernel finishes, 0 FAILED wells, gate S0 argmax >= 0.95, scores.csv / rows.csv saved
- user OK: yes, in chat 2026-12-08 ("৪ টা কার্নেল দে")
