# PUSH_CHECKLIST — rogii2-e19-train-smoke v3

- experiment: E19 v2 conditioned per-curve tracer, smoke (3 epochs, 2 x T4)
- what changes: vs v2 push only [E19-fix2]: LossWrap buffers mean5/std5 created on the net's device (v2 failed: DataParallel found a CPU buffer)
- proven source (file:line): heatmap codec/loss ECG 5th (ECG_digitization_for_ROGII2.md line 18, codecs.py); 5-ch target/others input ECG 7th (line 20); 3-class aux ECG 9th (line 22); B/W scanner sim ECG 8th (line 21); model/loop = E11/E16 notebook
- measured vs guessed: guide corruption measured (rogii2-e19-guide-stats v1, 90 wells); test mode shares measured (EDA); guessed: others-hole rate formula, off-shift 5-20 px, B/W sim ranges
- leakage check: ImageNet start, no E11 weights; DEV/CONFIRM from split_v1, removed from training pool (log: train 5409 | DEV 152 CONFIRM 152 | SEL 200)
- open gaps: real Curve-PQ on DEV/CONFIRM needs the tracer inference kernel (not built); DataParallel path not testable locally (CPU only)
- smoke / local test: CPU test passed after fix: unguided within4px 0.03 -> 0.78 in 8 steps, empty label finite, guide zero-effect at step 0, BN eval drop explained
- expected run time: ~3 x 520 s + ~15 min setup/val = ~45 min (v1 smoke 520 s/epoch); guard 1.5 h
- success criteria: no error; RAM flat; epoch time logged; raw unguided within4px rises each epoch; per-kind numbers present; DEV ~ CONFIRM
- user OK: yes, user said "ওকে" in chat 2026-12-07 after seeing this checklist
