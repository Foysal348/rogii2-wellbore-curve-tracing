# PUSH_CHECKLIST: rogii2-e21-sel-dry

- experiment: E21 SEL decoder choice, GPU dry-run (PLAN step 2 timing + 5a check)
- what changes: same notebook as rogii2-e21-sel (built from build_e19.py notebook cells), only E21_SEL_N=3 and E21_GUARD_H=0.25 (new mode "sel-dry" in build_e21.py). Uses the trained E19 v2 checkpoint best_w2_ema.pth (kernel rogii2-e19-train output)
- proven source (file:line): grid = E3 DEFAULTS + E5 combo_configs.json + E6_FINAL; readouts = ECG 8th top-k, ECG 5th argmax, E20 e20_src.py:73 cut 0.08; other cut values and MT 1600 / DX 120 = guess (grid edge)
- measured vs guessed: s/well on GPU is what this run measures; full-run time is a guess until then
- leakage check: E19 trained on split_v1 TRAIN only; runs on SEL wells only; no DEV/CONFIRM; no old artefacts
- open gaps: none for a dry-run; full SEL run size set from this timing
- smoke / local test: CPU smoke COMPLETE (end-to-end); local sel_test.py on 3 real SEL wells PASS; notebook built (9 cells), ENV cell checked
- expected run time: ~15-25 min (0.25 h guard + startup)
- success criteria: no error; checkpoint loads; grid csv + readout csv + e21_choice.json written for 3 wells; seconds per well (map / decode / tracer) printed
- user OK: yes, in chat 2026-12-09 ("ওকে") for the GPU dry-run
