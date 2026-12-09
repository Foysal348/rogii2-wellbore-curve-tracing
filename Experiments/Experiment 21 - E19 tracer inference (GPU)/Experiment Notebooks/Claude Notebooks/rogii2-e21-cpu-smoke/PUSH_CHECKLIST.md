# PUSH_CHECKLIST: rogii2-e21-cpu-smoke

- experiment: E21 E19 tracer inference, CPU smoke (PLAN step 2, path only)
- what changes: new inference notebook built on the E19 training notebook (cells 2, 4, 6 verbatim + cell 10 up to the net; only change: dev = cuda if available else cpu). New: e21_tracer.py (aux ink map on 512 tiles, E3 + E6_FINAL guides = baseline, per-curve tracer crops along each chain, top5 / argmax readout, E20 to_poly), validation on 2 DEV/CONFIRM wells, 1 test well + submission zip
- proven source (file:line): net / normalise = build_e19.py:142-198; readouts = E20 e20_src.py readouts (ECG 8th top5, 5th argmax); to_poly = E20; E3 decoder + E6_FINAL = E19 notebook cell 6; submission writer = E11 infer cell 27
- measured vs guessed: local oracle (GT guides + GT heatmap) on 12 real DEV/CONFIRM b12 wells: top5 0.9900 / argmax 0.9898 / top5_cut 1.0000 (after [E21-fix1] adaptive crop rows so steep curves stay in the 512 window, and [E21-fix2] top5_cut = no point where peak p < 0.08, E20 lowconf rule; 0.08 = guess, measured on DEV later); local shape test with the real E19 net (ImageNet start) passed. Scores of this smoke mean nothing (untrained net)
- leakage check: no checkpoint (ImageNet start); no old artefacts; DEV/CONFIRM GT only for scoring
- open gaps: real timing needs GPU (step 2 dry-run, user OK); trained checkpoint only after the E19 full run
- smoke / local test: build + syntax OK; local oracle + shape tests above
- expected run time: ~30-50 min CPU (guess: ~2.5 s per 512 tile on CPU, ~10 min per well)
- success criteria: no error; e21_val_per_well.csv with 2 wells and 4 scores each (baseline, top5, argmax, top5_cut); submission.csv.zip with 1 test well filled; seconds per well printed
- user OK: yes, in chat 2026-12-08 ("ওকে") for this CPU smoke
