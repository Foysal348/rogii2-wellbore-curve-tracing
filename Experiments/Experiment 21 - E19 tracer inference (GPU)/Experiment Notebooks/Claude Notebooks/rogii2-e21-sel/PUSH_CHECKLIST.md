# PUSH_CHECKLIST: rogii2-e21-sel

- experiment: E21 SEL decoder + readout choice, full run (PLAN step 5a), 200 SEL wells
- what changes: (since the dry-run) [E21-gtg] same tracer also on GT guides (top5 / argmax / top5@0.08) = cost of E3 guides; [E21-gap] tracer keeps the guide's null gaps; [E21-dev] readouts with "~D" drop points > D px (8/16/32) from the guide -> 84 readouts (3 x 7 cuts x 4 D)
- proven source (file:line): grid = E3 DEFAULTS + E5 combo_configs.json + E6_FINAL; readouts ECG 8th top-k, ECG 5th argmax, E20 e20_src.py:73 cut; gap/dev fixes measured on 013504bb (FINDINGS 2026-12-09); cut values, MT 1600 / DX 120 and D values = guess grid, chosen on SEL
- measured vs guessed: dry-run timing measured (map ~15 s, decode ~80 s in pool, tracer ~95 s/well with GT guides); full-run time = estimate
- leakage check: E19 trained on split_v1 TRAIN only; SEL only; no DEV/CONFIRM; no old artefacts
- open gaps: none known; 3-well dry-run is too small to trust scores -> this run
- smoke / local test: dry-run v1 COMPLETE on GPU; local CPU diagnosis with real weights (GT guides 1.000; E3 guides 0.9415 -> 0.9994 with fixes); all 4 notebooks rebuilt, cells compile
- expected run time: ~6.5-7.5 h (guard 11.3 h)
- success criteria: no error; >= 150 SEL wells in phase B; e21_choice.json written; [E21-gtg] gap lines printed; tracer - baseline on SEL printed
- user OK: yes, in chat 2026-12-09 ("কর") for the full GPU SEL run
