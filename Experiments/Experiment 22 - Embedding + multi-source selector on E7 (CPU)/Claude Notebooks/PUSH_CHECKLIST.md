# PUSH_CHECKLIST — rogii2-e22-cand-k1..k3, rogii2-e22-sel-cre, rogii2-e22-test-k1..k5 (CPU only, owner hosen42)

- experiment: E22 — CR + E15 instance embedding (CRE) and a multi-source window selector (FIN / CR / CRR / CRE) on the E7 maps.
- what changes: vs E10 seltest (`Experiment 10 .../e10_seltest_src.py`), the colour_rows source can be CR, CRR (prob ridge, E14) or CRE
  (`colour_rows.py` options emb_w=40, emb_veto=1.0, emb_r=2). One selector per source; the k-way rule picks the source with the lowest
  predicted S_FIN − S_source, and FIN if that prediction is > 0.
- proven source (file:line):
  - E10 selector: `Experiment 10 .../e10_seltest_src.py` (LB 0.7221);
  - `sel-cr` reproduces E10 at 0.7457 vs 0.7460: `Experiment 16 - Where E7 loses score (CPU diagnostic)/README.md`, step 3;
  - 3-way FIN/CR/CRR: +0.006, CI90 [+0.001, +0.011], same README;
  - CRE: +0.0066 raw, CI90 [+0.0015, +0.0127], 44 wells: `Experiment 15 - Instance embedding head (GPU)/README.md`.
- measured vs guessed:
  - emb_w 40 / veto 1.0 / r 2: measured on 44 wells (small grid, picked on the same wells; mild selection bias);
  - keep 0.15 and selector m0.05: from E9 / E10;
  - the k-way rule with threshold 0: measured for 3-way, not yet for CRE.
- leakage check:
  - E7 and E15 training removed the 90 E5/E6 val wells (E7 log "[E6] ... 30 b11 validation wells removed"; b12 is not in the training pool);
  - filters and selectors are cross-fit DEV ↔ CONFIRM.
  - This is NOT split_v1. It uses old artefacts (E7 maps, E15 = E7 recipe), which needs the user's OK under CLAUDE.md §5.
- open gaps: the CRE gain after filter B and selector is not measured yet (the sel-cre kernel measures it before the test run).
- smoke / local test: colour_rows emb options give the same output as the old code with emb off (3 wells); CRE ran on 44 wells locally.
  The cand kernel is a 3-line change of the E14 cand kernel, which ran 90/90.
- expected run time: cand ~15 min each (E14 cand 12–16 min); sel ~30 min; test ~1.5 h per shard (3 colour_rows sets, E10 seltest
  41 s/well).
- success criteria: cand 90/90 wells with 0 failed; sel-cre CRB ≥ sel-cr CRB; every test shard has 0 FAILED and passes
  validate_submission.py.
- user OK: yes, in chat 2026-12-13 ("হ্যাঁ, চালাও (CPU)"): run E22 on old E7/E15 artefacts and submit 5 today.
- update 2026-12-13 (before the test push): sel-cre done. CRE + filter B 0.7412 vs CR + B 0.7323. The policies measured on the 90 val
  windows, vs E10 0.7459: K3 +0.006, CRE +0.0045, CRE0 +0.0107 (CI90 [+0.005, +0.017]), K3E +0.0093, K4 +0.0077. The test kernels were
  local-tested on 2 wells: 0 FAILED, every policy written.
- update 2026-12-13 07:50 UTC (before submit): all 5 test shards done. 1000/1000 wells, FAILED 0. One well (4190dbdf, k4) hit the
  900 s selector cap and fell back to FIN, as designed. Shard run time 1.8–2.2 h. `work/e22/merge.py` now rounds every coordinate to
  an integer: window-boundary points are interpolated floats, and validate_submission.py needs whole numbers. Effect ≤ 0.5 px, well
  inside the 4 px tolerance. All 6 zips PASS validate_submission.py. Submit order: CRE0, K3E, K4, K3, CRE (E10 is calibration only).
