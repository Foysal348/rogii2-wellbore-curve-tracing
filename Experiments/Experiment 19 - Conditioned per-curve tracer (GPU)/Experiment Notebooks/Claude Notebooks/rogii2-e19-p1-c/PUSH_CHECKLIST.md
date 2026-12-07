# PUSH_CHECKLIST: rogii2-e19-p1-c

- experiment: E19 phase 1 (CPU, no training): data and label checks before the full run
- what changes: new CPU measurement kernel. C: donor augmentation fidelity (each donor transform at p=1 + full pipeline), 60 TRAIN wells x 6 crops; includes GridDropout black-hole check. No model, no weights.
- proven source (file:line): label = e8_ceil.thin_mask/gt_rows (code-identical to the E19 notebook); windows() = E17 e17_src.py:28-41; augmentation = ECG 3rd place utils/augmentation.py written verbatim (donor_aug.py, byte copy), per-transform objects taken from the donor Compose (no retyped params); metric = official metric.py
- measured vs guessed: these kernels are the measurement; the run time is a guess
- leakage check: no trained artefacts used; DEV/CONFIRM only read as GT (A/B), C uses TRAIN wells
- open gaps: native metric may be absent (pure Python fallback, slower but same score); Otsu ink threshold on colour images is approximate, so mask PNG is reported alongside (B)
- smoke / local test: synthetic well (3 curves, 2 close) ran A+B+C end to end on local CPU: A exact=label=1.0, B offsets 0, C all transforms ran; found GridDropout fills black (donor fill commented out); now measured
- expected run time: ~10-20 min (local: 1 well = 1 min on 4 procs incl. startup); CPU kernel, no GPU
- success criteria: kernel finishes; prints [A]/[B]/[C]/[D] tables; CSVs in /kaggle/working/phase1
- user OK: yes, in chat 2026-12-07 ("ওকে")
