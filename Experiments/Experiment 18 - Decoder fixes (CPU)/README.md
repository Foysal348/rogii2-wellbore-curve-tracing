# Experiment 18 — Decoder fixes (CPU)

**Status:** done 2026-12-06. Kernels `rogii2-e18-dec-k1..k3` v2: 90 E5 val wells, 0 failures. (v1 failed on a test-line shape bug in the source, not in the decoder.) Nothing was submitted.

**Setup:**
- Decoder: E5 final decoder (MIN_TRACK 1200, ACCEPT 12, DX_BASE 90) plus the E18 switches in `e18_decoder.py`. These come from the audit, Write-up/AUDIT_2026-12-06.md.
- Inputs:
  - thin 1-px GT (the E8 T0b ceiling);
  - E11 best.pth val maps.
- Delta = paired, per well, vs base.

| config | GT all | GT Δ | E11 all | E11 Δ | E11 ΔDEV | E11 ΔCONF | E11 '1' | E11 'P' | E11 >8 win |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.8509 | 0 | 0.6924 | 0 | 0 | 0 | 0.608 | 0.602 | 0.464 |
| W100c200 | 0.8470 | −0.004 | 0.6829 | −0.010 | | | | | |
| W200c400 | 0.8473 | −0.004 | 0.6899 | −0.003 | | | | | |
| W400c400 | 0.8456 | −0.005 | 0.6954 | +0.003 | +0.004 | +0.002 | 0.604 | 0.587 | 0.468 |
| W200c800 | 0.8472 | −0.004 | 0.6925 | 0.000 | | | | | |
| wide6 | 0.8452 | −0.006 | 0.6658 | −0.027 | | | 0.502 | | |
| **ovl40** | 0.8402 | −0.011 | **0.6997** | **+0.007** | +0.004 | +0.011 | 0.629 | **0.650** | 0.459 |
| steep6 | 0.8481 | −0.003 | 0.6888 | −0.004 | | | | | |
| wrap30 | 0.8316 | −0.019 | 0.6495 | −0.043 | | | | | |
| all | 0.8084 | −0.043 | 0.6187 | −0.074 | | | | | |

## Conclusions
- **The wrap-around hypothesis is rejected.**
  - Linking across large dx (wrap30) costs −0.019 on GT and −0.043 on E11.
  - Its false links outnumber the true wraps.
  - The jumps that colour_rows follows are better left alone.
- **Per-window output adds nothing.** The whole-well MIN_TRACK is not a real loss: windows already score independently, and a lower length threshold only adds spurious curves.
- **Wide runs as two points hurt** (−0.027 on E11, and 3× slower).
- **Overlap links (ovl40) give the only gain on real maps:**
  - +0.007, positive on both DEV and CONF;
  - 'P' +0.048, '1' +0.021;
  - but −0.011 on GT.
  - Below the +0.01 submission rule. Candidate for the selector / FIN source.
- **No fix raises the 0.851 ceiling.** Within the ink-map + linking paradigm the decoder is near its limit. This agrees with E8, and with E17 (per-curve output ceiling 0.98). The conditioned per-curve tracer is the path.
