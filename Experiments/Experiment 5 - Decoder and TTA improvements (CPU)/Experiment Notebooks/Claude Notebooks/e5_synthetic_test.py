# E5 local test on synthetic wells (generator from e3_synthetic_test.py):
#   1. e5_decoder with defaults == e3_decoder, curve for curve
#   2. every E5 option runs and is scored with the official metric (pairs / missed / spurious)
import sys, os, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e3_synthetic_test as S, e3_decoder as E3, e5_decoder as E5

OPTIONS = [dict(EMIT_CAP=2.0), dict(EMIT_CAP=5.6), dict(EMIT_KIND=1, EMIT_CAP=1.5), dict(LINK_PROB="cap", LINK_CAP=2.0),
           dict(LINK_PROB="cauchy", LINK_CAP=1.0), dict(W_SLOPE=3.0), dict(LAM=6.0), dict(W_SMAG=0.5), dict(SMAG_FILL=0.2),
           dict(WITNESS_LINK=True), dict(WITNESS_FILL=True), dict(TEMP=2.0), dict(TEMP_NEFF=True), dict(W_INK=1.0),
           dict(W_INKE=1.0), dict(W_WIDTH=1.0), dict(W_WIDTH=1.0, WIDTH_GRAY_ONLY=True), dict(REL_PMIN=0.8), dict(REL_LEN=0.3)]

if __name__ == "__main__":
    N = int(os.environ.get("N_SYN", 8))
    wells = [S.make_well(s, n=4 + s % 5) for s in range(N)]
    E3.curves_from_prob(wells[0][0][:200], wells[0][1][:200]); E5.curves_from_prob(wells[0][0][:200], wells[0][1][:200], W_INKE=1.0, EMIT_KIND=1)
    for k, (prob, img, _) in enumerate(wells):
        assert E3.curves_from_prob(prob, img) == E5.curves_from_prob(prob, img), f"E5 defaults differ from E3 on synthetic well {k}"
        assert E3.curves_from_prob(prob, None) == E5.curves_from_prob(prob, None)
    print(f"identity: E5 defaults == E3 on {N} synthetic wells (with and without image)", flush=True)
    (s, p, m, sp), t = S.evaluate(E3.curves_from_prob, wells)
    print(f"{'E3 default':40s} score {s:.4f} | pairs {p:.2f} missed {m:.2f} spurious {sp:.2f} | {t:.2f} s/well", flush=True)
    for o in OPTIONS:
        (s, p, m, sp), t = S.evaluate(lambda pr, im: E5.curves_from_prob(pr, im, **o), wells)
        print(f"{str(o):40s} score {s:.4f} | pairs {p:.2f} missed {m:.2f} spurious {sp:.2f} | {t:.2f} s/well", flush=True)
