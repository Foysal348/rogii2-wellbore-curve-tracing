# Synthetic check of the E8 pieces on the E3 synthetic wells (e3_synthetic_test.make_well, crossing curves):
# T0b (E5 final on thin GT), T1 (E8 decoder, true slope + cut), T2 (tracer, GT seeds), T4 (corrupted seeds); E8 defaults == E5.
import sys, os, json, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); E5D = os.path.normpath(os.path.join(HERE, "../../../Experiment 5 - Decoder and TTA improvements (CPU)/Experiment Notebooks/Claude Notebooks"))
sys.path.insert(0, E5D); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "../../../../Resources/competition_files"))
import metric, e5_decoder as E5, e8_decoder as E8, e8_ceil as C
from e3_synthetic_test import make_well
FIN = dict(MIN_TRACK=1200, ACCEPT=12.0, DX_BASE=90.0)
def score(gts, c, H, W):
    d = metric.score_per_well(pd.DataFrame([dict(id="0", curves=json.dumps(gts), zone=json.dumps([[0, 0, W, H]]))]),
                              pd.DataFrame([dict(id="0", curves=json.dumps(c))]), "id", details=True, n_jobs=1)["0"]
    return np.array(d)
res = {}
for s in range(int(os.environ.get("N_SYN", 6))):
    prob, img, gts = make_well(s, n=4 + s % 5); H, W = prob.shape
    rows = C.gt_rows(gts); thin = C.thin_mask(rows, 0, 0, H, W); SM, CUT = C.slope_cut_maps(rows, H, W)
    assert E8.curves_from_prob(prob, img) == E5.curves_from_prob(prob, img), "E8 defaults differ from E5"
    wins = C.windows_of([[0, 0, W, H]], H); t = time.time()
    out = {"T0b": E5.curves_from_prob(thin * 255, img, **FIN), "T1": E8.curves_from_prob(thin * 255, img, SLOPE_MAP=SM, CUT_MAP=CUT, **FIN)}
    t1 = time.time(); out["T2"], st = C.trace_well(thin, wins, C.gt_seeds(rows)); t2 = time.time()
    out["T4"], _ = C.trace_well(thin, wins, C.corrupt_seeds(C.gt_seeds(rows), rows, np.random.default_rng(s)))
    for k, v in out.items(): res.setdefault(k, []).append(score(gts, v, H, W))
    print(s, {k: round(float(res[k][-1][0]), 3) for k in out}, st, f"trace {t2 - t1:.1f}s cut share {CUT.mean():.3f}", flush=True)
for k, v in res.items(): print(k, np.round(np.mean(v, 0), 3))
