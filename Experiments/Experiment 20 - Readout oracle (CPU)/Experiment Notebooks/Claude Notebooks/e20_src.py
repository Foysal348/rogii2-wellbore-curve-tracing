# %% [markdown]
# # E20 readout oracle (CPU, PLAN step 1): 6 readouts on GT-built per-curve heatmaps with injected errors, official Curve-PQ

# %%
# E20 (see the experiment README). Per curve and row: a 128-px heatmap built from GT (scenarios S0-S3), read out by
#  argmax (ECG 5th) / parabolic (ECG 2nd-3rd) / top-5 expectation (ECG 8th) / centroid (ECG 2nd-14th) /
#  low-confidence -> NaN -> linear interpolation (ECG 8th-27th) / coherent L1 DP (ROGII-1 DP family);
# polylines (E17 to_poly) -> official metric per window (E17 e17_src.py:28-41). split_v1 DEV / CONFIRM GT only, no model.
import os, sys, io, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from skimage.measure import approximate_polygon
T0 = time.time(); ROOT = "/kaggle/input"; OUT = "/kaggle/working/e20"; os.makedirs(OUT, exist_ok=True)
_FOUND = {}
def find(name):
    if name in _FOUND: return _FOUND[name]
    for dp, dn, fn in os.walk(ROOT):
        if name in dn or name in fn: _FOUND[name] = os.path.join(dp, name); return _FOUND[name]
        if dp[len(ROOT):].count(os.sep) > 6: dn[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
sys.path.insert(0, "/kaggle/working"); import e8_ceil as C
WELLS = pd.read_csv(io.StringIO(WELLS_CSV), dtype={"id": str})            # embedded by build_e20.py (split_v1)
SHARD = "SHARD_VALUE"
HALF = int("HALF_VALUE")   # [E20-v4] each split in 2 kernels (measured 5.4 min/well on Kaggle: 152 wells > 12 h)
WELLS = WELLS[WELLS.split == SHARD].sort_values("id").iloc[HALF::2].reset_index(drop=True)
_GT = {}
for p in sorted(WELLS.part.unique()):
    df = pd.read_csv(find(f"train_curves_{p}.csv"), dtype={"id": str}); df = df[df.id.isin(WELLS.id)]
    for r in df.itertuples(): _GT[r.id] = (r.curves, r.zone)
WELLS = WELLS[WELLS.id.isin(_GT)].reset_index(drop=True)
print("wells", len(WELLS), WELLS.kind.value_counts().to_dict(), "| native metric:", metric._NATIVE is not None, flush=True)
try:
    from numba import njit
except ImportError:                                                     # pure Python fallback (slow, same result)
    def njit(*a, **k): return (lambda f: f) if not (len(a) == 1 and callable(a[0])) else a[0]

def windows(gt_cell, pred_cell, zone_cell):                             # E17 e17_src.py:28-41 (unchanged)
    zone = metric._parse_zone(zone_cell)
    if metric._NATIVE is not None:
        r = metric._native_well(gt_cell, pred_cell, zone, metric.WINDOW)
        if r is not None: return r[0]
    gt = metric._parse_curves(gt_cell, ValueError, "solution"); pred = metric._parse_curves(pred_cell, metric.ParticipantVisibleError, "pred")
    zone = np.asarray(zone, float); G_all, P_all = metric._Parts(gt), metric._Parts(pred); res = []; ch = metric.WINDOW
    for ya in np.arange(np.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        res.append(metric._match(G, P_all.window(zc)))
    return res

def to_poly(ys, xs):                                                    # E17 / phase 1 (stride 1, approximate_polygon 0.5)
    ok = np.isfinite(xs); idx = np.flatnonzero(ok); out = []
    for run in (np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []):
        if len(run) < 2: continue
        pts = np.column_stack([xs[run], ys[run]]).astype(float)
        if len(pts) > 2: pts = approximate_polygon(pts, 0.5)
        pts = np.round(pts, 2); seg = np.r_[0.0, np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))]
        cut = np.flatnonzero(np.diff(np.floor(np.cumsum(seg) / MAXLEN)) > 0) + 1   # metric MAX_CURVE_LENGTH 2e6 px per part:
        SPLITS[0] += len(cut)                                            # noisy readouts zig-zag -> split the part (null) before it
        for piece in np.split(pts, cut):
            if len(piece) < 2: continue
            if out: out.append(None)
            out.extend(piece.tolist())
    return out
MAXLEN, SPLITS = 1.9e6, [0]

K, BLK, SIG = 128, 256, 2.0
SCEN = {"S0": (0.0, 0.00, 0.00, 0, 20), "S1": (1.0, 0.00, 0.00, 0, 20), "S2": (1.0, 0.05, 0.10, 0, 20), "S3": (2.0, 0.15, 0.20, 0, 20),
        "S4": (2.0, 0.15, 0.20, 30, 100)}   # jitter sd, swap, low-conf, jitter correlation (rows, 0 = iid), mean run (guess)
DEC = ["argmax", "parabolic", "top5", "centroid", "lowconf_interp", "dp_l1"]
THR, LAM, MAXGAP = 0.08, 0.5, 256

def heat(xt, near, rng, sc):
    """rows of one curve (xt finite) -> window start s (n,), log p (n, K). near = x of the nearest other curve per row (NaN if none)"""
    sd, ps, pl, cr, ml = SCEN[sc]; n = len(xt); ar = np.arange(K, dtype=np.float32)
    s = np.round(xt).astype(np.int64) - K // 2                           # v3: window follows the curve row by row (crop centred on a good guide;
    for b in range(0, n, BLK): s[b:b + BLK] += int(rng.integers(-16, 17))   # v2 re-centred per 256 rows: steep / wrapping curves left it, S0 0.64)
    st = np.zeros(n, np.int8); y = 0
    while y < n:                                                        # row states in runs (mean 20 rows)
        L = int(rng.geometric(1 / ml)); u = rng.random()
        st[y:y + L] = 1 if u < ps else (2 if u < ps + pl else 0); y += L
    jt = rng.normal(0, 1, n) if sd > 0 else np.zeros(n)
    if cr > 0 and n > 1:                                                # correlated jitter: moving average over cr rows, rescaled to sd 1
        jt = np.convolve(jt, np.ones(min(cr, n)) / min(cr, n), mode="same"); jt /= max(jt.std(), 1e-9)   # [E20-fix4] window <= n: mode "same" returned max(n, cr) values for short segments
    pk = xt + sd * jt
    far = rng.choice([-1, 1], n) * rng.uniform(5, 20, n)
    sw = np.where(np.isfinite(near) & (np.abs(near - xt) <= 10), near, xt + far)
    lo = xt + rng.normal(0, 4, n)
    g = lambda m: np.exp(-0.5 * ((ar[None] - (m - s)[:, None]) / SIG) ** 2)
    G0, Gs, Gl = g(pk), g(sw), g(lo)
    G0 /= G0.sum(1, keepdims=True).clip(1e-9); Gs /= Gs.sum(1, keepdims=True).clip(1e-9); Gl /= Gl.sum(1, keepdims=True).clip(1e-9)
    U = 1.0 / K
    p = np.where((st == 0)[:, None], 0.9 * G0 + 0.1 * U, np.where((st == 1)[:, None], 0.6 * Gs + 0.3 * G0 + 0.1 * U, 0.25 * Gl + 0.75 * U))
    p = p * np.exp(rng.normal(0, 0.3, p.shape)); p /= p.sum(1, keepdims=True)
    return s, np.log(p.astype(np.float32) + 1e-12), st

@njit(cache=True)
def dp_l1(cost, s, lam):
    """min sum_y cost[y, i_y] + lam * |x_y - x_{y-1}| over absolute x = s[y] + i (exact L1 distance transform, no band)"""
    n, k = cost.shape; ptr = np.zeros((n, k), np.int32); f = cost[0].copy()
    for y in range(1, n):
        d = s[y] - s[y - 1]; h = np.full(k, 1e30); a = np.full(k, -1, np.int32)
        for i in range(k):                                              # previous row in current coordinates
            j = i + d
            if 0 <= j < k: h[i] = f[j]; a[i] = j
        for i in range(1, k):                                           # forward pass
            if h[i - 1] + lam < h[i]: h[i] = h[i - 1] + lam; a[i] = a[i - 1]
        for i in range(k - 2, -1, -1):                                  # backward pass
            if h[i + 1] + lam < h[i]: h[i] = h[i + 1] + lam; a[i] = a[i + 1]
        for i in range(k):
            ptr[y, i] = a[i]; f[i] = h[i] + cost[y, i]
    out = np.zeros(n, np.int64); i = int(np.argmin(f)); out[n - 1] = i
    for y in range(n - 1, 0, -1):
        j = ptr[y, i]
        if j < 0: j = i
        out[y - 1] = j; i = j
    return out

def readouts(s, lp):
    n = len(s); p = np.exp(lp); i = lp.argmax(1); r = np.arange(n); res = {}
    res["argmax"] = (s + i).astype(np.float64)
    a, b, c = lp[r, np.clip(i - 1, 0, K - 1)], lp[r, i], lp[r, np.clip(i + 1, 0, K - 1)]
    den = a - 2 * b + c; off = np.where((i > 0) & (i < K - 1) & (den < -1e-9), 0.5 * (a - c) / np.where(den < -1e-9, den, -1), 0.0)
    res["parabolic"] = s + i + np.clip(off, -0.5, 0.5)
    t5 = np.argpartition(-p, 5, axis=1)[:, :5]; w5 = np.take_along_axis(p, t5, 1)
    res["top5"] = s + (w5 * t5).sum(1) / w5.sum(1)
    res["centroid"] = s + (p * np.arange(K)).sum(1)
    x = res["argmax"].copy(); bad = p.max(1) < THR; x[bad] = np.nan; ok = np.flatnonzero(~bad)
    if len(ok) >= 2:
        xi = np.interp(r, ok, x[ok]); gap = np.zeros(n, bool)
        for run in np.split(np.flatnonzero(bad), np.flatnonzero(np.diff(np.flatnonzero(bad)) > 1) + 1):
            if len(run) and len(run) <= MAXGAP and run[0] > ok[0] and run[-1] < ok[-1]: gap[run] = True
        x[gap] = xi[gap]
    res["lowconf_interp"] = x
    res["dp_l1"] = (s + dp_l1((-lp).astype(np.float64), s.astype(np.int64), LAM)).astype(np.float64)
    return res

def job(k):
    w = WELLS.iloc[k]; gt_cell, zone_cell = _GT[w.id]; SPLITS[0] = 0
    try:
        rows = C.gt_rows(json.loads(gt_cell)); rng = np.random.default_rng(k)
        cur = [(np.arange(r["ymin"], r["ymin"] + len(r["x"])), r["x"].astype(np.float64)) for r in rows]
        near = []
        for i, (ys, xe) in enumerate(cur):                              # nearest other curve x per row (and its distance)
            bx = np.full(len(ys), np.nan); bd = np.full(len(ys), np.inf)
            for j, (ys2, xe2) in enumerate(cur):
                if i == j: continue
                a, b = max(ys[0], ys2[0]), min(ys[-1], ys2[-1])
                if b < a: continue
                sl, sl2 = slice(a - ys[0], b - ys[0] + 1), slice(a - ys2[0], b - ys2[0] + 1)
                d = np.abs(xe[sl] - xe2[sl2]); d = np.where(np.isfinite(d), d, np.inf); m = d < bd[sl]
                bd[sl] = np.where(m, d, bd[sl]); bx[sl] = np.where(m, xe2[sl2], bx[sl])
            near.append((bx, bd))
        sc_out, rowstat = {}, []
        for sc in SCEN:
            lanes = {d: [] for d in DEC}
            for (ys, xe), (bx, bd) in zip(cur, near):
                ok = np.isfinite(xe)
                if ok.sum() < 2: continue
                s, lp, st = heat(xe[ok], bx[ok], rng, sc)
                R = readouts(s, lp)
                for d in DEC:
                    xx = np.full(len(ys), np.nan); xx[ok] = R[d]
                    pl = to_poly(ys, xx)
                    if len([q for q in pl if q is not None]) >= 2: lanes[d].append(pl)
                    e = np.abs(R[d] - xe[ok]); f = np.isfinite(e); cl = bd[ok] <= 3
                    rowstat.append((sc, d, int(f.sum()), int(ok.sum()), int((e[f] <= 1).sum()), int((e[f] <= 2).sum()), int((e[f] <= 4).sum()),
                                    int(cl.sum()), int((f & cl & (np.where(f, e, 99) <= 2)).sum())))
            for d in DEC:
                L = lanes[d][:metric.MAX_CURVES]
                wv = windows(gt_cell, json.dumps(L, separators=(",", ":")), zone_cell)
                sc_out[(sc, d)] = float(np.mean([x[0] for x in wv])) if wv else np.nan
        sc_out[("splits", "all")] = float(SPLITS[0])
        return k, sc_out, rowstat, ""
    except Exception as e:
        import traceback; return k, {}, [], "FAILED " + repr(e)[:150] + traceback.format_exc()[-500:]

# %%
if True:
    RS, RW, NSPL = [], [], 0
    with Pool(4) as pool:
        for n, (k, sc, rs, note) in enumerate(pool.imap_unordered(job, range(len(WELLS)))):
            w = WELLS.iloc[k]
            RS += [dict(id=w.id, kind=w.kind, scen=a, dec=b, score=v) for (a, b), v in sc.items() if a != "splits"]; NSPL = NSPL + sc.get(("splits", "all"), 0)
            RW += [dict(kind=w.kind, scen=t[0], dec=t[1], dec_rows=t[2], rows=t[3], w1=t[4], w2=t[5], w4=t[6], close=t[7], close_w2=t[8]) for t in rs]
            if note or n % 20 == 0: print(f"  {n + 1}/{len(WELLS)} {w.id} {note} | {(time.time() - T0) / 60:.1f} min", flush=True)
            if n % 10 == 0: pd.DataFrame(RS).to_csv(f"{OUT}/scores.csv", index=False); pd.DataFrame(RW).to_csv(f"{OUT}/rows.csv", index=False)   # [E20-v4] partial save
            if time.time() - T0 > 11.3 * 3600: print(f"WARNING time guard: stopped after {n + 1}/{len(WELLS)} wells", flush=True); pool.terminate(); break   # [E20-v4]
    RS = pd.DataFrame(RS); RW = pd.DataFrame(RW); RS.to_csv(f"{OUT}/scores.csv", index=False); RW.to_csv(f"{OUT}/rows.csv", index=False)
    print(f"\n[E20] {SHARD}: Curve-PQ (mean over wells), scenario x readout:\n", RS.pivot_table(index="dec", columns="scen", values="score").round(4).loc[DEC].to_string(), flush=True)
    for sc in SCEN:
        print(f"\n[E20] {sc} by kind:\n", RS[RS.scen == sc].pivot_table(index="dec", columns="kind", values="score").round(4).loc[DEC].to_string())
    t = RW.groupby(["scen", "dec"]).sum(numeric_only=True)
    t = pd.DataFrame({"decoded": t.dec_rows / t.rows, "w1": t.w1 / t.rows, "w2": t.w2 / t.rows, "w4": t.w4 / t.rows, "close_w2": t.close_w2 / t.close.clip(lower=1)})
    print("\n[E20] rows (share of GT rows) within 1 / 2 / 4 px, and within 2 px on close-curve rows (other curve <= 3 px):\n", t.round(4).to_string())
    print(f"\n[E20] parts split at the 2e6 px curve-length limit (all scenarios / readouts): {int(NSPL)}")
    g = RS[(RS.scen == "S0") & (RS.dec == "argmax")].score.mean()
    print(f"\n[E20] GATE (PLAN step 1): S0 argmax {g:.4f} -> {'PASS' if g >= 0.95 else 'FAIL'} (>= 0.95)", flush=True)
    print(f"E20 done in {(time.time() - T0) / 60:.1f} min", flush=True)
