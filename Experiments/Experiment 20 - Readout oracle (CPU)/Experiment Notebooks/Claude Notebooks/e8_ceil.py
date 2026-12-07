# E8 representation-ceiling helpers (Write-up/PATH_TO_095.md §3): inputs built from the GT and a geometric stand-in for the
# C1 per-curve tracer.
#   gt_rows / thin_mask      : copied unchanged from the E6 S5 screen (diffs/S5.diff, build_e6.py v_s5): GT polylines -> per-row x,
#                              1-px 8-connected line mask (cv2.polylines)
#   slope_cut_maps           : true per-pixel slope (dx/dy over +-8 rows, int8 * 16) and the crossing / touching map
#                              (two GT curves closer than 2 px, dilated +-3 px; 4 px / +-4 in T1-4px)                 -> T1
#   trace                    : forward DP over (x, slope) state, the recursion of tatamikenn's dp_expected_level
#                              (Resources/ROGII1_top_code/02_tatamikenn_weights_dataset/src/gr2tvt_model.py L747-785:
#                              alpha_k+1(x') = sum_move alpha_k(x) P(move), renormalised every step), with the learned move
#                              probabilities replaced by a hand-set slope-continuity prior and the emission by the thin GT map;
#                              read-out = mode, not the expectation (PATH_TO_095.md rev. 2, design change 1)          -> T2-T4
#   trace_well               : C1 decoding loop per 1,600-row metric window: seeds -> sequential tracing with suppression of the
#                              pixels already traced -> dedup (< 4 px on 80 % of rows) -> lanes (one curve per lane per window,
#                              null between windows, so a well never exceeds the 300-curve limit)
import numpy as np
from numba import njit
from skimage.measure import approximate_polygon

WINDOW = 1600


# ---------------------------------------------------------------- copied from E6 S5 (diffs/S5.diff), unchanged
def gt_rows(curves):
    """GT polylines (list of [[x, y], ..., None, ...]) -> list of dict(ymin, x, pieces):
    x = dense float32 array over rows ymin..ymax (x of the curve per row, NaN where the curve has a null gap),
    pieces = the continuous point lists (float32 (n, 2) x, y) for rasterising."""
    out = []
    for c in curves:
        pieces, cur = [], []
        for q in c:
            if q is None:
                if cur: pieces.append(np.asarray(cur, np.float32))
                cur = []
            else: cur.append(q[:2])
        if cur: pieces.append(np.asarray(cur, np.float32))
        ys_all, xs_all = [], []
        for P in pieces:
            if len(P) == 1:
                ys_all.append(np.rint(P[:, 1]).astype(np.int64)); xs_all.append(P[:, 0].astype(np.float64)); continue
            y0s, y1s, x0s, x1s = P[:-1, 1].astype(np.float64), P[1:, 1].astype(np.float64), P[:-1, 0].astype(np.float64), P[1:, 0].astype(np.float64)
            n = (np.abs(np.rint(y1s) - np.rint(y0s))).astype(np.int64) + 1
            seg = np.repeat(np.arange(len(n)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
            t = np.where(n[seg] > 1, k / np.maximum(n[seg] - 1, 1), 0.0)
            ys_all.append(np.rint(y0s[seg] + (y1s[seg] - y0s[seg]) * t).astype(np.int64)); xs_all.append(x0s[seg] + (x1s[seg] - x0s[seg]) * t)
        if not ys_all: continue
        y = np.concatenate(ys_all); x = np.concatenate(xs_all)
        uy, inv = np.unique(y, return_inverse=True); ux = np.bincount(inv, weights=x) / np.bincount(inv)
        dense = np.full(int(uy[-1] - uy[0]) + 1, np.nan, np.float32); dense[uy - uy[0]] = ux
        out.append(dict(ymin=int(uy[0]), x=dense, pieces=pieces))
    return out


def thin_mask(rows, y0, x0, h, w, thickness=1):
    """[S5] 1-px line mask of the GT polylines in the crop (cv2.polylines, 8-connected), instead of the mask PNG"""
    import cv2
    out = np.zeros((h, w), np.uint8)
    for r in rows:
        if r["ymin"] > y0 + h + 2 or r["ymin"] + len(r["x"]) < y0 - 2: continue
        for P in r["pieces"]:
            m = (P[:, 1] >= y0 - 3) & (P[:, 1] <= y0 + h + 2)
            if not m.any(): continue
            m = m | np.r_[m[1:], False] | np.r_[False, m[:-1]]           # keep the segments that enter / leave the crop
            idx = np.flatnonzero(m)
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                q = np.rint(P[run] - np.array([x0, y0], np.float32)).astype(np.int32).reshape(-1, 1, 2)
                if len(q) == 1: q = np.concatenate([q, q])
                cv2.polylines(out, [q], False, 1, thickness=thickness, lineType=cv2.LINE_8)
    return out
# ---------------------------------------------------------------- end of the S5 copy


def row_slope(x, k=8):
    """dx/dy of a dense per-row x (NaN gaps) by finite difference over +-k rows (one-sided / shorter at ends and gaps)"""
    n = len(x); i = np.arange(n); s = np.full(n, np.nan, np.float32)
    for kk in (k, 4, 1):                                      # widest span whose ends are both defined
        a = np.clip(i - kk, 0, n - 1); b = np.clip(i + kk, 0, n - 1)
        v = (x[b] - x[a]) / np.maximum(b - a, 1)
        s = np.where(np.isnan(s) & np.isfinite(v) & (b > a), v, s)
    return s


def slope_cut_maps(rows, H, W, near=2.0, rad=3):
    """T1 inputs: SM int8 (H, W) true slope * 16 on the thin line pixels (-128 = none; the horizontal span between the x of
    consecutive rows is filled, as cv2 draws it); CUT bool (H, W): pixels within rad of a point where two GT curves are closer
    than `near` px in the same row (crossings, touching runs). Default 2 px / +-3: on the 1-px map curves >= 2 px apart are
    already separate runs; the plan's 4 px / +-4 (crossing-head target) is run as config T1-4px (synthetic: 0.977 vs 0.997)"""
    SM = np.full((H, W), -128, np.int8); CUT = np.zeros((H, W), bool)
    allY, allX, allC = [], [], []
    for ci, r in enumerate(rows):
        x = r["x"]; n = len(x); ys = r["ymin"] + np.arange(n)
        s = row_slope(x); q = np.clip(np.rint(s * 16), -127, 127)
        ok = np.isfinite(x) & (ys >= 0) & (ys < H)
        xn = np.r_[x[1:], np.nan]; xn = np.where(np.isfinite(xn), xn, x)
        lo = np.rint(np.minimum(x, xn)); hi = np.rint(np.maximum(x, xn))
        for y, a, b, v, k in zip(ys[ok], lo[ok], hi[ok], q[ok], np.isfinite(q[ok])):
            if not k: continue
            a = int(max(0, a)); b = int(min(W - 1, b))
            if b >= a: SM[y, a:b + 1] = int(v)
        allY.append(ys[ok]); allX.append(x[ok]); allC.append(np.full(int(ok.sum()), ci))
    if allY:
        Y = np.concatenate(allY); X = np.concatenate(allX).astype(np.float64); C = np.concatenate(allC)
        o = np.lexsort((X, Y)); Y, X, C = Y[o], X[o], C[o]
        close = (Y[1:] == Y[:-1]) & (np.abs(X[1:] - X[:-1]) < near) & (C[1:] != C[:-1])
        for k in np.flatnonzero(close):
            y = int(Y[k]); a = int(max(0, np.floor(X[k]) - rad)); b = int(min(W - 1, np.ceil(X[k + 1]) + rad))
            CUT[max(0, y - rad):min(H, y + rad + 1), a:b + 1] = True
    return SM, CUT


@njit(cache=True)
def _support(thin, y, x):
    W = thin.shape[1]
    for d in (-1, 0, 1):
        xx = x + d
        if 0 <= xx < W and thin[y, xx] > 0: return True
    return False


@njit(cache=True)
def trace(thin, ya, yb, x0, v0, R, VMAX, VSTEP, SX, SV, SIG_DV, FLOOR, EPS, STOP):
    """Forward DP (sum-product, renormalised per row, as tatamikenn dp_expected_level) over state (x, slope bin) in a band of
    +-R px that follows the mode. Rows ya..yb of `thin` (uint8, >0 = curve pixel; already suppressed where traced).
    Move prior: slope bin changes by a Gaussian of SIG_DV bins (|dv| <= 3 bins) with prob 1-FLOOR, any slope with FLOOR;
    x moves by the slope (sub-pixel mass split between the two neighbouring columns).
    Emission: 1 where a thin pixel lies within +-1 px, EPS elsewhere. Read-out per row = mode of the x marginal.
    Returns xs (int64, -1 after the stop) and sup (support of the read-out). Stops after STOP unsupported rows in a row."""
    H, W = thin.shape
    nv = int(round(2 * VMAX / VSTEP)) + 1; S = 2 * R + 1
    n = yb - ya + 1
    xs = np.full(n, -1, np.int64); sup = np.zeros(n, np.bool_)
    if n <= 0: return xs, sup
    dvw = np.zeros(7)
    for d in range(-3, 4): dvw[d + 3] = np.exp(-0.5 * (d / SIG_DV) ** 2)
    dvw = dvw / dvw.sum() * (1.0 - FLOOR)
    alpha = np.zeros((S, nv)); new = np.zeros((S, nv))
    c = int(round(x0))
    for i in range(S):
        dx = (c - R + i) - x0
        for j in range(nv):
            v = -VMAX + j * VSTEP
            alpha[i, j] = np.exp(-0.5 * (dx / SX) ** 2 - 0.5 * ((v - v0) / SV) ** 2)
    run = 0
    for k in range(n):
        y = ya + k
        if k > 0:
            # new frame centred on the previous mode moved by the modal slope
            vm = 0.0; best = -1.0
            for j in range(nv):
                t = 0.0
                for i in range(S): t += alpha[i, j]
                if t > best: best = t; vm = -VMAX + j * VSTEP
            cn = xs[k - 1] + int(round(vm))
            new[:, :] = 0.0
            for i in range(S):
                x = c - R + i
                mi = 0.0
                for j in range(nv):
                    a = alpha[i, j]
                    if a < 1e-7: continue                    # pruning (mass is renormalised every row)
                    mi += a
                    for d in range(-3, 4):
                        jj = j + d
                        if jj < 0 or jj >= nv: continue
                        v = -VMAX + jj * VSTEP; xn = x + v; f = int(np.floor(xn)); w = xn - f
                        ii = f - (cn - R)
                        p = a * dvw[d + 3]
                        if 0 <= ii < S: new[ii, jj] += p * (1.0 - w)
                        if 0 <= ii + 1 < S: new[ii + 1, jj] += p * w
                if mi > 1e-7 and FLOOR > 0:                     # any slope (large jumps, wrap-arounds)
                    pf = mi * FLOOR / nv
                    for jj in range(nv):
                        v = -VMAX + jj * VSTEP; xn = x + v; f = int(np.floor(xn)); w = xn - f
                        ii = f - (cn - R)
                        if 0 <= ii < S: new[ii, jj] += pf * (1.0 - w)
                        if 0 <= ii + 1 < S: new[ii + 1, jj] += pf * w
            alpha[:, :] = new; c = cn
        tot = 0.0
        for i in range(S):
            x = c - R + i
            e = EPS
            if x < 0 or x >= W: e = 0.0
            elif _support(thin, y, x): e = 1.0
            for j in range(nv):
                alpha[i, j] *= e; tot += alpha[i, j]
        if tot <= 0: break
        best = -1.0; m = 0
        for i in range(S):
            t = 0.0
            for j in range(nv):
                alpha[i, j] /= tot; t += alpha[i, j]
            if t > best: best = t; m = i
        xs[k] = c - R + m
        sup[k] = _support(thin, y, xs[k])
        if sup[k]: run = 0
        else:
            run += 1
            if run > STOP: break
    return xs, sup


@njit(cache=True)
def _suppress(thin, ya, xs, sup):
    """zero the thin pixels covered by a traced curve (the span between consecutive read-outs, +-1 px)"""
    W = thin.shape[1]
    for k in range(len(xs)):
        if xs[k] < 0 or not sup[k]: continue
        a = xs[k]; b = xs[k]
        if k + 1 < len(xs) and xs[k + 1] >= 0:
            a = min(a, xs[k + 1]); b = max(b, xs[k + 1])
        for x in range(max(0, a - 1), min(W, b + 2)): thin[ya + k, x] = 0


TRACE = dict(R=24, VMAX=4.0, VSTEP=0.1, SX=1.5, SV=0.5, SIG_DV=0.5, FLOOR=0.02, EPS=0.02, STOP=600, GAP_NULL=8, MIN_ROWS=50,
             DEDUP_PX=4.0, DEDUP_SHARE=0.8, SKIP_PX=3.0)


def _pieces(xs, sup, ya, gap_null, simplify=1.0):
    """trace -> polyline with null gaps: trailing unsupported rows dropped, unsupported runs >= gap_null rows become null"""
    ok = np.flatnonzero(sup)
    if len(ok) == 0: return [], 0
    xs = xs[:ok[-1] + 1]; sup = sup[:ok[-1] + 1]; keep = np.ones(len(xs), bool)
    e = np.flatnonzero(np.diff(np.r_[0, (~sup).astype(np.int8), 0]))
    for a, b in zip(e[::2], e[1::2]):
        if b - a >= gap_null: keep[a:b] = False
    out = []
    idx = np.flatnonzero(keep)
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        if len(run) < 2: continue
        pts = np.column_stack([xs[run], ya + run]).astype(float)
        if out: out.append(None)
        out.extend(np.rint(approximate_polygon(pts, simplify)).astype(int).tolist())
    return out, int(sup.sum())


def windows_of(zone, H):
    """the metric's 1,600-row windows (metric.score_well, chunk=WINDOW) -> list of (first row, last row) inside the zone"""
    zone = np.asarray(zone, float); out = []
    for ya in np.arange(np.floor(zone[:, 1].min() / WINDOW) * WINDOW, zone[:, 3].max(), WINDOW):
        a = int(max(ya, np.ceil(zone[:, 1].min()))); b = int(min(ya + WINDOW - 1, np.floor(zone[:, 3].max()), H - 1))
        if b > a: out.append((a, b))
    return out


def trace_well(thin, wins, seeds_of, P=TRACE):
    """C1 decoding loop with the geometric stand-in tracer. seeds_of(a, b) -> list of (y0, x0, v0) for window rows a..b.
    Per window: seeds sorted by (y0, x0); a seed within SKIP_PX of an already traced curve at its row is skipped; each trace
    suppresses its pixels in a per-window copy of the thin map; traces with < MIN_ROWS supported rows or within DEDUP_PX of an
    earlier trace on DEDUP_SHARE of their rows are dropped. Returns (curves for the metric, stats)."""
    lanes = []; st = dict(seeds=0, skipped=0, short=0, dup=0, kept=0)
    for a, b in wins:
        T = np.ascontiguousarray(thin[a:b + 1]).copy(); done = []          # (y0 offset, xs, sup)
        seeds = sorted(seeds_of(a, b), key=lambda s: (s[0], s[1])); k = 0
        for y0, x0, v0 in seeds:
            st["seeds"] += 1; o = int(y0) - a
            if any(len(xs) > o - yo >= 0 and xs[o - yo] >= 0 and abs(xs[o - yo] - x0) <= P["SKIP_PX"] for yo, xs, _ in done):
                st["skipped"] += 1; continue
            xs, sup = trace(T, o, b - a, float(x0), float(v0), P["R"], P["VMAX"], P["VSTEP"], P["SX"], P["SV"], P["SIG_DV"],
                            P["FLOOR"], P["EPS"], P["STOP"])            # xs[0] = row a + o
            if sup.sum() < P["MIN_ROWS"]: st["short"] += 1; continue
            dup = False
            for yo, xs2, _ in done:                                     # rows both traces cover
                lo = max(o, yo); hi = min(o + len(xs), yo + len(xs2))
                if hi <= lo: continue
                p = xs[lo - o:hi - o]; q = xs2[lo - yo:hi - yo]; m = (p >= 0) & (q >= 0)
                if m.sum() >= P["DEDUP_SHARE"] * max(1, (xs >= 0).sum()) and (np.abs(p[m] - q[m]) < P["DEDUP_PX"]).mean() >= P["DEDUP_SHARE"]:
                    dup = True; break
            if dup: st["dup"] += 1; continue
            if P.get("SUPPRESS", True): _suppress(T, o, xs, sup)
            done.append((o, xs, sup))
            poly, _ = _pieces(xs, sup, a + o, P["GAP_NULL"])
            if not poly: st["short"] += 1; continue
            if k == len(lanes): lanes.append([])
            if lanes[k]: lanes[k].append(None)
            lanes[k].extend(poly); k += 1; st["kept"] += 1
    return [l for l in lanes if sum(q is not None for q in l) >= 2], st


# ---------------------------------------------------------------- seeds
def gt_seeds(rows):
    """T2: each GT curve's x and true slope at its first row in the window"""
    def f(a, b):
        out = []
        for r in rows:
            x = r["x"]; lo = max(a, r["ymin"]); hi = min(b, r["ymin"] + len(x) - 1)
            if hi < lo: continue
            seg = x[lo - r["ymin"]:hi - r["ymin"] + 1]; ok = np.flatnonzero(np.isfinite(seg))
            if len(ok) == 0: continue
            i = lo - r["ymin"] + ok[0]
            out.append((r["ymin"] + i, float(x[i]), _seed_slope(x, i)))
        return out
    return f


def _seed_slope(x, i, k=8):
    """slope over the first k rows after the seed (the C1 guide covers the first 32 rows), 0 if undefined"""
    for kk in (k, 4, 1):
        j = min(len(x) - 1, i + kk)
        if j > i and np.isfinite(x[j]): return float(np.clip((x[j] - x[i]) / (j - i), -6, 6))
    return 0.0


def corrupt_seeds(base, rows, rng, shift=3.0, swap=0.05):
    """T4: every guide shifted by +-shift px (random sign); a share `swap` of the guides replaced by the nearest other GT curve
    (x and slope) at that row"""
    def f(a, b):
        out = []
        for y0, x0, v0 in base(a, b):
            if rng.random() < swap:
                best = None
                for r in rows:
                    i = y0 - r["ymin"]
                    if 0 <= i < len(r["x"]) and np.isfinite(r["x"][i]) and abs(r["x"][i] - x0) > 0.5:
                        d = abs(r["x"][i] - x0)
                        if best is None or d < best[0]: best = (d, float(r["x"][i]), _seed_slope(r["x"], i))
                if best is not None: x0, v0 = best[1], best[2]
            out.append((y0, x0 + shift * (1 if rng.random() < 0.5 else -1), v0))
        return out
    return f


def chain_seeds(curves):
    """T3: seeds from predicted curves (polylines with null gaps): per window, the x at the window's first row of every part
    that crosses it, plus the first point of every part that starts inside the window; slope over the next 8 rows"""
    parts = []
    for c in curves:
        cur = []
        for q in c + [None]:
            if q is None:
                if len(cur) >= 2:
                    a = np.asarray(cur, float); o = np.argsort(a[:, 1], kind="stable"); a = a[o]
                    yy = np.arange(int(np.ceil(a[0, 1])), int(np.floor(a[-1, 1])) + 1)
                    if len(yy) >= 2:
                        _, u = np.unique(a[:, 1], return_index=True); a = a[u]
                        parts.append((yy[0], np.interp(yy, a[:, 1], a[:, 0])))
                cur = []
            else: cur.append(q)
    def f(a, b):
        out = []
        for y0, x in parts:
            y1 = y0 + len(x) - 1
            if y1 < a or y0 > b: continue
            s = max(a, y0); i = s - y0
            out.append((s, float(x[i]), _seed_slope(x, i)))
        return out
    return f
