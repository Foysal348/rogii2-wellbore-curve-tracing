# E3 decoder: probability map -> separate y-monotone curves.
#   1. runs:      threshold, horizontal runs of every row (numba)
#   2. segments:  runs tracked row to row; a segment continues only while the overlap is one-to-one, so it ends at every
#                 merge / split (crossing, touching blob) -> y-monotone pieces with one x per row
#   3. linking:   global min-cost assignment (Hungarian per connected block) between chain ends and chain starts below,
#                 cost = slope-extrapolation error of both ends + gap + colour + probability along the bridge; 3 rounds
#                 with growing gap limits, chain-level end slopes recomputed between rounds
#   4. bridging:  each gap is re-traced with a banded Viterbi through the probability map (penalty on deviation from
#                 the straight bridge slope); filled when the path is supported, left as a null gap otherwise
#   5. output:    MIN_TRACK on covered rows, longest 300, polygon simplification, safe split at 1.9M px
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon

DEFAULTS = dict(THRESHOLD=0.35, MIN_SEG=6, MERGED_MAX=80, FIT=30, ROUNDS=((40, 1.0), (400, 1.0), (2000, 1.0)),
                DX_BASE=15.0, DX_SLOPE=0.04, W_GAP=0.002, W_COL=0.01, W_PROB=0.5, W_SLOPE=1.0, ACCEPT=8.0,
                TOPK=6, FILL_MAX=600, FILL_PMIN=0.25, FILL_ALWAYS=25, LAM=2.0, MIN_TRACK=400, MAX_CURVES=300, SIMPLIFY=1.0)


@njit(cache=True)
def _runs(prob, thr):
    H, W = prob.shape
    n = 0
    for y in range(H):
        inside = False
        for x in range(W):
            on = prob[y, x] >= thr
            if on and not inside: n += 1
            inside = on
    ry = np.empty(n, np.int32); r0 = np.empty(n, np.int32); r1 = np.empty(n, np.int32); rowptr = np.zeros(H + 1, np.int64)
    k = 0
    for y in range(H):
        inside = False
        for x in range(W):
            on = prob[y, x] >= thr
            if on and not inside:
                ry[k] = y; r0[k] = x
            if inside and not on:
                r1[k] = x - 1; k += 1
            inside = on
        if inside:
            r1[k] = W - 1; k += 1
        rowptr[y + 1] = k
    return ry, r0, r1, rowptr


@njit(cache=True)
def _track(r0, r1, rowptr, H):
    n = len(r0)
    seg = np.full(n, -1, np.int64); nup = np.zeros(n, np.int32); ndn = np.zeros(n, np.int32); upidx = np.full(n, -1, np.int64)
    for y in range(1, H):
        a, b = rowptr[y - 1], rowptr[y]; c, d = rowptr[y], rowptr[y + 1]
        u = a
        for r in range(c, d):
            while u < b and r1[u] + 1 < r0[r]: u += 1
            v = u
            while v < b and r0[v] <= r1[r] + 1:
                nup[r] += 1; ndn[v] += 1; upidx[r] = v; v += 1
    ns = 0
    for y in range(H):
        for r in range(rowptr[y], rowptr[y + 1]):
            if nup[r] == 1 and ndn[upidx[r]] == 1:
                seg[r] = seg[upidx[r]]
            else:
                seg[r] = ns; ns += 1
    return seg, nup, ndn, ns


@njit(cache=True)
def _bridge(prob, y0, x0, y1, x1, lam, band):
    """banded Viterbi from (y0, x0) to (y1, x1), one x per row; cost = -log p (capped) + lam * (dx - slope)^2"""
    H, W = prob.shape
    n = y1 - y0 + 1
    slope = (x1 - x0) / (n - 1)
    K = int(abs(slope)) + 2
    lo = max(0, int(min(x0, x1)) - band); hi = min(W - 1, int(max(x0, x1)) + band)
    S = hi - lo + 1
    INF = 1e18
    cost = np.full(S, INF); cost[int(x0) - lo] = 0.0
    bp = np.zeros((n, S), np.int16)
    new = np.empty(S)
    for k in range(1, n):
        y = y0 + k
        for s in range(S):
            best = INF; arg = 0
            for dx in range(-K, K + 1):
                p = s - dx
                if p < 0 or p >= S: continue
                c = cost[p] + lam * (dx - slope) ** 2
                if c < best: best = c; arg = dx
            pv = prob[y, lo + s] if y < H else 0
            e = -np.log((pv + 1.0) / 256.0)
            if e > 3.0: e = 3.0
            new[s] = best + e; bp[k, s] = arg
        cost[:] = new
    xs = np.empty(n, np.int64); s = int(x1) - lo; xs[n - 1] = s + lo
    for k in range(n - 1, 0, -1):
        s = s - bp[k, s]; xs[k - 1] = s + lo
    return xs


def _fit(xs, ys, L, top):
    """x and slope dx/dy at one end of a chain, linear fit over L rows (skipping the 3 rows at the very end)"""
    n = len(xs)
    if top: sl = slice(min(3, max(0, n - 5)), min(n, L + 3))
    else: sl = slice(max(0, n - L - 3), max(5, n - 3) if n > 5 else n)
    x, y = xs[sl], ys[sl]
    if len(x) < 5 or y[-1] == y[0]: return 0.0, 0.0
    s = np.polyfit(y, x, 1)[0]
    return float(np.clip(s, -6, 6)), min(1.0, len(x) / L)


def _assign(cand, ACCEPT):
    """cand: list of (cost, i, j); min-cost matching with a reject option, per connected block of the candidate graph"""
    if not cand: return []
    c = np.array([t[0] for t in cand]); I = np.array([t[1] for t in cand]); J = np.array([t[2] for t in cand])
    ui, ii = np.unique(I, return_inverse=True); uj, jj = np.unique(J, return_inverse=True)
    ni, nj = len(ui), len(uj)
    g = coo_matrix((np.ones(len(c)), (ii, ni + jj)), shape=(ni + nj, ni + nj))
    _, lab = connected_components(g, directed=False)
    out = []
    order = np.argsort(lab[ii], kind="stable")
    blocks = np.split(order, np.flatnonzero(np.diff(lab[ii][order])) + 1)
    for bl in blocks:
        bi, bii = np.unique(ii[bl], return_inverse=True); bj, bjj = np.unique(jj[bl], return_inverse=True)
        a, b = len(bi), len(bj)
        if a * b > 250_000:                                      # very large block: greedy
            used_i, used_j = set(), set()
            for k in bl[np.argsort(c[bl])]:
                if ii[k] in used_i or jj[k] in used_j: continue
                used_i.add(ii[k]); used_j.add(jj[k]); out.append((int(ui[ii[k]]), int(uj[jj[k]])))
            continue
        BIG = 1e6; half = ACCEPT / 2
        M = np.full((a + b, b + a), BIG)
        M[bii, bjj] = c[bl]
        M[np.arange(a), b + np.arange(a)] = half
        M[a + np.arange(b), np.arange(b)] = half
        M[a:, b:] = 0.0
        r, q = linear_sum_assignment(M)
        for x, y in zip(r, q):
            if x < a and y < b and M[x, y] < ACCEPT:
                out.append((int(ui[bi[x]]), int(uj[bj[y]])))
    return out


def safe_split(c, LIM=1_900_000):
    res, cur, L, prev = [], [], 0.0, None
    for q in c:
        if q is None:
            if cur and cur[-1] is not None: cur.append(None)
            prev = None; continue
        if prev is not None: L += ((q[0] - prev[0]) ** 2 + (q[1] - prev[1]) ** 2) ** 0.5
        if L > LIM and cur: res.append(cur); cur = []; L = 0.0
        cur.append(q); prev = q
    if cur: res.append(cur)
    out = []
    for r in res:
        while r and r[-1] is None: r.pop()
        if sum(q is not None for q in r) >= 2: out.append(r)
    return out


def curves_from_prob(prob, image=None, **kw):
    P = dict(DEFAULTS); P.update(kw)
    prob = np.ascontiguousarray(prob, dtype=np.uint8); H, W = prob.shape
    ry, r0, r1, rowptr = _runs(prob, np.uint8(min(255, int(round(P["THRESHOLD"] * 255)))))
    if len(ry) == 0: return []
    seg, nup, ndn, ns = _track(r0, r1, rowptr, H)
    order = np.argsort(seg, kind="stable"); st = np.flatnonzero(np.r_[True, np.diff(seg[order]) != 0]); en = np.r_[st[1:], len(order)]
    cx = (r0 + r1) * 0.5
    # segments: keep long enough ones; short pieces that start at a merge and end at a split (a crossing) are dropped
    segs = []
    for s, e in zip(st, en):
        idx = order[s:e]; n = len(idx)
        if n < P["MIN_SEG"]: continue
        if n < P["MERGED_MAX"] and nup[idx[0]] >= 2 and ndn[idx[-1]] >= 2: continue
        segs.append(idx)
    if not segs: return []
    if image is not None and image.ndim == 3: img = image
    else: img = None
    # chains: lists of (xs, ys) arrays
    chains = []
    for idx in segs:
        xs = cx[idx].astype(np.float64); ys = ry[idx].astype(np.int64)
        if img is not None:
            col = img[ys, np.clip(np.rint(xs).astype(int), 0, W - 1)].astype(np.float64).mean(0)
        else: col = np.zeros(3)
        chains.append(dict(parts=[(xs, ys)], col=col, n=len(xs)))

    def feats(ch):
        xs = np.concatenate([p[0] for p in ch["parts"][-3:]]); ys = np.concatenate([p[1] for p in ch["parts"][-3:]])
        bs, bc = _fit(xs, ys, P["FIT"], False)
        xs2 = np.concatenate([p[0] for p in ch["parts"][:3]]); ys2 = np.concatenate([p[1] for p in ch["parts"][:3]])
        ts, tc = _fit(xs2, ys2, P["FIT"], True)
        return (ys2[0], xs2[0], ts, tc, ys[-1], xs[-1], bs, bc)

    for GAP, _ in P["ROUNDS"]:
        if len(chains) < 2: break
        F = np.array([feats(c) for c in chains], float)
        ty, tx, ts, tc, by, bx, bs, bc = F.T
        cols = np.array([c["col"] for c in chains])
        o = np.argsort(ty); tys = ty[o]
        cand = []
        for i in range(len(chains)):
            js = o[np.searchsorted(tys, by[i], side="right"):np.searchsorted(tys, by[i] + GAP, side="right")]
            if len(js) == 0: continue
            g = ty[js] - by[i]
            pi = bx[i] + bs[i] * g; pj = tx[js] - ts[js] * g
            err = 0.5 * (np.abs(tx[js] - pi) + np.abs(bx[i] - pj))
            tol = P["DX_BASE"] + P["DX_SLOPE"] * g + 2.0 * (2 - bc[i] - tc[js])
            m = err <= 3 * tol
            if not m.any(): continue
            js, g, err, tol = js[m], g[m], err[m], tol[m]
            cd = np.linalg.norm(cols[js] - cols[i], axis=1)
            dsl = np.abs(bs[i] - ts[js]) * np.minimum(bc[i], tc[js])
            # probability along the straight bridge (sampled at <= 40 points)
            pm = np.empty(len(js))
            for k, (j, gg) in enumerate(zip(js, g)):
                if gg <= 2: pm[k] = 1.0; continue
                t = np.linspace(0, 1, int(min(40, gg + 1)))[1:-1]
                yy = (by[i] + t * gg).astype(int); xx = np.clip(np.rint(bx[i] + t * (tx[j] - bx[i])).astype(int), 0, W - 1)
                pm[k] = prob[yy, xx].mean() / 255.0
            cost = (err / tol) + P["W_GAP"] * g + P["W_COL"] * cd + P["W_PROB"] * (1 - pm) * min(1.0, 1.0) + P["W_SLOPE"] * dsl
            keep = np.argsort(cost)[:P["TOPK"]]
            cand += [(float(cost[k]), i, int(js[k])) for k in keep if cost[k] < P["ACCEPT"]]
        links = _assign(cand, P["ACCEPT"])
        if not links: continue
        nxt = {i: j for i, j in links}; has_prev = set(nxt.values())
        new = []
        for h in range(len(chains)):
            if h in has_prev: continue
            ch = dict(parts=list(chains[h]["parts"]), col=chains[h]["col"] * chains[h]["n"], n=chains[h]["n"]); k = h
            while k in nxt:
                k = nxt[k]; c = chains[k]; ch["parts"] += c["parts"]; ch["col"] = ch["col"] + c["col"] * c["n"]; ch["n"] += c["n"]
            ch["col"] = ch["col"] / ch["n"]; new.append(ch)
        chains = new

    chains = [c for c in chains if c["n"] >= P["MIN_TRACK"]]
    chains.sort(key=lambda c: -c["n"])
    out = []
    for ch in chains[:P["MAX_CURVES"]]:
        cur = []; parts = ch["parts"]; acc_x = [parts[0][0]]; acc_y = [parts[0][1]]
        def flush():
            if not acc_x: return
            pts = np.column_stack([np.concatenate(acc_x), np.concatenate(acc_y)]).astype(float)
            if len(pts) >= 2:
                if cur: cur.append(None)
                cur.extend(np.rint(approximate_polygon(pts, P["SIMPLIFY"])).astype(int).tolist())
        for a, b in zip(parts[:-1], parts[1:]):
            y0, x0, y1, x1 = int(a[1][-1]), float(a[0][-1]), int(b[1][0]), float(b[0][0])
            g = y1 - y0
            if g > 1 and g <= P["FILL_MAX"]:
                xs = _bridge(prob, y0, int(round(x0)), y1, int(round(x1)), P["LAM"], 12)
                yy = np.arange(y0, y1 + 1)
                pm = prob[yy, xs].mean() / 255.0
                if g <= P["FILL_ALWAYS"] or pm >= P["FILL_PMIN"]:
                    acc_x.append(xs[1:-1].astype(float)); acc_y.append(yy[1:-1])
                    acc_x.append(b[0]); acc_y.append(b[1]); continue
            elif g <= 1:
                acc_x.append(b[0]); acc_y.append(b[1]); continue
            flush(); acc_x = [b[0]]; acc_y = [b[1]]
        flush()
        out.extend(safe_split(cur))
    return [c for c in out if sum(q is not None for q in c) >= 2][:P["MAX_CURVES"]]
