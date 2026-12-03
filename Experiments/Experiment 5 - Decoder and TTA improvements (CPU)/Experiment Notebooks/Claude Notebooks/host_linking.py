import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize
HOST = dict(THRESHOLD=0.15, MIN_LINK=20, GAP_MAX=1500, COL_MAX=110, DX_BASE=12, DX_SLOPE=0.06, ABOVE=15, W_GAP=0.05, W_COL=0.3, MIN_TRACK=100, MAX_CURVES=300)

def stage_a(mask, image, MIN_LINK):
    """host curves_from_mask up to the linking: pieces of every skeleton component, their end points and colour"""
    H, W = mask.shape; ys, xs = np.nonzero(skeletonize(mask))
    if len(ys) < MIN_LINK: return None
    key = ys.astype(np.int64) * W + xs; n = len(key); edges = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H); nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk); pos[pos >= n] = n - 1; hit = key[pos] == nk
        edges.append((np.flatnonzero(ok)[hit], pos[hit]))
    a = np.concatenate([e[0] for e in edges]); b = np.concatenate([e[1] for e in edges])
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    ncomp, comp = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
    nj = (deg[a] < 3) & (deg[b] < 3)
    _, chain = connected_components(coo_matrix((np.ones(nj.sum(), np.int8), (a[nj], b[nj])), shape=(n, n)), directed=False)
    order = np.argsort(chain, kind="stable"); groups = np.split(order, np.flatnonzero(np.diff(chain[order])) + 1)
    size = np.bincount(comp); parts = {}
    for g in groups:
        if len(g) < 3 or deg[g[0]] >= 3 or size[comp[g[0]]] < MIN_LINK: continue
        pts = approximate_polygon(np.column_stack([xs[g], ys[g]]).astype(float), 1.0)
        if len(pts) >= 2: parts.setdefault(int(comp[g[0]]), []).append(pts)
    comps = np.array(sorted(parts))
    if len(comps) == 0: return None
    o = np.argsort(comp, kind="stable"); sc = comp[o]; st = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]]); en = np.r_[st[1:], n] - 1
    first = dict(zip(sc[st].tolist(), o[st].tolist())); last = dict(zip(sc[st].tolist(), o[en].tolist()))
    fi = np.array([first[int(c)] for c in comps]); la = np.array([last[int(c)] for c in comps])
    colour = np.stack([np.bincount(comp, weights=image[ys, xs, k].astype(float), minlength=ncomp) / np.maximum(size, 1) for k in range(3)], 1)[comps]
    return dict(comps=comps, parts=parts, size=size, ty=ys[fi].astype(float), tx=xs[fi].astype(float),
                by=ys[la].astype(float), bx=xs[la].astype(float), colour=colour)

def stage_b(A, P):
    """host linking + MIN_TRACK with the numbers in P"""
    if A is None: return []
    comps, parts, size = A["comps"], A["parts"], A["size"]
    root = {int(c): int(c) for c in comps}
    def find_root(x):
        while root[x] != x: root[x] = root[root[x]]; x = root[x]
        return x
    if len(comps) > 1:
        ty, tx, by, bx, colour = A["ty"], A["tx"], A["by"], A["bx"], A["colour"]
        by_top = np.argsort(ty); tys = ty[by_top]; cand = []
        for i in range(len(comps)):
            js = by_top[np.searchsorted(tys, by[i] - P["ABOVE"]):np.searchsorted(tys, by[i] + P["GAP_MAX"], side="right")]; js = js[js != i]
            if len(js) == 0: continue
            gap = np.maximum(ty[js] - by[i], 0); dx = np.abs(tx[js] - bx[i]); cd = np.linalg.norm(colour[js] - colour[i], axis=1)
            m = (dx <= P["DX_BASE"] + P["DX_SLOPE"] * gap) & (cd <= P["COL_MAX"])
            cand += [(d + P["W_GAP"] * g_ + P["W_COL"] * c, i, int(j)) for j, g_, d, c in zip(js[m], gap[m], dx[m], cd[m])]
        cand.sort(); has_next, has_prev = set(), set()
        for _, i, j in cand:
            if i in has_next or j in has_prev: continue
            ri, rj = find_root(int(comps[i])), find_root(int(comps[j]))
            if ri == rj: continue
            root[ri] = rj; has_next.add(i); has_prev.add(j)
    tracks = {}
    for c in comps: tracks.setdefault(find_root(int(c)), []).append(int(c))
    items = sorted([(sum(int(size[c]) for c in v), v) for v in tracks.values() if sum(int(size[c]) for c in v) >= P["MIN_TRACK"]], key=lambda t: -t[0])
    out = []
    for _, v in items[:P["MAX_CURVES"]]:
        cur, first_part = [], True
        for c in v:
            for p in parts[c]:
                if not first_part: cur.append(None)
                first_part = False; cur += np.rint(p).astype(int).tolist()
        out.append(cur)
    return [p for c in out for p in safe_split(c)][:P["MAX_CURVES"]]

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

