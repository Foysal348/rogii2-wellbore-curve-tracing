# E5 decoder = E3 decoder (e3_decoder.py, unchanged algorithm with the defaults) + optional switches, all OFF by default:
#   #9  robust emission:   EMIT_CAP / EMIT_KIND (Viterbi fill: hard cap or soft log1p cap of -log p);
#                          LINK_PROB 'cap' | 'cauchy' (bridge-probability cost in linking from capped / log1p -log p, LINK_CAP)
#   #10 stiffer prior:     W_SLOPE, LAM above default; W_SMAG slope-magnitude penalty in linking, SMAG_FILL in the fill
#   #11 two-witness rule:  WITNESS_LINK (a link other than the purely geometric choice needs better slope AND better bridge
#                          probability); WITNESS_FILL (a long fill needs probability AND slope agreement with both ends)
#   #13 temperature:       TEMP (fixed logit temperature on path probabilities), TEMP_NEFF (T = clip(2/n_eff, .25, 4),
#                          n_eff = n (1 - rho1) / (1 + rho1) of the row scores along the path)
#   #14 self-calibrated ink: W_INK (colour of the bridge pixels vs the ink model of the two chains, linking),
#                          W_INKE (colour term in the fill emission), W_WIDTH (stroke-width difference, linking;
#                          WIDTH_GRAY_ONLY: only on colourless images)
#   #15 spurious pruning:  REL_PMIN / REL_LEN (drop chains whose mean probability / length is below that share of the image median)
# E18 = E5 decoder (copied unchanged) + E18 switches (all OFF by default, see DEFAULTS): per-window output (WIN_MIN / WIN_CHAIN),
# wide runs as two points (WIDE_PX), overlapping links (OVERLAP), no steep straight fills (STEEP), wrap-around links (WRAP_G / WRAP_C).
# Source: Write-up/AUDIT_2026-12-06.md "Second pass / Decoder code".
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon

DEFAULTS = dict(THRESHOLD=0.35, MIN_SEG=6, MERGED_MAX=80, FIT=30, ROUNDS=((40, 1.0), (400, 1.0), (2000, 1.0)),
                DX_BASE=15.0, DX_SLOPE=0.04, W_GAP=0.002, W_COL=0.01, W_PROB=0.5, W_SLOPE=1.0, ACCEPT=8.0,
                TOPK=6, FILL_MAX=600, FILL_PMIN=0.25, FILL_ALWAYS=25, LAM=2.0, MIN_TRACK=400, MAX_CURVES=300, SIMPLIFY=1.0,
                # E5 options (defaults = E3 behaviour)
                EMIT_CAP=3.0, EMIT_KIND=0, LINK_PROB="lin", LINK_CAP=3.0, W_SMAG=0.0, SMAG_FILL=0.0,
                WITNESS_LINK=False, WITNESS_FILL=False, WIT_SLOPE_TOL=0.5, TEMP=None, TEMP_NEFF=False,
                W_INK=0.0, W_INKE=0.0, W_WIDTH=0.0, WIDTH_GRAY_ONLY=False, REL_PMIN=0.0, REL_LEN=0.0,
                # E18 options (defaults = E5 behaviour)
                WIN_MIN=0,        # >0: per-window output. Chains are kept if >= WIN_CHAIN rows; each 1,600-row window piece is kept if it
                WIN_CHAIN=0,      #     covers >= WIN_MIN rows; pieces are packed into lanes (null between windows) -> no whole-well MIN_TRACK
                WIDE_PX=0,        # >0: a run wider than WIDE_PX px gives two points (near end, far end) instead of its centre
                OVERLAP=0,        # >0: a chain may link to one whose top starts up to OVERLAP rows above its bottom
                STEEP=0.0,        # >0: a gap whose straight slope |dx|/gap > STEEP is not filled (null inside the same curve)
                WRAP_G=0, WRAP_C=3.0)   # >0: chains whose gap <= WRAP_G rows may link with any dx (wrap-around) at cost WRAP_C + colour
E3_KEYS = ("THRESHOLD", "MIN_SEG", "MERGED_MAX", "FIT", "ROUNDS", "DX_BASE", "DX_SLOPE", "W_GAP", "W_COL", "W_PROB", "W_SLOPE",
           "ACCEPT", "TOPK", "FILL_MAX", "FILL_PMIN", "FILL_ALWAYS", "LAM", "MIN_TRACK", "MAX_CURVES", "SIMPLIFY")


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
    """E3 banded Viterbi (unchanged): cost = -log p (capped at 3) + lam * (dx - slope)^2"""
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


@njit(cache=True)
def _bridge_x(prob, y0, x0, y1, x1, lam, band, cap, kind, smag, extra):
    """E5 banded Viterbi: emission = min(-log p, cap) (kind 0) or cap*log1p(-log p / cap) (kind 1) + extra[k, s];
    transition = lam * (dx - slope)^2 + smag * |dx|"""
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
    use_extra = extra.shape[0] == n
    for k in range(1, n):
        y = y0 + k
        for s in range(S):
            best = INF; arg = 0
            for dx in range(-K, K + 1):
                p = s - dx
                if p < 0 or p >= S: continue
                c = cost[p] + lam * (dx - slope) ** 2 + smag * abs(dx)
                if c < best: best = c; arg = dx
            pv = prob[y, lo + s] if y < H else 0
            e = -np.log((pv + 1.0) / 256.0)
            if kind == 0:
                if e > cap: e = cap
            else:
                e = cap * np.log1p(e / cap)
            if use_extra: e += extra[k, s]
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


def _temper(pm, T):
    """logit temperature on a probability in [0, 1]"""
    q = np.clip(pm, 1e-3, 1 - 1e-3)
    return 1.0 / (1.0 + np.exp(-np.log(q / (1 - q)) / T))


def _neff_T(v):
    """T = clip(2 / n_eff, 0.25, 4), n_eff = n (1 - rho1) / (1 + rho1) from the lag-1 autocorrelation of the row scores v"""
    n = len(v)
    if n < 3: return 1.0
    d = v - v.mean(); den = float((d * d).sum())
    rho = float((d[1:] * d[:-1]).sum() / den) if den > 1e-12 else 1.0
    rho = min(max(rho, -0.99), 0.99)
    neff = n * (1 - rho) / (1 + rho)
    return float(np.clip(2.0 / max(neff, 1e-6), 0.25, 4.0))


def curves_from_prob(prob, image=None, **kw):
    P = dict(DEFAULTS); P.update(kw)
    prob = np.ascontiguousarray(prob, dtype=np.uint8); H, W = prob.shape
    ry, r0, r1, rowptr = _runs(prob, np.uint8(min(255, int(round(P["THRESHOLD"] * 255)))))
    if len(ry) == 0: return []
    seg, nup, ndn, ns = _track(r0, r1, rowptr, H)
    order = np.argsort(seg, kind="stable"); st = np.flatnonzero(np.r_[True, np.diff(seg[order]) != 0]); en = np.r_[st[1:], len(order)]
    cx = (r0 + r1) * 0.5
    segs = []
    for s, e in zip(st, en):
        idx = order[s:e]; n = len(idx)
        if n < P["MIN_SEG"]: continue
        if n < P["MERGED_MAX"] and nup[idx[0]] >= 2 and ndn[idx[-1]] >= 2: continue
        segs.append(idx)
    if not segs: return []
    if image is not None and image.ndim == 3: img = image
    else: img = None
    INK = P["W_INK"] > 0 or P["W_INKE"] > 0; WID = P["W_WIDTH"] > 0
    chains = []
    WIDE = P["WIDE_PX"]
    for idx in segs:
        xs = cx[idx].astype(np.float64); ys = ry[idx].astype(np.int64)
        if WIDE > 0 and ((r1[idx] - r0[idx] + 1) > WIDE).any():     # [E18] wide run -> near end then far end (colour_rows L64-68)
            ex, ey, prev = [], [], None
            for k in idx:
                a, b = float(r0[k]), float(r1[k])
                if b - a + 1 > WIDE:
                    p = prev if prev is not None else (a + b) / 2
                    n0, f0 = (a, b) if abs(a - p) <= abs(b - p) else (b, a)
                    ex += [n0, f0]; ey += [ry[k], ry[k]]; prev = f0
                else:
                    c = (a + b) / 2; ex.append(c); ey.append(ry[k]); prev = c
            xs = np.array(ex, np.float64); ys = np.array(ey, np.int64)
        if img is not None:
            pix = img[ys, np.clip(np.rint(xs).astype(int), 0, W - 1)].astype(np.float64)
            col = pix.mean(0)
        else: col = np.zeros(3); pix = None
        ch = dict(parts=[(xs, ys)], col=col, n=len(xs))
        if INK: ch["csd"] = float(np.linalg.norm(pix - col, axis=1).mean()) if pix is not None else 0.0
        if WID: ch["w"] = float((r1[idx] - r0[idx] + 1).mean())
        chains.append(ch)
    gray = False
    if WID and P["WIDTH_GRAY_ONLY"]:
        cc = np.array([c["col"] for c in chains]); gray = bool(img is not None and (cc.max(1) - cc.min(1)).max() < 25)
    use_width = WID and (not P["WIDTH_GRAY_ONLY"] or gray)
    LINKP = P["LINK_PROB"]; TT = P["TEMP"]; TN = P["TEMP_NEFF"]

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
        OVL = P["OVERLAP"]; WG = P["WRAP_G"]
        for i in range(len(chains)):
            js = o[np.searchsorted(tys, by[i] - OVL, side="right"):np.searchsorted(tys, by[i] + GAP, side="right")]
            if OVL > 0: js = js[(js != i) & (ty[js] > ty[i])]          # [E18] overlap: j must start below i's top
            if len(js) == 0: continue
            if WG > 0:                                                  # [E18] wrap-around: short gap, any dx, colour must agree
                gw = ty[js] - by[i]; mw = (gw <= WG) & (gw > -OVL - 1) & (np.abs(tx[js] - bx[i]) > 3 * (P["DX_BASE"] + P["DX_SLOPE"] * np.maximum(gw, 1)))
                for j in js[mw]:
                    cw = P["WRAP_C"] + P["W_COL"] * float(np.linalg.norm(cols[j] - cols[i]))
                    if cw < P["ACCEPT"]: cand.append((cw, i, int(j)))
            g = np.maximum(ty[js] - by[i], 1)
            pi = bx[i] + bs[i] * g; pj = tx[js] - ts[js] * g
            err = 0.5 * (np.abs(tx[js] - pi) + np.abs(bx[i] - pj))
            tol = P["DX_BASE"] + P["DX_SLOPE"] * g + 2.0 * (2 - bc[i] - tc[js])
            m = err <= 3 * tol
            if not m.any(): continue
            js, g, err, tol = js[m], g[m], err[m], tol[m]
            cd = np.linalg.norm(cols[js] - cols[i], axis=1)
            dsl = np.abs(bs[i] - ts[js]) * np.minimum(bc[i], tc[js])
            pm = np.empty(len(js)); ink = np.zeros(len(js))
            for k, (j, gg) in enumerate(zip(js, g)):
                if gg <= 2: pm[k] = 1.0; continue
                t = np.linspace(0, 1, int(min(40, gg + 1)))[1:-1]
                yy = (by[i] + t * gg).astype(int); xx = np.clip(np.rint(bx[i] + t * (tx[j] - bx[i])).astype(int), 0, W - 1)
                if LINKP == "lin" and TT is None and not TN:
                    pm[k] = prob[yy, xx].mean() / 255.0                     # E3
                else:
                    v = prob[yy, xx] / 255.0
                    if LINKP == "lin": q = v.mean()
                    else:
                        nl = -np.log((prob[yy, xx] + 1.0) / 256.0); c_ = P["LINK_CAP"]
                        if LINKP == "cap": q = 1.0 - np.minimum(nl, c_).mean() / c_
                        else: q = 1.0 - np.log1p(nl / c_).mean() / np.log1p(np.log(256.0) / c_)
                    if TT is not None: q = _temper(q, TT)
                    if TN: q = _temper(q, _neff_T(v))
                    pm[k] = q
                if P["W_INK"] > 0 and img is not None:
                    ref = 0.5 * (cols[i] + cols[j]); sc = 15.0 + 1.5 * 0.5 * (chains[i]["csd"] + chains[j]["csd"])
                    d = np.linalg.norm(img[yy, xx].astype(np.float64) - ref, axis=1)
                    ink[k] = np.minimum(d / sc, 1.0).mean()
            cost = (err / tol) + P["W_GAP"] * g + P["W_COL"] * cd + P["W_PROB"] * (1 - pm) * min(1.0, 1.0) + P["W_SLOPE"] * dsl
            if P["W_SMAG"] > 0: cost = cost + P["W_SMAG"] * np.abs(tx[js] - bx[i]) / np.maximum(g, 1.0)
            if P["W_INK"] > 0: cost = cost + P["W_INK"] * ink
            if use_width:
                wi = chains[i]["w"]; wj = np.array([chains[j]["w"] for j in js])
                cost = cost + P["W_WIDTH"] * np.abs(wj - wi) / np.maximum(np.maximum(wj, wi), 1.0)
            keep = np.argsort(cost)[:P["TOPK"]]
            if P["WITNESS_LINK"] and len(js) > 1:
                k0 = int(np.argmin(err / tol + P["W_GAP"] * g))          # conservative: geometry only
                keep = [k for k in keep if k == k0 or (dsl[k] <= dsl[k0] + 1e-9 and pm[k] >= pm[k0] - 1e-9)]
            cand += [(float(cost[k]), i, int(js[k])) for k in keep if cost[k] < P["ACCEPT"]]
        links = _assign(cand, P["ACCEPT"])
        if not links: continue
        nxt = {i: j for i, j in links}; has_prev = set(nxt.values())
        new = []
        for h in range(len(chains)):
            if h in has_prev: continue
            ch = dict(parts=list(chains[h]["parts"]), col=chains[h]["col"] * chains[h]["n"], n=chains[h]["n"]); k = h
            extra = [x for x in ("csd", "w") if x in chains[h]]
            for x in extra: ch[x] = chains[h][x] * chains[h]["n"]
            while k in nxt:
                k = nxt[k]; c = chains[k]; ch["parts"] += c["parts"]; ch["col"] = ch["col"] + c["col"] * c["n"]; ch["n"] += c["n"]
                for x in extra: ch[x] = ch[x] + c[x] * c["n"]
            ch["col"] = ch["col"] / ch["n"]
            for x in extra: ch[x] = ch[x] / ch["n"]
            new.append(ch)
        chains = new

    WINM = P["WIN_MIN"] > 0
    chains = [c for c in chains if c["n"] >= (P["WIN_CHAIN"] if WINM else P["MIN_TRACK"])]
    if (P["REL_PMIN"] > 0 or P["REL_LEN"] > 0) and len(chains) > 1:
        mp = np.array([np.mean([prob[p[1], np.clip(np.rint(p[0]).astype(int), 0, W - 1)].mean() for p in c["parts"]]) for c in chains])
        nn_ = np.array([c["n"] for c in chains], float)
        ok = (mp >= P["REL_PMIN"] * np.median(mp)) & (nn_ >= P["REL_LEN"] * np.median(nn_))
        chains = [c for c, k in zip(chains, ok) if k]
    chains.sort(key=lambda c: -c["n"])
    E5FILL = (P["EMIT_CAP"] != 3.0 or P["EMIT_KIND"] != 0 or P["SMAG_FILL"] > 0 or P["W_INKE"] > 0)
    empty = np.zeros((0, 0))
    out = []; dense = []                                            # [E18] dense: per chain, list of dense (n, 2) parts
    STEEP = P["STEEP"]
    for ch in (chains if WINM else chains[:P["MAX_CURVES"]]):
        cur = []; dparts = []; parts = ch["parts"]; acc_x = [parts[0][0]]; acc_y = [parts[0][1]]
        def flush():
            if not acc_x: return
            pts = np.column_stack([np.concatenate(acc_x), np.concatenate(acc_y)]).astype(float)
            if len(pts) >= 2:
                if WINM: dparts.append(pts); return
                if cur: cur.append(None)
                cur.extend(np.rint(approximate_polygon(pts, P["SIMPLIFY"])).astype(int).tolist())
        for a, b in zip(parts[:-1], parts[1:]):
            y0, x0, y1, x1 = int(a[1][-1]), float(a[0][-1]), int(b[1][0]), float(b[0][0])
            g = y1 - y0
            if STEEP > 0 and g >= 1 and abs(x1 - x0) / g > STEEP:      # [E18] wrap / jump: null inside the same curve, no diagonal
                flush(); acc_x = [b[0]]; acc_y = [b[1]]; continue
            if g > 1 and g <= P["FILL_MAX"]:
                if not E5FILL:
                    xs = _bridge(prob, y0, int(round(x0)), y1, int(round(x1)), P["LAM"], 12)
                else:
                    ex = empty
                    if P["W_INKE"] > 0 and img is not None:
                        band = 12; lo = max(0, int(min(round(x0), round(x1))) - band); hi = min(W - 1, int(max(round(x0), round(x1))) + band)
                        yy_ = np.minimum(np.arange(y0, y1 + 1), H - 1)
                        sc = 15.0 + 1.5 * ch.get("csd", 0.0)
                        d = np.linalg.norm(img[yy_][:, lo:hi + 1].astype(np.float64) - ch["col"], axis=2)
                        ex = P["W_INKE"] * np.minimum(d / sc, 1.0)
                    xs = _bridge_x(prob, y0, int(round(x0)), y1, int(round(x1)), P["LAM"], 12, float(P["EMIT_CAP"]), int(P["EMIT_KIND"]),
                                   float(P["SMAG_FILL"]), np.ascontiguousarray(ex))
                yy = np.arange(y0, y1 + 1)
                pm = prob[yy, xs].mean() / 255.0
                if TT is not None or TN:
                    v = prob[yy, xs] / 255.0
                    if TT is not None: pm = _temper(pm, TT)
                    if TN: pm = _temper(pm, _neff_T(v))
                ok = g <= P["FILL_ALWAYS"] or pm >= P["FILL_PMIN"]
                if ok and P["WITNESS_FILL"] and g > P["FILL_ALWAYS"]:
                    sb, cb = _fit(a[0], a[1], P["FIT"], False); st_, ct = _fit(b[0], b[1], P["FIT"], True)
                    bsl = (x1 - x0) / g; tl = P["WIT_SLOPE_TOL"]
                    ok = (cb == 0 or abs(bsl - sb) <= tl) and (ct == 0 or abs(bsl - st_) <= tl)
                if ok:
                    acc_x.append(xs[1:-1].astype(float)); acc_y.append(yy[1:-1])
                    acc_x.append(b[0]); acc_y.append(b[1]); continue
            elif g <= 1:
                acc_x.append(b[0]); acc_y.append(b[1]); continue
            flush(); acc_x = [b[0]]; acc_y = [b[1]]
        flush()
        if WINM: dense.append(dparts)
        else: out.extend(safe_split(cur))
    if WINM: return _pack_windows(dense, P)
    return [c for c in out if sum(q is not None for q in c) >= 2][:P["MAX_CURVES"]]


WINDOW = 1600


def _pack_windows(dense, P):
    """[E18] per-window output: each chain's dense parts are cut at the metric's 1,600-row windows (absolute multiples of 1,600);
    a (chain, window) piece is kept if it covers >= WIN_MIN distinct rows; in every window the pieces are sorted by rows and put
    in lanes 0, 1, 2, ... (null between windows), so one output curve holds at most one chain per window."""
    pieces = {}                                                     # window -> list of (rows, [dense subparts])
    for dparts in dense:
        byw = {}
        for pts in dparts:
            w = (pts[:, 1] // WINDOW).astype(np.int64)
            cut = np.flatnonzero(np.diff(w)) + 1
            for sub, ww in zip(np.split(pts, cut), np.split(w, cut)):
                if len(sub) >= 2: byw.setdefault(int(ww[0]), []).append(sub)
        for w, subs in byw.items():
            rows = len(np.unique(np.concatenate([s[:, 1] for s in subs]).astype(np.int64)))
            if rows >= P["WIN_MIN"]: pieces.setdefault(w, []).append((rows, subs))
    lanes = []
    for w in sorted(pieces):
        L = sorted(pieces[w], key=lambda t: -t[0])[:P["MAX_CURVES"]]
        for k, (_, subs) in enumerate(L):
            while len(lanes) <= k: lanes.append([])
            for s in subs:
                q = np.rint(approximate_polygon(s, P["SIMPLIFY"])).astype(int).tolist()
                if len(q) < 2: continue
                if lanes[k]: lanes[k].append(None)
                lanes[k].extend(q)
    out = []
    for l in lanes: out.extend(safe_split(l))
    return [c for c in out if sum(q is not None for q in c) >= 2][:P["MAX_CURVES"]]
