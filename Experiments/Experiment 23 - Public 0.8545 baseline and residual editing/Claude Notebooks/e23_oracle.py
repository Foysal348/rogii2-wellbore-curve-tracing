"""E23 candidate oracles per 1,600-row window, scored with the official F (e23_eval.py).
select  : ADD / DELETE / REPLACE of whole curves. EXHAUSTIVE: exact optimum over every subset of the bank (e23_eval.oracle, Dinkelbach + assignment).
splice  : at most K switches between candidates, allowed only where both run within `delta` px (SPLICE, identity SWAP at a contact) or
          where one ends and the next starts within `gap` rows (JOIN). One dynamic program per GT curve; its objective is rows on the curve
          minus rows off it, so the result is a LOWER bound of the true splice optimum. The chosen paths are then scored with the official F.
Candidates are given as polylines in image pixels, already clipped to one window by the caller or longer (they are clipped here)."""
import numpy as np
from numba import njit
import e23_eval as E
R = 800; YS = 2.0 * np.arange(R) + 1.0
def dense(sampled_pts, ya):
    """official 1-px samples of one curve inside a window -> one x per 2 rows (median of the samples in that row pair), NaN where absent"""
    o = np.full(R, np.nan, np.float32); k = ((sampled_pts[:, 1] - ya) // 2).astype(int); ok = (k >= 0) & (k < R); k, x = k[ok], sampled_pts[ok, 0]
    if len(k) == 0: return o
    s = np.lexsort((x, k)); k, x = k[s], x[s]; st = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]); n = np.diff(np.r_[st, len(k)]); o[k[st]] = x[st + n // 2]; return o
@njit(cache=True)
def _dp(X, V, first, last, K, delta, gap, pen):
    N, Rw = X.shape; NEG = -1e9; S = np.full((K + 1, N), NEG); S[0, :] = 0.0; B = np.full((Rw, K + 1, N), -1, np.int32)
    for r in range(Rw):
        for k in range(K, 0, -1):                                      # switches into a at row r, from the state before this row
            for a in range(N):
                if np.isnan(X[a, r]): continue
                for b in range(N):
                    if b == a or S[k - 1, b] <= NEG: continue
                    ok = (not np.isnan(X[b, r])) and abs(X[a, r] - X[b, r]) <= delta and r > first[b]
                    if not ok and r == first[a] and last[b] < r and r - last[b] <= gap: ok = abs(X[a, r] - X[b, last[b]]) <= 9.0 + 2.8 * 2 * (r - last[b])
                    if ok and S[k - 1, b] - pen > S[k, a]: S[k, a] = S[k - 1, b] - pen; B[r, k, a] = b
        for k in range(K + 1):
            for a in range(N):
                if S[k, a] > NEG: S[k, a] += V[a, r]
    best, bk, ba = NEG, 0, 0
    for k in range(K + 1):
        for a in range(N):
            if S[k, a] > best: best, bk, ba = S[k, a], k, a
    path = np.full(Rw, -1, np.int32); a, k = ba, bk
    for r in range(Rw - 1, -1, -1):
        path[r] = a
        if k > 0 and B[r, k, a] >= 0: a = B[r, k, a]; k -= 1
    return best, bk, path
def splice_paths(Xc, g_pts_list, ya, K=2, delta=6.0, gap=60, pen=6.0, tau=4.0):
    """for every GT curve the best path over the candidates with 1..K switches -> list of (polyline parts, switches) or None"""
    if len(Xc) == 0: return [None] * len(g_pts_list)
    X = np.asarray(Xc, np.float32); s = ~np.isnan(X); first = np.where(s.any(1), s.argmax(1), R).astype(np.int64); last = np.where(s.any(1), R - 1 - s[:, ::-1].argmax(1), -1).astype(np.int64); out = []
    for gp in g_pts_list:
        g = dense(gp, ya); d = np.abs(X - g[None]); V = np.where(s, np.where(d <= tau, 1.0, -1.0), 0.0); on = (V > 0).sum(1)
        use = np.flatnonzero(on >= 20)                                 # candidates that never touch this curve cannot help it
        if len(use) < 2: out.append(None); continue
        use = use[np.argsort(-on[use])[:24]]; b, k, p = _dp(X[use], V[use], first[use], last[use], K, delta, gap // 2, pen)
        if k == 0: out.append(None); continue
        x = X[use][p, np.arange(R)]; ok = ~np.isnan(x); idx = np.flatnonzero(ok)
        if len(idx) < 25: out.append(None); continue
        cut = np.flatnonzero((np.diff(idx) > 1)) + 1; parts = [np.column_stack((x[q], YS[q] + ya)).astype(float) for q in np.split(idx, cut) if len(q) >= 2]; out.append((parts, int(k)))
    return out
def prep(W, parts, z):
    """prepared (official) curve from raw polyline parts, or None"""
    pts, part = W.m._sample_curve(parts); return W.m._prepare_sampled([W.m._Sampled(pts, part)], z) if len(pts) else None
def window(W, w, base, banks, K=2, delta=6.0, gap=60):
    """base / banks[name]: [(id, prepared curve)] inside window w = (ya, z, g). Banks are cumulative in the given order.
    -> dict: S_base, sel_<name> (exact), spl_<name> (DP, K switches), swap_base (DP on the baseline's own curves), counts"""
    ya, z, g = w; nG = len(g); F0 = W.fmat(base, g); S0, _, _ = E.score(F0, len(base), nG); r = dict(y=ya, P=len(base), G=nG, S_base=S0); cur = list(base); F = F0
    def spl(cands, Fc, keep=None, gp=gap):
        P = splice_paths([dense(p.pts, ya) for _, p in cands], [h.pts for h in g], ya, K, delta, gp); rows = [Fc] if len(Fc) else []; n = 0
        for q in P:
            if q is None: continue
            c = prep(W, q[0], z)
            if c is not None:
                q_ = W.fmat([(0, c)], g); rows.append(q_); n += 1
                if keep is not None: keep.append(q_)
        return (E.oracle(np.concatenate(rows), nG)[0] if rows else 0.0), n
    r["sel_base"] = E.oracle(F0, nG)[0]; r["swap_base"], r["n_swap"] = spl(base, F0)
    for name, add in banks:
        cur = cur + list(add); F = np.concatenate([F, W.fmat(add, g)]) if len(add) else F; r["sel_" + name] = E.oracle(F, nG)[0]; r["n_" + name] = len(cur); r["spl_" + name], r["nspl_" + name] = spl(cur, F)
    sw = []; r["repair_base"], r["n_repair"] = spl(base, F0, sw, 0)      # crossing repair only: contact swaps between the baseline's own curves, no joins
    r["sel_all_repair"] = E.oracle(np.concatenate([x for x in [F] + sw if len(x)]), nG)[0] if len(F) or sw else 0.0      # last bank + those repaired curves
    return r
