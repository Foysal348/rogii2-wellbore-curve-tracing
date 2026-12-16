"""Known inputs for the 83 unreleased feature columns (profile 66-120, links 0-27), built only from parts of the capture we can rebuild:
line table (152), released print columns (66), window context, and the joins with the windows above and below. No labels, no zone."""
import numpy as np
def edges(g):
    """first / last seen row, x and slope there (grid: n x 400, one value per 4 rows, -1 = unseen)"""
    n = len(g); s = g >= 0; has = s.any(1); a = np.where(has, s.argmax(1), 0); b = np.where(has, 399 - s[:, ::-1].argmax(1), 0); k = np.arange(n); gf = g.astype(np.float32)
    def sl(i, d):
        j = np.clip(i + d, 0, 399); ok = s[k, i] & s[k, j] & (i != j); return np.where(ok, (gf[k, j] - gf[k, i]) / np.where(i == j, 1, j - i), 0.0)
    return dict(a=a, b=b, xa=gf[k, a], xb=gf[k, b], sa=sl(a, 8), sb=sl(b, -8), frac=s.mean(1), has=has)
def side(E, N, P, src, gid, E2, N2, P2, src2, gid2, up):
    """20 features of the join with the neighbour window (up: its bottom edge meets our top edge)"""
    n = len(src); o = np.zeros((n, 20), np.float32); o[:, [0, 1, 2, 3, 4]] = 400.0
    if E2 is None or len(src2) == 0: return o
    x, sl, r = (E["xa"], E["sa"], E["a"]) if up else (E["xb"], E["sb"], 399 - E["b"]); x2, s2, r2 = (E2["xb"], E2["sb"], 399 - E2["b"]) if up else (E2["xa"], E2["sa"], E2["a"])
    D = np.abs(x[:, None] - x2[None]); X = np.abs(x[:, None] - (x2 + s2 * (r2 + 1) * (1 if up else -1))[None]); gap = r[:, None] + r2[None]; C = np.where(E["has"][:, None] & E2["has"][None], D + 0.25 * gap, 400.0).clip(max=400.0)
    j = C.argmin(1); k = np.arange(n); o[:, 0] = C.min(1); o[:, 1] = np.minimum(X.min(1), 400); o[:, 2] = np.where(src2[None] == 0, C, 400).min(1); o[:, 3] = np.where(src[:, None] == src2[None], C, 400).min(1); o[:, 4] = np.where((src2[None] != src[:, None]), C, 400).min(1)
    o[:, 5] = (C < 5).sum(1); o[:, 6] = (C < 15).sum(1); o[:, 7] = N2[j, 22]; o[:, 8] = N2[j, 23]; o[:, 9] = src2[j] == 0; o[:, 10] = src2[j] == src; o[:, 11] = gap[k, j]; o[:, 12] = (x - x2[j]).clip(-100, 100); o[:, 13] = (sl - s2[j]).clip(-20, 20)
    q = np.abs(P - P2[j]); o[:, 14] = q.mean(1); o[:, 15] = q[:, :12].mean(1); o[:, 16] = q[:, 12:24].mean(1); o[:, 17] = np.abs(N[:, 30:60] - N2[j, 30:60]).mean(1); W = np.exp(-C / 8.0); o[:, 18] = (W * N2[None, :, 22]).max(1); o[:, 19] = W.sum(1)
    same = (gid[:, None] == gid2[None]) & (gid[:, None] >= 0); o[:, 10] += 2 * same.any(1); return o
TAUS = (3, 6, 10)
def bands(g, src, conf, nb=12):
    """support of every candidate by each of the 5 sources in 12 depth bands (inferred from the value grid of profile 100-103: multiples of 1/12, range 0..5)"""
    n = len(g); s = g >= 0; x = np.where(s, g, -10000).astype(np.float32); e = np.linspace(0, 400, nb + 1).astype(int); A = np.zeros((n, 5, len(TAUS), nb), np.float32); vis = np.stack([s[:, a:b].sum(1) for a, b in zip(e[:-1], e[1:])], 1).astype(np.float32)
    d = np.abs(x[:, None] - x[None]); both = s[:, None] & s[None]
    for t, tau in enumerate(TAUS):
        h = (d <= tau) & both; c = np.stack([h[:, :, a:b].sum(2) for a, b in zip(e[:-1], e[1:])], 2) / np.maximum(vis[:, None], 1)
        for k in range(5):
            j = np.flatnonzero(src == k)
            if len(j): A[:, k, t] = c[:, j].max(1)
    seen = (vis > 0).astype(np.float32); nv = np.maximum(seen.sum(1), 1); mean = (A * seen[:, None, None]).sum(3) / nv[:, None, None]; lo = np.where(seen[:, None, None] > 0, A, 1.0).min(3); cnt = (A > 0.5).sum(1).astype(np.float32); mx = A.max(1); so = np.sort(A, 1)
    o = [mean.reshape(n, -1), lo[:, :, 1], (cnt * seen[:, None]).sum(2) / nv[:, None], cnt.mean(2), np.where(seen[:, None] > 0, cnt, 5).min(2), ((cnt >= 3) * seen[:, None]).sum(2) / nv[:, None], ((cnt <= 1) * seen[:, None]).sum(2) / nv[:, None], A.std(3)[:, :, 1], (so[:, -2] * seen[:, None]).sum(2) / nv[:, None], (so.mean(1) * seen[:, None]).sum(2) / nv[:, None], seen.mean(1)[:, None], A[:, :, 1, 0], A[:, :, 1, -1]]
    return np.concatenate(o, 1).astype(np.float32)
NB = 15 + 5 + 3 + 3 + 3 + 3 + 3 + 5 + 3 + 3 + 1 + 5 + 5
NAMES = [f"n{i}" for i in range(152)] + [f"p{i}" for i in range(66)] + ["src", "n_c", "n_base", "in_base", "n_src", "a", "b", "xa", "xb", "sa", "sb", "frac", "near1", "near2", "near_base", "ovmax", "ovsum", "ov_base", "rank_c", "mean_c"] + [f"pc{i}" for i in range(24)] + [f"up{i}" for i in range(20)] + [f"dn{i}" for i in range(20)] + [f"bd{i}" for i in range(NB)]
def known(rows):
    """rows: list of dicts per window (sorted by top): top, nodes (n x 152), p66 (n x 66), grid (n x 400), overlap (n x n), base (list), gid (n, -1 for non-graph). -> list of feature matrices"""
    T = {int(r["top"]): i for i, r in enumerate(rows)}; E = [edges(r["grid"]) for r in rows]; S = [np.where(r["nodes"][:, 20] < 0, 0, 1 + 2 * r["nodes"][:, 20] + r["nodes"][:, 21]).astype(int) for r in rows]; out = []
    for i, r in enumerate(rows):
        N, P, g, e, s = r["nodes"].astype(np.float32), r["p66"].astype(np.float32), r["grid"], E[i], S[i]; n = len(N); base = np.isin(np.arange(n), r["base"]); ov = r["overlap"].astype(np.float32).copy(); np.fill_diagonal(ov, 0)
        gf = np.where(g >= 0, g, np.nan)[:, ::8].astype(np.float32); d = np.abs(gf[:, None] - gf[None]); ok = np.isfinite(d); m = np.where(ok, d, 0).sum(2) / np.maximum(1, ok.sum(2)); m[ok.sum(2) < 3] = 400; np.fill_diagonal(m, 400); q = np.sort(m, 1) if n > 1 else np.full((n, 2), 400.0)
        cf = N[:, 22]; ctx = np.column_stack((s, np.full(n, n), np.full(n, base.sum()), base, np.array([(s == k).sum() for k in s]), e["a"], e["b"], e["xa"], e["xb"], e["sa"], e["sb"], e["frac"], q[:, 0], q[:, 1] if n > 1 else 400.0 * np.ones(n), np.where(base[None], m, 400).min(1), ov.max(1) if n else 0, ov.sum(1), np.where(base[None], ov, 0).max(1), np.argsort(np.argsort(-cf)), cf - cf.mean()))
        pc = P[:, :24] - P[:, :24].mean(0); f = [N, P, ctx, pc]
        for dy, up in ((-1600, True), (1600, False)):
            k = T.get(int(r["top"]) + dy); f.append(side(e, N, P, s, r["gid"], *((E[k], rows[k]["nodes"], rows[k]["p66"], S[k], rows[k]["gid"]) if k is not None else (None,) * 5), up))
        f.append(bands(g, s, cf)); out.append(np.nan_to_num(np.concatenate(f, 1), nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32))
    return out
