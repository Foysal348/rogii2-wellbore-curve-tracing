"""gt_rows, _vis_rows, thin_mask: copied unchanged from the E19 / E21 notebook (cell 3), the rasteriser the tracer was trained with."""
import numpy as np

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

def _vis_rows(r, y0, h):
    """rows y0..y0+h-1 of a gt_rows curve: (local row idx, x) for the rows where the curve is defined"""
    a, b = max(y0, r["ymin"]), min(y0 + h, r["ymin"] + len(r["x"]))
    if b - a < 1: return np.zeros(0, np.int64), np.zeros(0, np.float32)
    xs = r["x"][a - r["ymin"]:b - r["ymin"]]; ok = ~np.isnan(xs)
    return (np.arange(a, b) - y0)[ok], xs[ok]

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

