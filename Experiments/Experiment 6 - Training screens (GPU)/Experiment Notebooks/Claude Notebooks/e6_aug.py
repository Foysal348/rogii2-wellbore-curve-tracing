# Experiment 6 helper functions. build_e6.py copies single functions from this file into the notebook of the variant
# that uses them (fenced with "# [E6-Sx] begin/end"), so every variant only carries the code of its own change.
# The same functions are tested locally on synthetic crops in e6_aug_test.py.
import numpy as np
import torch
import torch.nn.functional as F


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


def pair_stats(rows, near=15.0, run=200, stride=1, side_min=2.0, max_step=20, want_pts=False):
    """Crossings and near-parallel pairs of a well's GT curves (gt_rows output).
    crossing = the side of curve a vs curve b (|dx| >= side_min) changes between two rows <= max_step apart;
    near-parallel pair = a pair with a run of >= run consecutive rows with |dx| < near.
    Returns (n_crossings, n_near_parallel_pairs, points (k, 2) float32 [y, x]) - points of the crossings and of both
    curves along the near-parallel runs (every 2nd row), only if want_pts."""
    nc, npar, pts = 0, 0, []
    for i in range(len(rows)):
        a = rows[i]; ya0, ya1 = a["ymin"], a["ymin"] + len(a["x"]) - 1
        for j in range(i + 1, len(rows)):
            b = rows[j]; yb0, yb1 = b["ymin"], b["ymin"] + len(b["x"]) - 1
            lo, hi = max(ya0, yb0), min(ya1, yb1)
            if hi - lo < 2: continue
            xa = a["x"][lo - ya0:hi - ya0 + 1:stride]; xb = b["x"][lo - yb0:hi - yb0 + 1:stride]
            d = xa - xb; ok = ~np.isnan(d); yy = lo + stride * np.arange(len(d))
            v = np.flatnonzero(ok & (np.abs(np.nan_to_num(d)) >= side_min))
            if len(v) > 1:
                sd = np.sign(d[v]); ch = np.flatnonzero((sd[1:] != sd[:-1]) & ((v[1:] - v[:-1]) * stride <= max_step))
                nc += len(ch)
                if want_pts:
                    for k in ch:
                        m = (v[k] + v[k + 1]) // 2
                        xm = np.nanmean([xa[v[k]], xa[v[k + 1]], xb[v[k]], xb[v[k + 1]]])
                        pts.append((yy[m], xm))
            close = np.flatnonzero(ok & (np.abs(np.nan_to_num(d, nan=1e9)) < near))
            if len(close):
                found = False
                for r in np.split(close, np.flatnonzero(np.diff(close) > 1) + 1):
                    if (r[-1] - r[0] + 1) * stride >= run:
                        found = True
                        if want_pts:
                            s = r[::max(1, 2 // stride)]
                            pts += list(zip(yy[s], xa[s])) + list(zip(yy[s], xb[s]))
                if found: npar += 1
    P = np.asarray(pts, np.float32).reshape(-1, 2) if want_pts else np.zeros((0, 2), np.float32)
    return nc, npar, P


def _vis_rows(r, y0, h):
    """rows y0..y0+h-1 of a gt_rows curve: (local row idx, x) for the rows where the curve is defined"""
    a, b = max(y0, r["ymin"]), min(y0 + h, r["ymin"] + len(r["x"]))
    if b - a < 1: return np.zeros(0, np.int64), np.zeros(0, np.float32)
    xs = r["x"][a - r["ymin"]:b - r["ymin"]]; ok = ~np.isnan(xs)
    return (np.arange(a, b) - y0)[ok], xs[ok]


def add_decoy(img, msk, y0, x0, rows, drng):
    """[S1] parallel decoy (8th + 23rd place). img (h, w, 3) uint8 crop (changed in place), msk (h, w) its label (unchanged),
    (y0, x0) the crop origin in the well, rows = gt_rows of the well. Pick a GT curve with >= 1/3 of the crop height
    visible, a span from the first third to >= 2/3, shift |d| ~ U(5, 15) px with a random sign (>= 60 % inside the crop,
    never within 4 px of another GT curve); copy a band of +-(stroke half-width + 2) px of the real pixels and alpha-blend
    it with s ~ U(0.72, 0.97), or (half the time) redraw the stroke in a grid/text-like colour. Label pixels are never
    overwritten. Returns a short description or None."""
    h, w = msk.shape
    vis = []
    for k, r in enumerate(rows):
        ly, lx = _vis_rows(r, y0, h); lx = lx - x0
        inside = (lx >= 0) & (lx <= w - 1)
        if inside.sum() >= 2: vis.append((k, ly[inside], lx[inside]))
    cand = [v for v in vis if len(v[1]) >= h / 3]
    if not cand: return None
    k, yy, xx = cand[int(drng.integers(len(cand)))]
    L = len(yy); s = int(drng.integers(0, max(1, L // 3)))
    lo = min(max(s + 16, 2 * L // 3), L)
    e = int(drng.integers(lo, L + 1))
    if e - s < 16: return None
    yy, xx = yy[s:e], xx[s:e]
    mag = float(drng.uniform(5, 15)); shifts = [mag, -mag]; drng.shuffle(shifts)
    others = []
    for k2, r in enumerate(rows):
        if k2 == k: continue
        oy, ox = _vis_rows(r, y0, h)
        if len(oy): od = np.full(h, np.nan, np.float32); od[oy] = ox - x0; others.append(od)
    viable = []
    for d in shifts:
        xd = xx + d
        if np.mean((xd >= 0) & (xd <= w - 1)) < 0.6: continue
        if any(np.any(np.abs(od[yy] - xd) <= 4) for od in others): continue   # NaN compares False
        viable.append(d)
    if not viable: return None
    d = viable[int(drng.integers(len(viable)))]
    # stroke half-width: label run length through the curve centre, median over up to 24 rows of the span
    wid = []
    for i in np.linspace(0, len(yy) - 1, min(24, len(yy))).astype(int):
        r_, c_ = int(yy[i]), int(np.clip(np.rint(xx[i]), 0, w - 1))
        if not msk[r_, c_]: continue
        a_ = c_; b_ = c_
        while a_ > 0 and msk[r_, a_ - 1]: a_ -= 1
        while b_ < w - 1 and msk[r_, b_ + 1]: b_ += 1
        wid.append(b_ - a_ + 1)
    hw = int(np.ceil(np.median(wid) / 2)) if wid else 1
    hw = min(hw, 6)
    s_ = float(drng.uniform(0.72, 0.97)); redraw = drng.random() < 0.5
    src = img.copy()
    if redraw:   # grid/text-like colour: a dark non-label pixel of this crop, else a random grey
        lum = src.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        cand_px = np.flatnonzero(((lum < np.median(lum) - 40) & (msk == 0)).ravel())
        colour = (src.reshape(-1, 3)[cand_px[int(drng.integers(len(cand_px)))]].astype(np.float32) if len(cand_px) >= 30
                  else np.full(3, float(drng.integers(40, 160)), np.float32))
    band = hw if redraw else hw + 2
    for delta in range(-band, band + 1):
        a = np.rint(xx + delta).astype(np.int64); b = np.rint(xx + d + delta).astype(np.int64); r_ = yy.astype(np.int64)
        keep = (a >= 0) & (a < w) & (b >= 0) & (b < w)
        r_, a, b = r_[keep], a[keep], b[keep]
        free = msk[r_, b] == 0
        r_, a, b = r_[free], a[free], b[free]
        val = colour[None, :] if redraw else src[r_, a].astype(np.float32)
        img[r_, b] = np.clip(s_ * val + (1 - s_) * src[r_, b].astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
    return f"curve {k} rows {len(yy)} d {d:+.1f} hw {hw} s {s_:.2f} {'redraw' if redraw else 'copy'}"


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


def hard_mask(pts, y0, x0, h, w, radius=6):
    """[S6] 1 within `radius` px of the given hard points (GT crossings / near-parallel runs), crop coordinates"""
    import cv2
    out = np.zeros((h, w), np.uint8)
    if len(pts) == 0: return out
    m = (pts[:, 0] >= y0 - radius) & (pts[:, 0] < y0 + h + radius) & (pts[:, 1] >= x0 - radius) & (pts[:, 1] < x0 + w + radius)
    if not m.any(): return out
    big = np.zeros((h + 2 * radius, w + 2 * radius), np.uint8)
    q = np.rint(pts[m] - np.array([y0 - radius, x0 - radius], np.float32)).astype(np.int64)
    q = q[(q[:, 0] >= 0) & (q[:, 0] < big.shape[0]) & (q[:, 1] >= 0) & (q[:, 1] < big.shape[1])]
    big[q[:, 0], q[:, 1]] = 1
    big = cv2.dilate(big, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))
    return big[radius:radius + h, radius:radius + w]


def row_blank(x, arng, p=0.5):
    """[S3] row blanking with labels kept (23rd place): with prob p per crop, 1-3 horizontal bands of height 6..H/12 rows
    set to the crop's background colour (per-channel median). x (N, 3, H, W) float 0..1; arng: numpy Generator."""
    N, _, H, W = x.shape
    rows = np.zeros((N, 1, H, 1), bool)
    for n in range(N):
        if arng.random() >= p: continue
        for _ in range(int(arng.integers(1, 4))):
            hb = int(arng.integers(6, max(7, H // 12 + 1))); st = int(arng.integers(0, H - hb + 1)); rows[n, 0, st:st + hb] = True
    if not rows.any(): return x
    med = x.flatten(2).median(dim=2).values.view(N, 3, 1, 1)
    return torch.where(torch.from_numpy(rows).to(x.device), med, x)


def photometric(x, gen, p=0.5):
    """[S7] 23rd/8th-place photometric augmentation, each part with prob p per crop: smooth multiplicative gain drift
    exp(U(.08,.25) * smooth field); correlated noise (0.82 smooth + 0.35 white) * U(2,5)/255; gain U(.65,1.45).
    x (N, 3, H, W) float 0..1; gen: torch.Generator on x's device."""
    N, _, H, W = x.shape; dv = x.device
    def u(a, b): return a + (b - a) * torch.rand(N, 1, 1, 1, generator=gen, device=dv)
    def on(): return (torch.rand(N, 1, 1, 1, generator=gen, device=dv) < p).float()
    def smooth(k):
        f = F.interpolate(torch.randn(N, 1, k, k, generator=gen, device=dv), size=(H, W), mode="bicubic", align_corners=False)
        f = f - f.mean((2, 3), keepdim=True); return f / (f.std((2, 3), keepdim=True) + 1e-6)
    x = x * torch.exp(on() * u(0.08, 0.25) * smooth(4))
    noise = (0.82 * smooth(max(2, H // 8)) + 0.35 * torch.randn(N, 1, H, W, generator=gen, device=dv)) * u(2, 5) / 255
    x = x + on() * noise
    g = u(0.65, 1.45); m = on()
    x = x * (m * g + (1 - m))
    return x.clamp(0, 1)


def robust_norm(x):
    """[S7] per-image, per-channel robust median/MAD normalisation (before the imagenet normalisation):
    z = (x - median) / max(1.4826 MAD, 0.1), clipped to +-10, mapped to 0.5 + z / 20 (background ~0.5)."""
    f = x.float().flatten(2)
    med = f.median(dim=2, keepdim=True).values
    mad = (f - med).abs().median(dim=2, keepdim=True).values
    z = ((f - med) / (1.4826 * mad).clamp_min(0.1)).clamp(-10, 10)
    return (0.5 + z / 20).view_as(x)
