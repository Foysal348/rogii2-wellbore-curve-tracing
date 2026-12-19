"""E23 Phase 5: image-conditioned edit ranker. Data side (numpy / cv2 only, no torch).
One 1,600-row window -> 5 base channels at 512 x 384 (RGB min-pooled, E7 ink map max-pooled, mask of all baseline curves),
plus, per edit, 3 channels drawn on the fly (curve removed, curve added, changed region). Labels: exact window-score change from the table code."""
import numpy as np, cv2
import e23_editor as ED

HR, WR, WIN = 512, 384, 1600


def window_image(rgb, prob, ya):
    """rgb H x W x 3 uint8, prob H x W uint8 (E7 ink map) -> 4 x 512 x 384 uint8 (thin dark lines survive: min filter before area resize)"""
    H, W = prob.shape; a, b = max(ya, 0), min(ya + WIN, H)
    c = np.full((WIN, W, 3), 255, np.uint8); p = np.zeros((WIN, W), np.uint8)
    if b > a: c[a - ya:b - ya] = rgb[a:b]; p[a - ya:b - ya] = prob[a:b]
    k = np.ones((int(np.ceil(WIN / HR)), int(np.ceil(W / WR))), np.uint8)
    c = cv2.resize(cv2.erode(c, k), (WR, HR), interpolation=cv2.INTER_AREA); p = cv2.resize(cv2.dilate(p, k), (WR, HR), interpolation=cv2.INTER_AREA)
    return np.concatenate([c.transpose(2, 0, 1), p[None]], 0)


def reduce(curve, ya, W):
    """polyline (list of [x, y] / None, image px) -> list of int32 k x 2 arrays in window pixels of the 512 x 384 grid"""
    out = []
    for P in ED.split(curve):
        q = np.empty_like(P); q[:, 0] = P[:, 0] * WR / W; q[:, 1] = (P[:, 1] - ya) * HR / WIN
        q = np.rint(q).astype(np.int32); keep = np.r_[True, np.any(q[1:] != q[:-1], 1)]; q = q[keep]
        if len(q): out.append(q)
    return out


def member_polys(x, final, OF, W):
    """polylines of every member of a window (same order as x['src'] / x['ids'])"""
    nm = {6: "CR", 7: "CRR", 8: "FIN"}; ya = x["ya"]; out = []
    for code, i in x["ids"]:
        if code == 0: c = ED.clip_rows(final[i], ya, ya + WIN - 1e-3)
        elif 1 <= code <= 5: c = x["bank"][i]
        else: c = ED.clip_rows(OF[nm[code]][0][i], ya, ya + WIN - 1e-3)
        out.append(reduce(c, ya, W))
    return out


def draw(img, polys, th):
    for q in polys:
        if len(q) == 1: cv2.circle(img, (int(q[0, 0]), int(q[0, 1])), max(th // 2, 1), 255, -1)
        else: cv2.polylines(img, [q.reshape(-1, 1, 2)], False, 255, th)


def prep_window(x, rgb, prob, final, OF, W, labelled):
    polys = member_polys(x, final, OF, W); base = np.zeros((HR, WR), np.uint8)
    for m in np.flatnonzero(x["src"] == 0): draw(base, polys[m], 1)
    img = np.concatenate([window_image(rgb, prob, x["ya"]), base[None]], 0)
    d = dict(ya=x["ya"], img=img, polys=polys, src=x["src"], t=x["t"], bc=x["bc"], X=x["X"].astype(np.float32))
    if labelled: d.update(y=x["y"], s0=x["s0"])
    return d


def edit_channels(w, j):
    """3 x 512 x 384 uint8: removed curve, added curve, changed region (thick)"""
    o = np.zeros((3, HR, WR), np.uint8); t = int(w["t"][j]); bi, ci = (int(v) for v in w["bc"][j])
    if t in (0, 2) and bi >= 0: draw(o[0], w["polys"][bi], 2); draw(o[2], w["polys"][bi], 11)
    if t in (1, 2) and ci >= 0: draw(o[1], w["polys"][ci], 2); draw(o[2], w["polys"][ci], 11)
    return o


def tab(X):
    """table features -> bounded inputs for the MLP branch (signed log, NaN -> -5)"""
    X = np.asarray(X, np.float32); return np.nan_to_num(np.sign(X) * np.log1p(np.abs(X)), nan=-5.0, posinf=5.0, neginf=-5.0).astype(np.float32)
