# [E21] E19 tracer inference: steps 1, 3, 4, 6 of the PLAN inference path as plain functions.
# Uses from the E19 notebook namespace (same code as training): gt_rows, thin_mask, C (= 512).
# Model calls go through NET_FN(batch uint8 (B, 5, C, C), metas) -> float32 logits (B, 2, C, C) (ch 0 = tracer, ch 1 = aux).
import numpy as np
from skimage.measure import approximate_polygon

E21_STRIDE = 448                      # crop rows step: 512 - 64 overlap; each crop owns its middle rows
E21_EDGE = (C - E21_STRIDE) // 2      # 32 rows at the top / bottom of a crop belong to the neighbour
E21_MAXLEN = 1.9e6                    # metric MAX_CURVE_LENGTH 2e6 px per part (metric.py:131-137), split before it (E20 to_poly)
E21_BS = 16
E21_KEEPGAP = int(__import__("os").environ.get("E21_KEEPGAP", 1))   # [E21-gap] 1 = no tracer point inside a guide gap
E21_THR = float(__import__("os").environ.get("E21_THR", 0.08))   # [E21-fix2] peak-probability cut (E20 THR 0.08; guess for K = 512, measured on DEV)

def e21_infer_wrap(m):
    """E19 LossWrap.forward (build_e19.py:162-171), lines unchanged up to the logits: 5-ch normalise, encoder, decoder, coordy, pixel"""
    import torch
    mean5 = torch.tensor([0.485, 0.456, 0.406, 0.0, 0.0]).reshape(1, 5, 1, 1)
    std5 = torch.tensor([0.229, 0.224, 0.225, 1.0, 1.0]).reshape(1, 5, 1, 1)
    @torch.no_grad()
    def fn(image):                                   # image uint8 tensor (B, 5, H, W) on the model's device
        device = image.device
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            x = image.float() / 255; x = (x - mean5.to(device)) / std5.to(device)
            encode = m.encoder(x)
            last, decode = m.decoder(feature=encode[-1], skip=encode[:-1][::-1] + [None, None])
            B, _, H_out, W_out = last.shape
            coordy = torch.arange(H_out, device=device).reshape(1, 1, H_out, 1).repeat(B, 1, 1, W_out)
            coordy = coordy / (H_out - 1) * 2 - 1
            logit = m.pixel(torch.cat([last, coordy], dim=1))
        return logit.float()
    return fn

def _crop(image, y0, x0):
    """C x C crop at (y0, x0), white padding outside the image (training crops pad with 255)"""
    H, W = image.shape[:2]; out = np.full((C, C, 3), 255, np.uint8)
    a, b = max(0, y0), min(H, y0 + C); c, d = max(0, x0), min(W, x0 + C)
    if b > a and d > c: out[a - y0:b - y0, c - x0:d - x0] = image[a:b, c:d]
    return out

def ink_map(image, net_fn):
    """step 1: aux map (sigmoid ch 1 * 255, uint8) of the whole image; guide and others channels empty (= E19 blank crops).
    Tiles of C (training size, so coordy means the same), stride E21_STRIDE, each tile writes its middle part"""
    H, W = image.shape[:2]; out = np.zeros((H, W), np.uint8)
    ys = list(range(-E21_EDGE, max(1, H - E21_EDGE), E21_STRIDE)); xs = list(range(-E21_EDGE, max(1, W - E21_EDGE), E21_STRIDE))
    tiles = [(y, x) for y in ys for x in xs]
    for b in range(0, len(tiles), E21_BS):
        sel = tiles[b:b + E21_BS]; batch = np.zeros((len(sel), 5, C, C), np.uint8)
        for j, (y, x) in enumerate(sel): batch[j, :3] = _crop(image, y, x).transpose(2, 0, 1)
        lg = net_fn(batch, [("ink", y, x) for y, x in sel])
        p = (1.0 / (1.0 + np.exp(-lg[:, 1])) * 255).round().astype(np.uint8)
        for j, (y, x) in enumerate(sel):
            a, c = max(0, y + E21_EDGE), max(0, x + E21_EDGE); bb, d = min(H, y + E21_EDGE + E21_STRIDE), min(W, x + E21_EDGE + E21_STRIDE)
            out[a:bb, c:d] = p[j, a - y:bb - y, c - x:d - x]
    return out

def readout(lg0, kind):
    """step 4 (E20 readouts): lg0 (n, C) tracer logits per row -> x in crop coordinates. top5 = ECG 8th; argmax = ECG 5th"""
    lp = lg0 - lg0.max(1, keepdims=True); p = np.exp(lp); p /= p.sum(1, keepdims=True)
    if kind.startswith("argmax"): x = p.argmax(1).astype(np.float64)
    else:
        K = int(kind.split("@")[0][3:]) if kind.startswith("top") and kind.split("@")[0][3:].isdigit() else 5   # [E21-sel] top5 / top10 (ECG 8th: k=10)
        t5 = np.argpartition(-p, K, axis=1)[:, :K]; w5 = np.take_along_axis(p, t5, 1)
        x = (w5 * t5).sum(1) / w5.sum(1)
    thr = E21_THR if kind == "top5_cut" else (float(kind.split("@")[1]) if "@" in kind else None)   # [E21-sel] "top5@0.05" / "argmax@0.05"
    if thr is not None: x[p.max(1) < thr] = np.nan                       # [E21-fix2] E20 lowconf rule: no point where the net is unsure
    return x                                                            # (real null gaps of a curve inside the chain's y-range)

def to_poly(ys, xs):
    """step 6 (E20 to_poly): rows with x -> polyline parts, approximate_polygon 0.5, split before the 2e6 px part limit"""
    ok = np.isfinite(xs); idx = np.flatnonzero(ok); out = []
    for run in (np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []):
        if len(run) < 2: continue
        pts = np.column_stack([xs[run], ys[run]]).astype(float)
        if len(pts) > 2: pts = approximate_polygon(pts, 0.5)
        pts = np.round(pts, 2); seg = np.r_[0.0, np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))]
        cut = np.flatnonzero(np.diff(np.floor(np.cumsum(seg) / E21_MAXLEN)) > 0) + 1
        for piece in np.split(pts, cut):
            if len(piece) < 2: continue
            if out: out.append(None)
            out.extend(piece.tolist())
    return out

def trace_well(image, chains, net_fn, kinds=("top5", "argmax", "top5_cut")):
    """step 3: chains = polylines of the guide decoder. For each chain k: guide = chain k, others = every other chain
    (1-px lines, thin_mask = the training rasteriser). Crops follow the chain (rows step E21_STRIDE, x centred on the chain's
    median x in the crop rows, gaps of the chain interpolated). Rows kept: the chain's own y-range. Returns {kind: [polyline]}"""
    H, W = image.shape[:2]; R = gt_rows(chains); out = {k: [] for k in kinds}
    jobs = []
    for k, r in enumerate(R):
        n = len(r["x"]); ok = np.isfinite(r["x"])
        if ok.sum() < 2: continue
        xi = np.interp(np.arange(n), np.flatnonzero(ok), r["x"][ok])          # chain x per row, gaps interpolated (crop centre only)
        y_lo, y_hi = r["ymin"], r["ymin"] + n
        a = 0                                                                # [E21-fix1] owned rows [a, b): at most E21_STRIDE rows AND
        while a < n:                                                         # x-span <= E21_STRIDE, so steep curves stay inside the window
            hi = min(n, a + E21_STRIDE); mx = np.maximum.accumulate(xi[a:hi]); mn = np.minimum.accumulate(xi[a:hi])
            b = a + max(1, int(np.searchsorted((mx - mn) > E21_STRIDE, True)))   # first row where the span exceeds the limit
            x0 = int(np.clip(round(float(mx[b - a - 1] + mn[b - a - 1]) / 2) - C // 2, 0, max(0, W - C)))
            jobs.append((k, y_lo + a - E21_EDGE, x0, y_lo + a, y_lo + b)); a = b
    res = {(k, kind): np.full(len(R[k]["x"]), np.nan) for k in {j[0] for j in jobs} for kind in kinds}
    for b in range(0, len(jobs), E21_BS):
        sel = jobs[b:b + E21_BS]; batch = np.zeros((len(sel), 5, C, C), np.uint8)
        for j, (k, y0, x0, _, _) in enumerate(sel):
            batch[j, :3] = _crop(image, y0, x0).transpose(2, 0, 1)
            batch[j, 3] = thin_mask([R[k]], y0, x0, C, C) * 255
            batch[j, 4] = thin_mask([q for i, q in enumerate(R) if i != k], y0, x0, C, C) * 255
        lg = net_fn(batch, sel)
        for j, (k, y0, x0, a, bb) in enumerate(sel):
            y_lo = R[k]["ymin"]                                                  # rows a..bb-1 are crop rows E21_EDGE.. (owned by this crop)
            for kind in kinds:
                res[(k, kind)][a - y_lo:bb - y_lo] = readout(lg[j, 0, a - y0:bb - y0], kind.split("~")[0]) + x0
    for (k, kind), xs in res.items():
        # [E21-gap] keep the guide's null gaps: the tracer only re-places rows the guide covers (diag 013504bb: filled gaps -> spurious 0.17)
        if E21_KEEPGAP: xs[~np.isfinite(R[k]["x"])] = np.nan
        if "~" in kind:                                                  # [E21-dev] "top5~16": no point > 16 px from the guide (guide on
            gx = R[k]["x"]; xs[np.abs(xs - gx) > float(kind.split("~")[1])] = np.nan   # non-curve ink -> tracer wanders; D chosen on SEL)
        p = to_poly(np.arange(R[k]["ymin"], R[k]["ymin"] + len(xs)), xs)
        if sum(q is not None for q in p) >= 2: out[kind].append(p)
    return out
