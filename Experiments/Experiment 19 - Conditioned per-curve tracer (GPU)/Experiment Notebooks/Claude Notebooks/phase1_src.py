# %% [markdown]
# # E19 phase 1 (CPU): label round-trip ceiling (A), label-to-ink (B), augmentation fidelity (C), close curves (D)

# %%
# E19 phase 1 (CPU, no training): data / label checks before the full run (Write-up/PLAN.md rule 6, research 2026-12-07).
#  A. round-trip ceiling of our training label: GT polyline -> per-512-row-block 1-px LINE_8 raster (thin_mask, as tracer_label)
#     -> per-row target x = mean of the target pixels (as LossWrap xt) -> polyline -> official metric.  Also argmax = round(x).
#     Reference "exact" = GT x per row (E17).  ECG 3rd W3:21-34 picked its label from such a round-trip ceiling.
#  B. label-to-ink alignment: on isolated GT rows (no other curve within 10 px), offset of the ink centre (image, and mask PNG)
#     from the GT x, by image kind.  ECG 2nd W2:40-44 (+0.82 from label fidelity), 12th W12:84 (1-sample phase -1.4).
#  D. close curves: share of GT curve-rows whose nearest other curve is within 3 / 5 px, by kind (need for higher resolution).
# Inputs: split_v1 DEV + CONFIRM wells (embedded below), competition data under /kaggle/input. Uses e8_ceil.py (= notebook gt_rows /
# thin_mask, code-identical, checked 2026-12-07) and the official metric.py.
import os, sys, io, json, time
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from skimage.measure import approximate_polygon
T0 = time.time(); ROOT = "/kaggle/input"; OUT = "/kaggle/working/phase1"; os.makedirs(OUT, exist_ok=True)
_FOUND = {}
def find(name):
    if name in _FOUND: return _FOUND[name]
    for dp, dn, fn in os.walk(ROOT):
        if name in dn or name in fn: _FOUND[name] = os.path.join(dp, name); return _FOUND[name]
        if dp[len(ROOT):].count(os.sep) > 6: dn[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
sys.path.insert(0, "/kaggle/working"); import e8_ceil as C
WELLS = pd.read_csv(io.StringIO(WELLS_CSV), dtype={"id": str})            # embedded below by build_phase1.py (split_v1)
PART, SHARD = "PART_VALUE", "SHARD_VALUE"
if SHARD != "ALL": WELLS = WELLS[WELLS.split == SHARD].reset_index(drop=True)
_GT = {}
for p in sorted(WELLS.part.unique()):
    df = pd.read_csv(find(f"train_curves_{p}.csv"), dtype={"id": str}); df = df[df.id.isin(WELLS.id)]
    for r in df.itertuples(): _GT[r.id] = (r.curves, r.zone)
WELLS = WELLS[WELLS.id.isin(_GT)].reset_index(drop=True)
print("wells", len(WELLS), WELLS.kind.value_counts().to_dict(), "| native metric:", metric._NATIVE is not None, flush=True)

def windows(gt_cell, pred_cell, zone_cell):                             # E17 e17_src.py:28-41 (unchanged)
    zone = metric._parse_zone(zone_cell)
    if metric._NATIVE is not None:
        r = metric._native_well(gt_cell, pred_cell, zone, metric.WINDOW)
        if r is not None: return r[0]
    gt = metric._parse_curves(gt_cell, ValueError, "solution"); pred = metric._parse_curves(pred_cell, metric.ParticipantVisibleError, "pred")
    zone = np.asarray(zone, float); G_all, P_all = metric._Parts(gt), metric._Parts(pred); res = []; ch = metric.WINDOW
    for ya in np.arange(np.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        res.append(metric._match(G, P_all.window(zc)))
    return res

def to_poly(ys, xs):
    """rows + x (NaN = none) -> polyline with nulls (stride 1, approximate_polygon 0.5 as E17)"""
    ok = np.isfinite(xs); idx = np.flatnonzero(ok); out = []
    for run in (np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []):
        if len(run) < 2: continue
        pts = np.column_stack([xs[run], ys[run]]).astype(float)
        if len(pts) > 2: pts = approximate_polygon(pts, 0.5)
        if out: out.append(None)
        out.extend(np.round(pts, 2).tolist())
    return out

def label_x(r, W, BLK=512):
    """per-row target x of one curve exactly as training builds it: thin_mask of the curve in 512-row blocks, x = mean of pixels"""
    y0c = r["ymin"]; n = len(r["x"]); xs = np.full(n, np.nan, np.float32)
    for y0 in range((y0c // BLK) * BLK, y0c + n, BLK):
        m = C.thin_mask([r], y0, 0, BLK, W)
        rows = np.flatnonzero(m.any(1))
        for ly in rows:
            gy = y0 + ly - y0c
            if 0 <= gy < n: xs[gy] = np.flatnonzero(m[ly]).mean()
    return xs

def job_A(k):
    w = WELLS.iloc[k]; gt_cell, zone_cell = _GT[w.id]
    try:
        rows = C.gt_rows(json.loads(gt_cell)); W = int(w.W) + 8
        res = {}; lanes = {"exact": [], "label_mean": [], "label_argmax": []}
        close3 = close5 = tot = 0
        dense = {}
        for r in rows:
            ys = np.arange(r["ymin"], r["ymin"] + len(r["x"])); xe = r["x"].astype(np.float64)
            xl = label_x(r, W).astype(np.float64)
            # rows that exist in GT but have no label pixel (or the reverse) count as label misses
            res.setdefault("rows_gt", 0); res.setdefault("rows_lab_missing", 0); res.setdefault("rows_lab_extra", 0); res.setdefault("abs_err_sum", 0.0)
            g, l = np.isfinite(xe), np.isfinite(xl)
            res["rows_gt"] += int(g.sum()); res["rows_lab_missing"] += int((g & ~l).sum()); res["rows_lab_extra"] += int((~g & l).sum())
            both = g & l; res["abs_err_sum"] += float(np.abs(xe[both] - xl[both]).sum())
            res.setdefault("err_gt1", 0); res["err_gt1"] += int((np.abs(xe[both] - xl[both]) > 1).sum())
            res.setdefault("err_gt2", 0); res["err_gt2"] += int((np.abs(xe[both] - xl[both]) > 2).sum())
            for name, xx in (("exact", xe), ("label_mean", xl), ("label_argmax", np.where(np.isfinite(xl), np.round(xl), np.nan))):
                p = to_poly(ys, xx)
                if len([q for q in p if q is not None]) >= 2: lanes[name].append(p)
            dense[id(r)] = (ys, xe)
        # D: nearest other curve per row
        items = list(dense.values())
        for i, (ys, xe) in enumerate(items):
            best = np.full(len(ys), np.inf)
            for j, (ys2, xe2) in enumerate(items):
                if i == j: continue
                a, b = max(ys[0], ys2[0]), min(ys[-1], ys2[-1])
                if b < a: continue
                d = np.abs(xe[a - ys[0]:b - ys[0] + 1] - xe2[a - ys2[0]:b - ys2[0] + 1])
                seg = best[a - ys[0]:b - ys[0] + 1]; best[a - ys[0]:b - ys[0] + 1] = np.fmin(seg, np.where(np.isfinite(d), d, np.inf))
            ok = np.isfinite(xe); tot += int(ok.sum()); close3 += int((ok & (best <= 3)).sum()); close5 += int((ok & (best <= 5)).sum())
        res.update(close_tot=tot, close3=close3, close5=close5)
        sc = {}
        for name, L in lanes.items():
            if len(L) > metric.MAX_CURVES: L = L[:metric.MAX_CURVES]
            wv = windows(gt_cell, json.dumps(L, separators=(",", ":")), zone_cell)
            sc[name] = float(np.mean([x[0] for x in wv])) if wv else np.nan
        return k, sc, res, ""
    except Exception as e:
        import traceback; return k, {}, {}, "FAILED " + repr(e)[:150] + traceback.format_exc()[-400:]

def ink_offsets(img_dark, rowsel, xs, thr, R=6):
    """centre of the ink run nearest to x (within +-R px) for each selected row; NaN if no ink"""
    out = np.full(len(rowsel), np.nan)
    Wd = img_dark.shape[1]
    for i, (y, x) in enumerate(zip(rowsel, xs)):
        a, b = int(max(0, np.floor(x) - R)), int(min(Wd, np.ceil(x) + R + 1))
        if b - a < 3: continue
        d = img_dark[y, a:b] >= thr
        if not d.any(): continue
        idx = np.flatnonzero(d); runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        cen = np.array([a + run.mean() for run in runs]); out[i] = cen[np.argmin(np.abs(cen - x))]
    return out

def job_B(k):
    w = WELLS.iloc[k]; gt_cell, zone_cell = _GT[w.id]
    try:
        rows = C.gt_rows(json.loads(gt_cell))
        g = cv2.imread(f"{find('train_images_' + w.part)}/{w.id}.tif", cv2.IMREAD_GRAYSCALE)
        if g is None: return k, None, "no image"
        dark = (255 - g).astype(np.int16)
        thr_img = max(40, cv2.threshold((255 - g), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
        M = cv2.imread(f"{find('train_masks_' + w.part)}/{w.id}.png", cv2.IMREAD_GRAYSCALE)
        H = g.shape[0]; rng = np.random.default_rng(k); recs = []
        allx = {}
        for ci, r in enumerate(rows):
            ys = np.arange(r["ymin"], r["ymin"] + len(r["x"])); allx[ci] = (ys, r["x"])
        for ci, (ys, xe) in allx.items():
            ok = np.isfinite(xe) & (ys < H)
            sel = np.flatnonzero(ok)
            if len(sel) == 0: continue
            sel = sel[rng.choice(len(sel), min(400, len(sel)), replace=False)]
            iso = np.ones(len(sel), bool)
            for cj, (ys2, xe2) in allx.items():
                if cj == ci: continue
                yy = ys[sel]; j = yy - ys2[0]; inb = (j >= 0) & (j < len(xe2))
                d = np.full(len(sel), np.inf); d[inb] = np.abs(xe2[j[inb]] - xe[sel][inb]); d[~np.isfinite(d)] = np.inf
                iso &= d > 10
            sel = sel[iso]
            if len(sel) == 0: continue
            yy, xx = ys[sel], xe[sel].astype(np.float64)
            oi = ink_offsets(dark, yy, xx, thr_img)
            om = ink_offsets(M.astype(np.int16), yy, xx, 1) if M is not None and M.shape[0] == H else np.full(len(yy), np.nan)
            recs.append(dict(curve=ci, n=len(yy), img=(oi - xx), mask=(om - xx)))
        return k, recs, ""
    except Exception as e:
        import traceback; return k, None, "FAILED " + repr(e)[:150] + traceback.format_exc()[-300:]

def job_C(k):
    """C: donor augmentation (3rd place utils/augmentation.py, verbatim, applied like TRAIN_TF) on real crops with tracer-style label
    bits (1 target, 2 guide = target here, 4 others). Per transform and for the full pipeline: target rows kept, rows split into
    >1 run, label pixels that still sit on ink (dark within 1 px), rows where the label stays but the ink was erased (dropout)."""
    import albumentations as A
    sys.path.insert(0, "/kaggle/working"); from donor_aug import get_train_augmentation
    w = WELLS.iloc[k]; gt_cell, _ = _GT[w.id]
    try:
        rows = C.gt_rows(json.loads(gt_cell))
        X = cv2.imread(f"{find('train_images_' + w.part)}/{w.id}.tif", cv2.IMREAD_COLOR)
        if X is None: return k, [], "no image"
        X = cv2.cvtColor(X, cv2.COLOR_BGR2RGB); H, Wd = X.shape[:2]; rng = np.random.default_rng(k); np.random.seed(k)
        g0 = cv2.cvtColor(X, cv2.COLOR_RGB2GRAY); thr = max(40, cv2.threshold(255 - g0, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
        import copy
        full = get_train_augmentation(None); TF = {"full": full}                       # per-transform: the donor's own objects, p -> 1
        for nm, t in zip(["dropout", "perlin", "degrade", "colour", "elastic", "hflip", "vflip"], full.transforms):
            t1 = copy.deepcopy(t); t1.p = 1.0; TF[nm] = A.Compose([t1], p=1.0)
        out = []
        for t in range(6):
            r = rows[int(rng.integers(len(rows)))]
            y0 = int(np.clip(r["ymin"] + rng.integers(0, max(1, len(r["x"]) - 512)), 0, max(0, H - 512))); x0 = 0
            xs = r["x"][max(0, y0 - r["ymin"]):max(0, y0 - r["ymin"]) + 512]; xs = xs[np.isfinite(xs)]
            if len(xs): x0 = int(np.clip(np.median(xs) - 256, 0, max(0, Wd - 512)))
            img = np.full((512, 512, 3), 255, np.uint8); hh, ww = min(512, H - y0), min(512, Wd - x0); img[:hh, :ww] = X[y0:y0 + hh, x0:x0 + ww]
            tgt = C.thin_mask([r], y0, x0, 512, 512); oth = C.thin_mask([q for q in rows if q is not r], y0, x0, 512, 512)
            lab = ((tgt > 0) * 3 | (oth > 0) * 4).astype(np.uint8); tgt = tgt > 0
            if tgt.sum() < 64: continue
            for name, tf in TF.items():
                a = tf(image=img, mask=lab[..., None]); im2, lb2 = a["image"], np.asarray(a["mask"]).reshape(512, 512)
                t2 = (lb2 & 1) > 0; gd2 = (lb2 & 2) > 0; dark2 = (255 - cv2.cvtColor(im2, cv2.COLOR_RGB2GRAY)) >= thr
                dark2d = cv2.dilate(dark2.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0      # ink within 1 px
                rows0, rows2 = int(tgt.any(1).sum()), int(t2.any(1).sum())
                split = sum(int((np.diff(np.r_[0, t2[y].astype(np.int8), 0]) == 1).sum() > 1) for y in np.flatnonzero(t2.any(1)))
                on_ink = float(dark2d[t2].mean()) if t2.any() else np.nan
                dark0d = cv2.dilate(((255 - g0[y0:y0 + 512, x0:x0 + 512]) >= thr).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                on_ink0 = float(dark0d[tgt[:dark0d.shape[0], :dark0d.shape[1]] > 0].mean())
                hole0 = ((im2 == 0).all(-1) & (img != 0).any(-1)) if name == "dropout" else np.zeros((512, 512), bool)   # black-filled holes
                hole255 = ((im2 == 255).all(-1) & (img != 255).any(-1)) if name == "dropout" else np.zeros((512, 512), bool)
                lab_in_hole0 = float(hole0[t2].mean()) if t2.any() else np.nan; lab_in_hole255 = float(hole255[t2].mean()) if t2.any() else np.nan
                lost = int(sum(1 for y in np.flatnonzero(t2.any(1)) if not dark2d[y][t2[y]].any()))
                out.append(dict(id=w.id, kind=w.kind, tf=name, rows0=rows0, rows2=rows2, split=split, guide_eq_target=bool((gd2 == t2).all()),
                                on_ink0=on_ink0, on_ink=on_ink, rows_label_no_ink=lost,
                                lab_in_hole0=lab_in_hole0, lab_in_hole255=lab_in_hole255, hole0_area=float(hole0.mean()), hole255_area=float(hole255.mean())))
        return k, out, ""
    except Exception as e:
        import traceback; return k, [], "FAILED " + repr(e)[:150] + traceback.format_exc()[-400:]

# %%
if True:
    if "A" in PART:
        RA, RES = [], []
        with Pool(4) as pool:
            for n, (k, sc, res, note) in enumerate(pool.imap_unordered(job_A, range(len(WELLS)))):
                w = WELLS.iloc[k]
                if sc: RA.append(dict(id=w.id, kind=w.kind, split=w.split, **sc)); RES.append(dict(id=w.id, kind=w.kind, **res))
                if note or n % 50 == 0: print(f"  A {n + 1}/{len(WELLS)} {w.id} {note} | {(time.time() - T0) / 60:.1f} min", flush=True)
        RA = pd.DataFrame(RA); RES = pd.DataFrame(RES); RA.to_csv(f"{OUT}/A_scores.csv", index=False); RES.to_csv(f"{OUT}/A_stats.csv", index=False)
        print("\n[A] round-trip Curve-PQ (mean over wells) by kind:\n", RA.groupby("kind")[["exact", "label_mean", "label_argmax"]].mean().round(4).to_string(),
              "\n all:", RA[["exact", "label_mean", "label_argmax"]].mean().round(4).to_dict(),
              "\n DEV:", RA[RA.split == "DEV"][["exact", "label_mean", "label_argmax"]].mean().round(4).to_dict(),
              "\n CONFIRM:", RA[RA.split == "CONFIRM"][["exact", "label_mean", "label_argmax"]].mean().round(4).to_dict(), flush=True)
        s = RES.sum(numeric_only=True)
        print(f"[A] label rows: GT rows {int(s.rows_gt)} | missing in label {s.rows_lab_missing / s.rows_gt:.4f} | extra {s.rows_lab_extra / s.rows_gt:.4f} | "
              f"mean |label x - GT x| {s.abs_err_sum / max(1, s.rows_gt - s.rows_lab_missing):.3f} px | >1 px {s.err_gt1 / s.rows_gt:.4f} | >2 px {s.err_gt2 / s.rows_gt:.4f}")
        for kd, d in RES.groupby("kind"):
            t = d.sum(numeric_only=True); print(f"[D] {kd}: curve-rows with another curve within 3 px {t.close3 / t.close_tot:.4f}, within 5 px {t.close5 / t.close_tot:.4f}")
        t = RES.sum(numeric_only=True); print(f"[D] all: within 3 px {t.close3 / t.close_tot:.4f}, within 5 px {t.close5 / t.close_tot:.4f}", flush=True)
    if "B" in PART:
        NB = int(os.environ.get("P1_NB", 20)); sub = pd.concat([d.sample(min(NB, len(d)), random_state=0) for _, d in WELLS.groupby("kind")])
        idx = [int(i) for i in sub.index]; OUTB = []
        with Pool(4) as pool:
            for n, (k, recs, note) in enumerate(pool.imap_unordered(job_B, idx)):
                w = WELLS.iloc[k]
                if recs: OUTB += [dict(id=w.id, kind=w.kind, curve=r["curve"], src=s, off=float(v)) for r in recs for s in ("img", "mask") for v in r[s]]
                if note or n % 15 == 0: print(f"  B {n + 1}/{len(idx)} {w.id} {note} | {(time.time() - T0) / 60:.1f} min", flush=True)
        B = pd.DataFrame(OUTB); B.to_csv(f"{OUT}/B_offsets.csv", index=False)
        for (kd, src), d in B.groupby(["kind", "src"]):
            o = d.off.values; f = np.isfinite(o); of = o[f]
            print(f"[B] {kd:6s} {src:4s}: isolated rows {len(o)} | no ink within 6 px {1 - f.mean():.4f} | bias (median) {np.median(of) if len(of) else np.nan:+.2f} px | "
                  f"mean {of.mean() if len(of) else np.nan:+.2f} | |off|<=1 {(np.abs(of) <= 1).mean() if len(of) else np.nan:.3f} | |off|>2 {(np.abs(of) > 2).mean() if len(of) else np.nan:.3f}")
        cur = B[B.src == "img"].groupby(["id", "curve"]).off.apply(lambda s: np.mean(~np.isfinite(s.values) | (np.abs(s.values) > 2)))
        print(f"[B] curves (image) with >30 % rows off-ink or >2 px: {(cur > 0.3).mean():.3f} of {len(cur)}", flush=True)
    if "C" in PART:
        OUTC = []
        with Pool(4) as pool:
            for n, (k, out, note) in enumerate(pool.imap_unordered(job_C, range(len(WELLS)))):
                OUTC += out
                if note or n % 10 == 0: print(f"  C {n + 1}/{len(WELLS)} {WELLS.iloc[k].id} {note} | {(time.time() - T0) / 60:.1f} min", flush=True)
        Cd = pd.DataFrame(OUTC); Cd.to_csv(f"{OUT}/C_aug.csv", index=False)
        for name, d in Cd.groupby("tf"):
            s0, s2 = d.rows0.sum(), d.rows2.sum()
            print(f"[C] {name:9s} crops {len(d)} | target rows kept {s2 / s0:.4f} | rows split >1 run {d.split.sum() / max(1, s2):.4f} | "
                  f"guide==target after aug {d.guide_eq_target.mean():.3f} | label on ink before {d.on_ink0.mean():.3f} after {d.on_ink.mean():.3f} | "
                  f"label rows with ink erased {d.rows_label_no_ink.sum() / max(1, s2):.4f}")
        d = Cd[Cd.tf == "dropout"]
        print(f"[C] dropout holes: black-filled area {d.hole0_area.mean():.4f}, target label px inside black holes {d.lab_in_hole0.mean():.4f} | "
              f"white-filled area {d.hole255_area.mean():.4f}, label px inside white holes {d.lab_in_hole255.mean():.4f}")
        print("[C] by kind (full pipeline):", Cd[Cd.tf == "full"].groupby("kind")[["on_ink0", "on_ink"]].mean().round(3).to_dict(), flush=True)
    print(f"phase1 done in {(time.time() - T0) / 60:.1f} min", flush=True)
