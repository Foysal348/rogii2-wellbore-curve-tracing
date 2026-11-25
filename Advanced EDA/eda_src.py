# %% [markdown]
# # ROGII 2 — Advanced EDA (v1)
# Data: datasets `asimandia/rogii-wellbore-train` + `asimandia/rogii-wellbore-test` (host instruction).
# Sections: 1 inventory & image sizes · 2 annotation statistics (all 12 batches) · 3 metric units (1600-row windows)
# · 4 geometry: monotonicity, wrap jumps, gaps, crossings · 5 curve colour / dash style from pixels · 6 masks
# · 7 metric sensitivity (what fragmentation / merging / shift / spurious cost) · 8 figures · 9 report.
# All outputs go to /kaggle/working/eda/.

# %%
import os, json, time, math, random, gc, sys, colorsys
import numpy as np, pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "/kaggle/working/eda"; FIG = OUT + "/fig"; os.makedirs(FIG, exist_ok=True)
T0 = time.time(); REPORT = []
random.seed(0); np.random.seed(0)
def rep(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); REPORT.append(s)
def sec(t): rep(f"\n## {t}  (t={time.time()-T0:.0f}s)")
INDEX = {}
for d, dirs, files in os.walk("/kaggle/input"):
    for n in dirs + files: INDEX.setdefault(n, os.path.join(d, n))
    if os.path.basename(d).startswith(("train_images", "train_masks", "test_images")): dirs[:] = []
print([k for k in INDEX if not k.endswith((".tif", ".png"))])

# %% [markdown]
# ## 1. Inventory and image sizes

# %%
sec("1. Inventory and image sizes")
PARTS = [f"b{i:02d}" for i in range(1, 13)]
if "train_manifest.csv" in INDEX:
    man = pd.read_csv(INDEX["train_manifest.csv"], dtype={"id": str})
else:
    man = pd.DataFrame([(f[:-4], p) for p in PARTS for f in os.listdir(INDEX[f"train_images_{p}"]) if f.endswith(".tif")], columns=["id", "part"])
rep("train wells:", len(man), man.part.value_counts().sort_index().to_dict())
rows = []
for p in PARTS:
    d = INDEX[f"train_images_{p}"]
    for i in man.id[man.part == p]:
        f = f"{d}/{i}.tif"
        with Image.open(f) as im: rows.append((i, p, "train", im.size[0], im.size[1], im.mode, os.path.getsize(f)))
for t in ["test_images_01", "test_images_02"]:
    d = INDEX[t]
    for f in sorted(os.listdir(d)):
        if f.endswith(".tif"):
            with Image.open(f"{d}/{f}") as im: rows.append((f[:-4], t, "test", im.size[0], im.size[1], im.mode, os.path.getsize(f"{d}/{f}")))
img = pd.DataFrame(rows, columns=["id", "part", "split", "W", "H", "mode", "bytes"])
img.to_csv(OUT + "/image_sizes.csv", index=False)
rep("modes:", img.groupby("split")["mode"].value_counts().to_dict())
rep(img.groupby("split")[["W", "H"]].describe().round(0).to_string())
rep(img.groupby("part")[["W", "H"]].agg(["median", "max"]).to_string())
rep("total pixels (Gpx): train %.1f  test %.1f" % tuple((img[img.split == s].W * img[img.split == s].H).sum() / 1e9 for s in ["train", "test"]))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for s in ["train", "test"]:
    ax[0].hist(img[img.split == s].H, bins=60, alpha=.5, density=True, label=s); ax[1].hist(img[img.split == s].W, bins=60, alpha=.5, density=True, label=s)
ax[0].set_title("image height (rows)"); ax[1].set_title("image width (px)"); ax[0].legend(); plt.tight_layout(); plt.savefig(FIG + "/01_sizes.png", dpi=90); plt.close()

# %% [markdown]
# ## 2. Annotation statistics (all batches)
# Per well and per curve: counts, gaps, extent, zone, monotonicity (backtracking in y), wrap-like jumps.

# %%
sec("2. Annotation statistics")
def segments(curve):
    seg, cur = [], []
    for p in curve:
        if p is None:
            if len(cur): seg.append(np.asarray(cur, float)); cur = []
        else: cur.append(p)
    if len(cur): seg.append(np.asarray(cur, float))
    return seg
def in_zone(pts, zone):
    m = np.zeros(len(pts), bool)
    for x0, y0, x1, y1 in zone: m |= (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    return m
H_OF = dict(zip(img.id, img.H)); W_OF = dict(zip(img.id, img.W))
WELL, CURV, WIN = [], [], []
B12 = None; SUB_CURVES = {}       # SUB_CURVES: a subset of wells kept in memory for sections 4-8
SUBSET = {p: set(man.id[man.part == p].sample(min(25, (man.part == p).sum()), random_state=1)) for p in PARTS}
for p in PARTS:
    t = time.time()
    df = pd.read_csv(INDEX[f"train_curves_{p}.csv"], dtype={"id": str})
    if p == "b12": B12 = df.copy()
    for i, cs, zs in zip(df.id, df.curves, df.zone):
        curves = json.loads(cs); zone = json.loads(zs)
        if i in SUBSET[p]: SUB_CURVES[i] = (p, curves, zone)
        za = np.asarray(zone, float) if len(zone) else np.zeros((0, 4))
        npts = ngap = 0; ys = []
        for k, c in enumerate(curves):
            seg = segments(c); n = sum(len(s) for s in seg); npts += n; ngap += len(seg) - 1
            if n == 0: continue
            allp = np.concatenate(seg); y0, y1 = allp[:, 1].min(), allp[:, 1].max(); ys.append((y0, y1))
            L = back = jump = 0.0; njump = 0; gaps = []
            for s in seg:
                d = np.diff(s, axis=0); l = np.hypot(d[:, 0], d[:, 1]); L += l.sum()
                back += l[d[:, 1] < 0].sum()
                j = (np.abs(d[:, 0]) > 40) & (np.abs(d[:, 1]) <= 3); njump += int(j.sum())
            for a, b in zip(seg[:-1], seg[1:]): gaps.append(abs(b[0, 1] - a[-1, 1]))
            iz = in_zone(allp, za).mean() if len(za) else np.nan
            CURV.append((i, p, k, n, len(seg) - 1, y0, y1, y1 - y0, allp[:, 0].min(), allp[:, 0].max(), L, back / max(L, 1e-9), njump,
                         np.mean(gaps) if gaps else 0, np.max(gaps) if gaps else 0, iz))
        zh = (za[:, 3].max() - za[:, 1].min()) if len(za) else 0
        WELL.append((i, p, len(curves), npts, ngap, len(zone), zh, za[:, 1].min() if len(za) else np.nan, za[:, 3].max() if len(za) else np.nan,
                     ((za[:, 2] - za[:, 0]) * (za[:, 3] - za[:, 1])).sum() if len(za) else 0, H_OF.get(i, np.nan), W_OF.get(i, np.nan), len(cs)))
        # metric windows: aligned to multiples of 1600 from floor(zone_ymin/1600)
        if len(za) and ys:
            ys_a = np.asarray(ys)
            for ya in np.arange(math.floor(za[:, 1].min() / 1600) * 1600, za[:, 3].max(), 1600):
                ov = np.minimum(ys_a[:, 1], ya + 1600) - np.maximum(ys_a[:, 0], ya)
                WIN.append((i, p, ya, int((ov >= 50).sum())))
    del df; gc.collect(); print(p, f"{time.time()-t:.0f}s", flush=True)
wells = pd.DataFrame(WELL, columns=["id", "part", "n_curves", "n_points", "n_gaps", "n_zone", "zone_h", "zone_y0", "zone_y1", "zone_area", "H", "W", "json_bytes"])
curv = pd.DataFrame(CURV, columns=["id", "part", "k", "n_pts", "n_gaps", "y0", "y1", "y_extent", "x0", "x1", "length", "back_frac", "n_wrapjumps", "gap_mean", "gap_max", "in_zone_frac"])
win = pd.DataFrame(WIN, columns=["id", "part", "y", "n_curves_ge50"])
wells.to_csv(OUT + "/wells.csv", index=False); curv.to_csv(OUT + "/curves.csv", index=False); win.to_csv(OUT + "/windows.csv", index=False)
wells["zone_cover"] = wells.zone_h / wells.H
rep(wells.groupby("part")[["n_curves", "n_gaps", "n_zone", "zone_cover", "H"]].median().round(2).to_string())
rep("curves/well:", wells.n_curves.describe().round(1).to_dict())
rep("wells with 0 curves:", int((wells.n_curves == 0).sum()), "| with >300 curves:", int((wells.n_curves > 300).sum()))
rep("zone rects/well:", wells.n_zone.value_counts().sort_index().head(15).to_dict())
rep("zone height / image height:", wells.zone_cover.describe().round(3).to_dict())
rep("curve y-extent:", curv.y_extent.describe(percentiles=[.05, .25, .5, .75, .95]).round(0).to_dict())
rep("curve x-width (x1-x0):", (curv.x1 - curv.x0).describe(percentiles=[.05, .5, .95]).round(0).to_dict())
rep("curves with gaps: %.3f; gaps/curve mean %.2f; gap length median %.0f p95 %.0f" % ((curv.n_gaps > 0).mean(), curv.n_gaps.mean(), curv.gap_mean[curv.n_gaps > 0].median(), curv.gap_max[curv.n_gaps > 0].quantile(.95)))
rep("backtracking (length fraction going up): share of curves with >1%%: %.4f, >10%%: %.4f" % ((curv.back_frac > .01).mean(), (curv.back_frac > .1).mean()))
rep("wrap-like jumps (|dx|>40 within 3 rows): share of curves with >=1: %.3f, mean per curve %.2f" % ((curv.n_wrapjumps > 0).mean(), curv.n_wrapjumps.mean()))
rep("annotated points outside zone (curve-level mean in_zone_frac): %.4f" % curv.in_zone_frac.mean())
rep("GT curves longer than 2,000,000 px (above the submission limit): %d; longest %.0f px" % ((curv.length > 2e6).sum(), curv.length.max()))
rep("curve length / y-extent (wiggliness): median %.1f p95 %.1f" % ((curv.length / curv.y_extent.clip(1)).median(), (curv.length / curv.y_extent.clip(1)).quantile(.95)))
rep("vertices per 1000 px of curve: median %.1f" % (1000 * curv.n_pts / curv.length.clip(1)).median())

# %% [markdown]
# ## 3. Metric units: 1600-row windows

# %%
sec("3. Metric windows")
w2 = win[win.n_curves_ge50 > 0]
rep("windows/well (scored):", w2.groupby("id").size().describe().round(1).to_dict())
rep("annotated curves per scored window:", w2.n_curves_ge50.describe(percentiles=[.1, .5, .9, .99]).round(1).to_dict())
rep(w2.groupby("part").n_curves_ge50.median().to_dict())
rep("share of windows with exactly 1 curve: %.3f" % (w2.n_curves_ge50 == 1).mean())
plt.figure(figsize=(6, 4)); plt.hist(w2.n_curves_ge50.clip(0, 30), bins=30); plt.title("annotated curves per 1600-row window"); plt.savefig(FIG + "/03_curves_per_window.png", dpi=90); plt.close()

# %% [markdown]
# ## 4. Crossings and near-touches (subset: 25 wells per batch)
# On a 2-row grid, per pair of curves overlapping in depth: sign changes of x_a - x_b (crossings) and rows with |dx| <= 4 px
# (inside the metric tolerance: the two curves are indistinguishable there).

# %%
sec("4. Crossings")
def grid_x(curve, Hmax, step=2):
    g = np.full(int(Hmax // step) + 2, np.nan)
    for s in segments(curve):
        if len(s) < 2: continue
        o = np.argsort(s[:, 1], kind="stable"); s = s[o]
        yy = np.arange(math.ceil(s[0, 1] / step), math.floor(s[-1, 1] / step) + 1)
        if len(yy): g[yy] = np.interp(yy * step, s[:, 1], s[:, 0])
    return g
CR = []
for i, (p, curves, zone) in SUB_CURVES.items():
    if len(curves) < 2: continue
    Hm = max((max(q[1] for q in c if q is not None) for c in curves if any(q is not None for q in c)), default=0)
    G = np.stack([grid_x(c, Hm) for c in curves]); ncr = ntouch = npair = 0; touch_rows = 0
    for a in range(len(G)):
        for b in range(a + 1, len(G)):
            v = ~np.isnan(G[a]) & ~np.isnan(G[b])
            if v.sum() < 25: continue
            npair += 1; d = (G[a] - G[b])[v]
            sg = np.sign(d); sg = sg[sg != 0]; ncr += int((np.diff(sg) != 0).sum())
            t = int((np.abs(d) <= 4).sum()); touch_rows += t; ntouch += t > 0
    CR.append((i, p, len(curves), npair, ncr, ntouch, touch_rows * 2))
cr = pd.DataFrame(CR, columns=["id", "part", "n_curves", "overlapping_pairs", "crossings", "pairs_touching", "touch_rows"])
cr.to_csv(OUT + "/crossings_subset.csv", index=False)
rep("crossings per well:", cr.crossings.describe(percentiles=[.5, .9]).round(1).to_dict())
rep("share of wells with >=1 crossing: %.3f" % (cr.crossings > 0).mean())
rep("rows where two curves are within 4 px, per well: median %.0f, p90 %.0f" % (cr.touch_rows.median(), cr.touch_rows.quantile(.9)))
rep(cr.groupby("part")[["crossings", "touch_rows"]].median().to_string())

# %% [markdown]
# ## 5. Curve colour and dash style from the pixels (subset: 6 wells per batch)
# For each curve: pixels sampled every 3 px along the polyline (3x3 neighbourhood, darkest pixel). Background = image median.
# `ink_frac` = share of samples that differ clearly from the background: low values mean dashed / dotted or faint lines.

# %%
sec("5. Colour and dash style")
def hue_name(rgb):
    r, g, b = [v / 255 for v in rgb]; h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < .35 and s < .5: return "black"
    if s < .25: return "grey"
    h *= 360
    return "red" if (h < 20 or h >= 330) else "orange/brown" if h < 45 else "yellow" if h < 70 else "green" if h < 170 else "blue" if h < 260 else "purple/magenta"
COL = []; per_batch = {}
for i, (p, curves, zone) in SUB_CURVES.items():
    if per_batch.get(p, 0) >= 6: continue
    try:
        im = np.asarray(Image.open(f"{INDEX['train_images_' + p]}/{i}.tif").convert("RGB"))
    except Exception as e:
        print("skip", i, e); continue
    per_batch[p] = per_batch.get(p, 0) + 1; Hh, Ww, _ = im.shape
    bg = np.median(im[::50, ::50].reshape(-1, 3), axis=0)
    for k, c in enumerate(curves):
        samp = []
        for s in segments(c):
            for a, b in zip(s[:-1], s[1:]):
                n = max(1, int(np.hypot(*(b - a)) // 3))
                for t in np.linspace(0, 1, n, endpoint=False): samp.append(a + t * (b - a))
        if len(samp) < 10: continue
        samp = np.asarray(samp)[:: max(1, len(samp) // 2000)]
        xs = np.clip(np.round(samp[:, 0]).astype(int), 1, Ww - 2); ys = np.clip(np.round(samp[:, 1]).astype(int), 1, Hh - 2)
        nb = np.stack([im[ys + dy, xs + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 1).astype(float)   # (n,9,3)
        dist = np.linalg.norm(nb - bg, axis=2); best = nb[np.arange(len(nb)), dist.argmax(1)]
        ink = dist.max(1) > 60
        rgb = np.median(best[ink], axis=0) if ink.any() else bg
        COL.append((i, p, k, *np.round(rgb).astype(int), float(ink.mean()), hue_name(rgb), *np.round(bg).astype(int)))
    del im; gc.collect()
col = pd.DataFrame(COL, columns=["id", "part", "k", "R", "G", "B", "ink_frac", "hue", "bgR", "bgG", "bgB"])
col.to_csv(OUT + "/curve_colours_subset.csv", index=False)
rep("wells sampled:", col.id.nunique(), "curves:", len(col))
rep("curve hue share:", col.hue.value_counts(normalize=True).round(3).to_dict())
rep("hue share per batch:\n" + pd.crosstab(col.part, col.hue, normalize="index").round(2).to_string())
rep("distinct hues per well: median %.0f" % col.groupby("id").hue.nunique().median())
rep("ink_frac (low = dashed/dotted/faint): " + str(col.ink_frac.describe(percentiles=[.1, .25, .5]).round(2).to_dict()))
rep("share of curves with ink_frac < 0.7 (likely dashed/dotted): %.3f" % (col.ink_frac < .7).mean())
same = col.groupby("id").hue.apply(lambda h: h.duplicated().sum() / max(len(h), 1)); rep("share of curves sharing a hue with another curve of the same well: %.3f" % same.mean())

# %% [markdown]
# ## 6. Masks (subset: 2 wells per batch)

# %%
sec("6. Masks")
MK = []
for p in PARTS:
    for i in [q for q, v in SUB_CURVES.items() if v[0] == p][:2]:
        f = f"{INDEX.get('train_masks_' + p, '')}/{i}.png"
        if not os.path.exists(f): continue
        m = np.asarray(Image.open(f)) > 0
        if m.ndim == 3: m = m[..., 0]
        _, curves, zone = SUB_CURVES[i]
        L = sum(np.hypot(*np.diff(s, axis=0).T).sum() for c in curves for s in segments(c) if len(s) > 1)
        zm = np.zeros_like(m)
        for x0, y0, x1, y1 in zone: zm[int(y0):int(y1) + 1, int(x0):int(x1) + 1] = True
        MK.append((i, p, m.shape, int(m.sum()), m.sum() / max(L, 1), float((m & ~zm).sum() / max(m.sum(), 1)), float(m.mean())))
        del m, zm
mk = pd.DataFrame(MK, columns=["id", "part", "shape", "mask_px", "px_per_curve_px", "mask_outside_zone", "pos_frac"])
rep(mk.to_string()); rep("mask line width ~ px_per_curve_px median %.2f; positive pixel fraction median %.5f" % (mk.px_per_curve_px.median(), mk.pos_frac.median()))

# %% [markdown]
# ## 7. Metric sensitivity on batch 12 (ground truth perturbed)
# How much each error type costs. GT = score 1.0. All scores via the official `metric.py` (windows of 1600 rows).

# %%
sec("7. Metric sensitivity (b12)")
sys.path.insert(0, os.path.dirname(INDEX["metric.py"])); import metric
sol = B12.sample(min(150, len(B12)), random_state=0).reset_index(drop=True); sol["Usage"] = "Public"
GT = {i: json.loads(c) for i, c in zip(sol.id, sol.curves)}; ZN = {i: json.loads(z) for i, z in zip(sol.id, sol.zone)}
def cap_len(c, LIM=1_900_000):
    """the submission limit is 2,000,000 px per curve: split longer curves"""
    out, cur, L, prev = [], [], 0.0, None
    for q in c:
        if q is None: cur.append(None); prev = None; continue
        if prev is not None: L += math.hypot(q[0] - prev[0], q[1] - prev[1])
        if L > LIM and cur: out.append(cur); cur = []; L = 0.0
        cur.append(q); prev = q
    if cur: out.append(cur)
    return out
def S(fn, name):
    sub = {}
    for i in sol.id:
        out = [p for c in fn(i, GT[i]) for p in cap_len(c) if sum(q is not None for q in p) >= 2]
        out = sorted(out, key=lambda c: -sum(q is not None for q in c))[:300]
        sub[i] = json.dumps([[None if q is None else [int(round(q[0])), int(round(q[1]))] for q in c] for c in out], separators=(",", ":"))
    try:
        s = metric.score(sol, pd.DataFrame({"id": list(sub), "curves": list(sub.values())}), "id")
    except Exception as e:
        rep(f"{name:55s} FAILED: {e}"); return float("nan")
    rep(f"{name:55s} {s:.4f}"); return s
def resample(c, step=1.0):
    out = []
    for s in segments(c):
        if out: out.append(None)
        if len(s) == 1: out += s.tolist(); continue
        d = np.hypot(*np.diff(s, axis=0).T); t = np.concatenate([[0], np.cumsum(d)]); tt = np.arange(0, t[-1] + 1e-9, step)
        out += np.stack([np.interp(tt, t, s[:, 0]), np.interp(tt, t, s[:, 1])], 1).tolist()
    return out
def cut_rows(c, L):
    """split a curve into separate curves at every multiple of L rows"""
    pieces, cur, band = [], [], None
    for q in resample(c, 2.0):
        if q is None: cur.append(None); continue
        b = int(q[1] // L)
        if band is not None and b != band and cur: pieces.append(cur); cur = []
        band = b; cur.append(q)
    if cur: pieces.append(cur)
    return pieces
RES = {}
RES["gt"] = S(lambda i, cs: cs, "ground truth")
for dx in [1, 2, 3, 4, 5, 6, 8]:
    RES[f"shift{dx}"] = S(lambda i, cs, dx=dx: [[None if q is None else [q[0] + dx, q[1]] for q in c] for c in cs], f"all curves shifted by {dx} px in x")
for sd in [1, 2, 3]:
    rng = np.random.default_rng(sd); RES[f"jit{sd}"] = S(lambda i, cs, sd=sd: [[None if q is None else [q[0] + rng.normal(0, sd), q[1]] for q in resample(c, 3)] for c in cs], f"gaussian x jitter sd={sd} px (resampled 3 px)")
for L in [200, 400, 800, 1600, 3200]:
    RES[f"cut{L}"] = S(lambda i, cs, L=L: [p for c in cs for p in cut_rows(c, L)], f"fragmented: every curve cut every {L} rows")
def shift_y(c, dy): return [None if q is None else [q[0], q[1] + dy] for q in c]
RES["cut800_off"] = S(lambda i, cs: [shift_y(p, -400) for c in cs for p in cut_rows(shift_y(c, 400), 800)], "fragmented every 800 rows, offset 400 (cuts inside windows)")
def merge_pairs(i, cs):
    cs = sorted(cs, key=lambda c: np.mean([q[0] for q in c if q is not None]) if any(q is not None for q in c) else 0)
    return [cs[j] + [None] + cs[j + 1] if j + 1 < len(cs) else cs[j] for j in range(0, len(cs), 2)]
RES["merge2"] = S(merge_pairs, "merged: neighbouring curves joined in pairs (null between)")
RES["mergeall"] = S(lambda i, cs: [sum(([None] + c for c in cs), [])[1:]] if cs else [], "merged: all curves of a well = one curve")
for frac in [.1, .25, .5]:
    rng = np.random.default_rng(1); RES[f"drop{frac}"] = S(lambda i, cs, frac=frac: [c for c in cs if rng.random() > frac], f"missed: {int(frac*100)}% of curves dropped")
    rng2 = np.random.default_rng(2); RES[f"dup{frac}"] = S(lambda i, cs, frac=frac: cs + [[None if q is None else [q[0] + 2, q[1]] for q in c] for c in cs if rng2.random() < frac], f"duplicates: {int(frac*100)}% curves duplicated (+2 px)")
def spur(i, cs, n):
    z = ZN[i]; out = list(cs); rng = np.random.default_rng(len(i))
    for _ in range(n):
        x0, y0, x1, y1 = z[rng.integers(len(z))]; x = rng.uniform(x0, x1); ya = rng.uniform(y0, max(y0 + 1, y1 - 1600))
        out.append([[x, ya], [x, min(y1, ya + 1600)]])
    return out
for n in [1, 5, 20]: RES[f"spur{n}"] = S(lambda i, cs, n=n: spur(i, cs, n), f"spurious: +{n} random vertical 1600-row lines in zone")
RES["bridge"] = S(lambda i, cs: [[q for q in c if q is not None] for c in cs], "gaps bridged with straight lines (nulls removed)")
pd.Series(RES).to_csv(OUT + "/metric_sensitivity.csv")

# %% [markdown]
# ## 8. Figures: one example per batch (crop of 1600 rows inside the zone, GT overlaid) + full-well thumbnails

# %%
sec("8. Figures")
cmap = plt.get_cmap("tab20")
for p in PARTS:
    ids = [q for q, v in SUB_CURVES.items() if v[0] == p and len(v[1]) >= 2]
    if not ids: continue
    i = ids[0]; _, curves, zone = SUB_CURVES[i]
    im = Image.open(f"{INDEX['train_images_' + p]}/{i}.tif").convert("RGB"); Wd, Hd = im.size
    za = np.asarray(zone, float); yc = int((za[:, 1].min() + za[:, 3].max()) / 2); y0 = max(0, yc - 800); y1 = min(Hd, y0 + 1600)
    crop = np.asarray(im.crop((0, y0, Wd, y1)))
    thumb = np.asarray(im.resize((max(1, Wd // 20), max(1, Hd // 20))))
    fig, ax = plt.subplots(1, 3, figsize=(18, 9), gridspec_kw={"width_ratios": [1, 1, .35]})
    ax[0].imshow(crop); ax[0].set_title(f"{p} {i} rows {y0}-{y1} (raw)"); ax[1].imshow(crop, alpha=.45)
    for k, c in enumerate(curves):
        for s in segments(c):
            m = (s[:, 1] >= y0) & (s[:, 1] <= y1)
            if m.sum() > 1: ax[1].plot(s[m, 0], s[m, 1] - y0, color=cmap(k % 20), lw=1.2)
    for x0, zy0, x1, zy1 in zone: ax[1].add_patch(plt.Rectangle((x0, zy0 - y0), x1 - x0, zy1 - zy0, fill=False, ec="k", ls="--"))
    ax[1].set_ylim(y1 - y0, 0); ax[1].set_title(f"GT ({len(curves)} curves) + zone")
    ax[2].imshow(thumb, aspect="auto"); ax[2].set_title(f"whole well H={Hd}")
    for x0, zy0, x1, zy1 in zone: ax[2].add_patch(plt.Rectangle((x0 / 20, zy0 / 20), (x1 - x0) / 20, (zy1 - zy0) / 20, fill=False, ec="r"))
    plt.tight_layout(); plt.savefig(f"{FIG}/08_{p}_{i}.png", dpi=70); plt.close(); del im, crop; gc.collect()
# crossing close-ups
for _, r in cr.sort_values("crossings", ascending=False).head(4).iterrows():
    p, curves, zone = SUB_CURVES[r.id]; Hm = max(q[1] for c in curves for q in c if q is not None)
    G = np.stack([grid_x(c, Hm) for c in curves]); found = None
    for a in range(len(G)):
        for b in range(a + 1, len(G)):
            v = ~np.isnan(G[a]) & ~np.isnan(G[b]); idx = np.where(v)[0]
            if len(idx) < 25: continue
            d = G[a, idx] - G[b, idx]; ch = np.where(np.diff(np.sign(d)) != 0)[0]
            if len(ch): found = idx[ch[0]] * 2; break
        if found: break
    if not found: continue
    im = Image.open(f"{INDEX['train_images_' + p]}/{r.id}.tif").convert("RGB"); y0 = max(0, found - 300)
    crop = np.asarray(im.crop((0, y0, im.size[0], y0 + 600)))
    fig, ax = plt.subplots(1, 2, figsize=(16, 6)); ax[0].imshow(crop); ax[1].imshow(crop, alpha=.4)
    for k, c in enumerate(curves):
        for s in segments(c):
            m = (s[:, 1] >= y0) & (s[:, 1] <= y0 + 600)
            if m.sum() > 1: ax[1].plot(s[m, 0], s[m, 1] - y0, color=cmap(k % 20), lw=1.2)
    ax[1].set_ylim(600, 0); ax[0].set_title(f"crossing {p} {r.id} y~{found}"); plt.tight_layout(); plt.savefig(f"{FIG}/08x_cross_{r.id}.png", dpi=80); plt.close(); del im

# %% [markdown]
# ## 9. Report

# %%
sec("done")
open(OUT + "/eda_report.md", "w").write("# ROGII-2 Advanced EDA v1 report\n\n```\n" + "\n".join(REPORT) + "\n```\n")
import shutil; shutil.make_archive("/kaggle/working/eda_outputs", "zip", OUT)
print("total time %.0f s" % (time.time() - T0))
