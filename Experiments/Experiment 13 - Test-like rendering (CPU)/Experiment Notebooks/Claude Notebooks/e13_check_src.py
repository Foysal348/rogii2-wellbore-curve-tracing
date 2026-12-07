# %% [markdown]
# # Experiment 13 check: final render functions (render_mode.py) vs real test '1' / 'P' scans (CPU)
# 1. Palette scale: grid-line period along y (horizontal lines) and x (vertical lines) of 'P' vs colour scans -> sx, sy.
# 2. Render 50 colour train strips with to_binary / to_palette(sx, sy) -> the E13 render-v1 stats, next to real test '1' / 'P'.
# 3. Side-by-side crops. Pass rule: every stat of the rendering within the IQR of the real test set.

# %%
import os, sys, json, time
import numpy as np, pandas as pd, cv2
from PIL import Image
from multiprocessing import Pool
sys.path.insert(0, os.getcwd()); import render_mode as RM
Image.MAX_IMAGE_PIXELS = None
ROOT = "/kaggle/input"; OUT = "/kaggle/working"; T0 = time.time()
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
TEST = [f"{find(d)}/{f}" for d in ("test_images_01", "test_images_02") for f in sorted(os.listdir(find(d))) if f.endswith(".tif")]
TRAIN = [f"{find(f'train_images_b{b:02d}')}/{f}" for b in range(1, 13) for f in sorted(os.listdir(find(f'train_images_b{b:02d}'))) if f.endswith(".tif")]
def mode_of(p):
    with Image.open(p) as im: return im.mode
with Pool(4) as pool: TM = pool.map(mode_of, TEST, chunksize=16); RMODE = pool.map(mode_of, TRAIN[::3], chunksize=16)
TR3 = TRAIN[::3]; rng = np.random.default_rng(0)
def pick(paths, modes, ms, n): idx = [i for i, x in enumerate(modes) if x in ms]; return [paths[i] for i in rng.choice(idx, min(n, len(idx)), replace=False)]
SETS = {"test_1": pick(TEST, TM, ("1",), 40), "test_P": pick(TEST, TM, ("P",), 60), "test_RGB": pick(TEST, TM, ("RGB", "RGBA"), 60),
        "train_P": pick(TR3, RMODE, ("P",), 40), "train_RGB": pick(TR3, RMODE, ("RGB", "RGBA"), 60)}
PALS = RM.test_palettes([p for p, m in zip(TEST, TM) if m == "P"])
print({k: len(v) for k, v in SETS.items()}, "| test palettes", len(PALS), "sizes", sorted(len(p) for p in PALS)[:10], flush=True)

# %%  1. grid period along y and x
def period(profile, lo=6, hi=600):
    v = profile - cv2.GaussianBlur(profile.reshape(-1, 1).astype(np.float32), (1, 0), 25).ravel()
    v = v - v.mean(); n = len(v)
    if n < 2 * hi: return np.nan
    f = np.fft.rfft(v, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:hi + 1]; ac = ac / max(ac[0], 1e-9)
    k = lo + int(np.argmax(ac[lo:hi])); return float(k) if ac[k] > 0.15 else np.nan
def grid_job(a):
    name, p = a
    try:
        with Image.open(p) as im:
            W, H = im.size; y0 = max(0, H // 2 - 3000); g = np.asarray(im.crop((0, y0, W, min(H, y0 + 6000))).convert("L"), np.float32)
        dark = (g < 200).astype(np.float32)
        return dict(set=name, W=W, H=H, py=period(dark.mean(1)), px=period(dark.mean(0), 4, max(8, W // 3)))
    except Exception as e: return dict(set=name, err=repr(e)[:200])
with Pool(4) as pool: GR = pd.DataFrame(pool.map(grid_job, [(k, p) for k in ("test_P", "test_RGB", "train_P", "train_RGB") for p in SETS[k]]))
GR.to_csv(f"{OUT}/grid_periods.csv", index=False)
g = GR.groupby("set")[["W", "H", "py", "px"]].median(); print(g.round(1).to_string(), flush=True)
SX = float(g.at["test_P", "W"] / g.at["test_RGB", "W"])
SY = float(g.at["test_P", "py"] / g.at["test_RGB", "py"]) if np.isfinite(g.at["test_P", "py"]) and np.isfinite(g.at["test_RGB", "py"]) else 1.0
SXg = float(g.at["test_P", "px"] / g.at["test_RGB", "px"]) if np.isfinite(g.at["test_P", "px"]) else np.nan
print(f"palette scale: sx (width ratio) {SX:.3f} | sx (x grid period ratio) {SXg:.3f} | sy (y grid period ratio) {SY:.3f}", flush=True)

# %%  2. stats of the final renderings vs real test (E13 render-v1 stats function, unchanged)
def stats(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); ink = g < 128
    cols = np.unique(rgb.reshape(-1, 3)[::7], axis=0); runs = []
    for r in ink[::16]:
        d = np.diff(np.concatenate([[0], r.astype(np.int8), [0]])); s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1); runs += list(e - s)
    runs = np.array(runs) if runs else np.zeros(1)
    k = cv2.filter2D(ink.astype(np.uint8), -1, np.ones((3, 3), np.float32)); iso = (ink & (k == 1)).sum() / max(1, ink.sum())
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    return dict(ink=float(ink.mean()), n_colours=int(len(cols)), run_med=float(np.median(runs)), run_p90=float(np.percentile(runs, 90)),
                iso=float(iso), gray_mean=float(g.mean()), sat_ink=float(sat[ink].mean()) if ink.any() else 0.0, frac_white=float((g > 240).mean()))
def strip(p, rows=4096):
    with Image.open(p) as im:
        W, H = im.size; y0 = max(0, H // 2 - rows // 2); return np.asarray(im.crop((0, y0, W, min(H, y0 + rows))).convert("RGB"))
def stat_job(a):
    name, p, k = a; r = np.random.default_rng(k)
    try:
        X = strip(p); out = [dict(set=name, **stats(X))]
        if name == "train_RGB":
            out.append(dict(set="R_binary", **stats(RM.to_binary(X, r))))
            out.append(dict(set="R_palette", **stats(RM.to_palette(X, r, PALS, SX * r.uniform(0.9, 1.1), SY))))
        return out
    except Exception as e: return [dict(set=name, err=repr(e)[:200])]
with Pool(4) as pool:
    S = pd.DataFrame([x for o in pool.map(stat_job, [(k, p, i) for k in ("test_1", "test_P", "train_RGB") for i, p in enumerate(SETS[k])]) for x in o])
S.to_csv(f"{OUT}/check_stats.csv", index=False)
COLS = ["ink", "n_colours", "run_med", "run_p90", "iso", "gray_mean", "sat_ink", "frac_white"]
pd.set_option("display.width", 250); print(S.groupby("set")[COLS].median().round(4).to_string(), flush=True)
VERDICT = {}
for real, ren in (("test_1", "R_binary"), ("test_P", "R_palette")):
    a, b = S[S.set == real], S[S.set == ren]
    VERDICT[ren] = {c: dict(real_q25=float(a[c].quantile(.25)), real_q75=float(a[c].quantile(.75)), render_med=float(b[c].median()),
                            inside=bool(a[c].quantile(.25) - 1e-9 <= b[c].median() <= a[c].quantile(.75) + 1e-9)) for c in COLS}
    print(ren, "stats inside the real IQR:", {c: v["inside"] for c, v in VERDICT[ren].items()}, flush=True)
json.dump(dict(SX=SX, SXg=SXg, SY=SY, n_pals=len(PALS), verdict=VERDICT), open(f"{OUT}/check_result.json", "w"), indent=1)
json.dump([p.tolist() for p in PALS], open(f"{OUT}/test_palettes.json", "w"))

# %%  3. visual: real test crops vs renderings (same 512 px window logic as render-v1)
def dense_crop(rgb, s=512):
    gm = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 200; H, W = gm.shape
    if H < s or W < s: return cv2.resize(rgb, (s, s), interpolation=cv2.INTER_NEAREST)
    ii = cv2.integral(gm.astype(np.uint8)); best, by, bx = -1, 0, 0
    for y in range(0, H - s, s // 2):
        for x in range(0, W - s, s // 2):
            v = ii[y + s, x + s] - ii[y, x + s] - ii[y + s, x] + ii[y, x]
            if 0.03 * s * s < v < 0.25 * s * s and v > best: best, by, bx = v, y, x
    return rgb[by:by + s, bx:bx + s]
os.makedirs(f"{OUT}/viz", exist_ok=True); r = np.random.default_rng(1)
for k in ("test_1", "test_P"): cv2.imwrite(f"{OUT}/viz/{k}.png", cv2.cvtColor(np.concatenate([dense_crop(strip(p)) for p in SETS[k][:5]], 1), cv2.COLOR_RGB2BGR))
for n, p in enumerate(SETS["train_RGB"][:5]):
    X = strip(p); row = [dense_crop(X), dense_crop(RM.to_binary(X, r)), dense_crop(RM.to_palette(X, r, PALS, SX, SY))]
    cv2.imwrite(f"{OUT}/viz/render_{n}.png", cv2.cvtColor(np.concatenate(row, 1), cv2.COLOR_RGB2BGR))
print("done", f"{(time.time() - T0) / 60:.1f} min", flush=True)
