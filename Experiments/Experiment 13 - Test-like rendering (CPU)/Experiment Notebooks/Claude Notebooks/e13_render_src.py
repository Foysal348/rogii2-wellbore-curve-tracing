# %% [markdown]
# # Experiment 13 render: what do the test binary ('1') and palette ('P') scans look like, and which rendering of a colour
# train scan matches them? (CPU, no training)
# 1. Stats of real '1' / 'P' images (test + the few train ones) and of colour train images, on 2048-row strips from the middle.
# 2. Candidate renderings of colour train strips -> same stats. 3. Side-by-side PNG crops for a visual check.
# Source idea: TECHNIQUES_MASTER C5 / F9 (ECG 14th image-type profiles, ROGII-1 1st place "a*GR+b", ECG 97th B/W recolour).

# %%
import os, json, time, glob
import numpy as np, pandas as pd, cv2
from PIL import Image
from multiprocessing import Pool
Image.MAX_IMAGE_PIXELS = None
ROOT = "/kaggle/input"; OUT = "/kaggle/working"; T0 = time.time()
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
TEST = [f"{find(d)}/{f}" for d in ("test_images_01", "test_images_02") for f in sorted(os.listdir(find(d))) if f.endswith(".tif")]
TRAIN = [f"{find(f'train_images_b{b:02d}')}/{f}" for b in range(1, 12) for f in sorted(os.listdir(find(f'train_images_b{b:02d}'))) if f.endswith(".tif")]
def mode_of(p):
    with Image.open(p) as im: return im.mode
with Pool(4) as pool:
    TM = pool.map(mode_of, TEST, chunksize=16); RM = pool.map(mode_of, TRAIN[::5], chunksize=16)
print("test modes", pd.Series(TM).value_counts().to_dict(), "| train modes (1/5 sample)", pd.Series(RM).value_counts().to_dict(), flush=True)
rng = np.random.default_rng(0)
def pick(paths, modes, m, n): idx = [i for i, x in enumerate(modes) if x == m]; return [paths[i] for i in rng.choice(idx, min(n, len(idx)), replace=False)]
TR5 = TRAIN[::5]
SETS = {"test_1": pick(TEST, TM, "1", 40), "test_P": pick(TEST, TM, "P", 40), "test_RGB": pick(TEST, TM, "RGB", 20),
        "train_1": pick(TR5, RM, "1", 20), "train_P": pick(TR5, RM, "P", 20), "train_RGB": pick(TR5, RM, "RGB", 40) + pick(TR5, RM, "RGBA", 10)}
print({k: len(v) for k, v in SETS.items()}, flush=True)

# %%  stats
def strip(p, rows=2048):
    with Image.open(p) as im:
        W, H = im.size; y0 = max(0, H // 2 - rows // 2); im2 = im.crop((0, y0, W, min(H, y0 + rows)))
        info = dict(mode=im.mode, W=W, H=H)
        if im.mode == "P":
            pal = np.array(im.getpalette() or [], np.uint8).reshape(-1, 3); idx = np.asarray(im2)
            used = np.unique(idx); info["pal_used"] = len(used); info["pal_rgb"] = pal[used[:32]].tolist()
        return np.asarray(im2.convert("RGB")), np.asarray(im2), info

def stats(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); ink = g < 128
    cols = np.unique(rgb.reshape(-1, 3)[::7], axis=0)
    runs = []                                                      # horizontal ink run lengths (stroke width across a curve)
    for r in ink[::16]:
        d = np.diff(np.concatenate([[0], r.astype(np.int8), [0]])); s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1); runs += list(e - s)
    runs = np.array(runs) if runs else np.zeros(1)
    k = cv2.filter2D(ink.astype(np.uint8), -1, np.ones((3, 3), np.float32)); iso = (ink & (k == 1)).sum() / max(1, ink.sum())
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    return dict(ink=float(ink.mean()), n_colours=int(len(cols)), run_med=float(np.median(runs)), run_p90=float(np.percentile(runs, 90)),
                iso=float(iso), gray_mean=float(g.mean()), sat_ink=float(sat[ink].mean()) if ink.any() else 0.0, frac_white=float((g > 240).mean()))

# %%  candidate renderings of a colour strip
def r_bin_otsu(rgb, **k):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); return np.repeat(b[..., None], 3, 2)
def r_bin_thr(rgb, t=200, **k):                                    # any non-paper ink -> black (coloured curves survive)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); return np.repeat(np.where(g < t, 0, 255).astype(np.uint8)[..., None], 3, 2)
def r_bin_dither(rgb, **k):                                        # PIL default convert('1') = Floyd-Steinberg
    return np.asarray(Image.fromarray(rgb).convert("1").convert("RGB"))
def r_pal(rgb, n=16, dither=0, **k):
    return np.asarray(Image.fromarray(rgb).quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=dither).convert("RGB"))
def r_pal_web(rgb, **k):                                           # fixed web palette (as many scanner drivers)
    return np.asarray(Image.fromarray(rgb).convert("P", palette=Image.Palette.WEB, dither=Image.Dither.NONE).convert("RGB"))
RENDERS = {"bin_otsu": r_bin_otsu, "bin_thr200": r_bin_thr, "bin_thr150": lambda x: r_bin_thr(x, 150), "bin_dither": r_bin_dither,
           "pal8": lambda x: r_pal(x, 8), "pal16": lambda x: r_pal(x, 16), "pal64": lambda x: r_pal(x, 64), "pal_web": r_pal_web}

def job(a):
    name, p = a
    try:
        rgb, raw, info = strip(p); row = dict(set=name, path=os.path.basename(p), **{k: v for k, v in info.items() if k != "pal_rgb"}, **stats(rgb))
        out = [row]
        if name == "train_RGB":
            for rn, f in RENDERS.items(): out.append(dict(set="render_" + rn, path=os.path.basename(p), mode=rn, **stats(f(rgb))))
        return out, info.get("pal_rgb")
    except Exception as e:
        return [dict(set=name, path=os.path.basename(p), error=repr(e)[:200])], None

jobs = [(k, p) for k, v in SETS.items() for p in v]; ROWS, PALS = [], []
with Pool(4, maxtasksperchild=5) as pool:
    for n, (r, pal) in enumerate(pool.imap_unordered(job, jobs)):
        ROWS += r; PALS += [pal] if pal else []
        if n % 20 == 0: print(f"  {n + 1}/{len(jobs)} | {(time.time() - T0) / 60:.1f} min", flush=True)
D = pd.DataFrame(ROWS); D.to_csv(f"{OUT}/render_stats.csv", index=False)
json.dump(PALS[:40], open(f"{OUT}/palettes.json", "w"))
COLS = ["ink", "n_colours", "run_med", "run_p90", "iso", "gray_mean", "sat_ink", "frac_white"]
pd.set_option("display.width", 250)
print(D.groupby("set")[COLS].median().round(4).to_string(), flush=True)
if "pal_used" in D: print("palette entries used, test_P:", D[D.set == "test_P"].pal_used.describe().round(1).to_dict(), flush=True)

# %%  visual: 512x512 crops on curve-dense areas, real test '1' / 'P' next to renderings of colour train crops
def dense_crop(rgb, s=512):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 200; H, W = g.shape
    if H < s or W < s: return cv2.resize(rgb, (s, s))
    ii = cv2.integral(g.astype(np.uint8)); best, by, bx = -1, 0, 0
    for y in range(0, H - s, s // 2):
        for x in range(0, W - s, s // 2):
            v = ii[y + s, x + s] - ii[y, x + s] - ii[y + s, x] + ii[y, x]
            if 0.03 * s * s < v < 0.25 * s * s and v > best: best, by, bx = v, y, x
    return rgb[by:by + s, bx:bx + s]
os.makedirs(f"{OUT}/viz", exist_ok=True)
for k in ("test_1", "test_P", "train_1", "train_P"):
    tiles = [dense_crop(strip(p)[0]) for p in SETS[k][:6]]
    cv2.imwrite(f"{OUT}/viz/{k}.png", cv2.cvtColor(np.concatenate(tiles, 1), cv2.COLOR_RGB2BGR))
for p in SETS["train_RGB"][:4]:
    c = dense_crop(strip(p)[0]); row = [c] + [RENDERS[r](c) for r in ("bin_otsu", "bin_thr200", "bin_dither", "pal8", "pal16", "pal_web")]
    cv2.imwrite(f"{OUT}/viz/render_{os.path.basename(p)[:-4]}.png", cv2.cvtColor(np.concatenate(row, 1), cv2.COLOR_RGB2BGR))
print("viz:", sorted(os.listdir(f"{OUT}/viz")), f"| total {(time.time() - T0) / 60:.1f} min", flush=True)
