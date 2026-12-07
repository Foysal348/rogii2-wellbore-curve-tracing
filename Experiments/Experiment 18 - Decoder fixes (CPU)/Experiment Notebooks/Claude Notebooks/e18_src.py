# %% [markdown]
# # Experiment 18: decoder fixes (CPU), shard SHARD_K of SHARD_N
# E5 final decoder vs E18 switches (per-window output, wide runs, overlap links, no steep fills, wrap links), on two inputs:
# GT = thin 1-px GT (E8 T0b, ceiling 0.851) and E11 = E11 best.pth val maps (rogii2-e11-infer, FIN 0.683-0.69).
# Same 90 E5 val wells, official metric per 1,600-row window; per image mode breakdown.

# %%
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("NUMBA_CACHE_DIR", "/kaggle/temp/numba")
import numpy as np, pandas as pd
from PIL import Image
from multiprocessing import Pool
Image.MAX_IMAGE_PIXELS = None
SHARD_K, SHARD_N = SHARD_K_VALUE, SHARD_N_VALUE
T0 = time.time(); SEED = 0; OUT = "/kaggle/working"; ROOT = "/kaggle/input"
sys.path.insert(0, os.getcwd())
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
import e18_decoder as D, e5_decoder as E5, e8_ceil as C
MAPS = {}
for dirpath, dirnames, filenames in os.walk(ROOT):                  # rogii2-e11-infer output .../val_prob_best/<id>.npz
    if dirpath.replace("\\", "/").endswith("val_prob_best"):
        for f in filenames:
            if f.endswith(".npz"): MAPS[f[:-4]] = os.path.join(dirpath, f)
print("shard", SHARD_K, "of", SHARD_N, "| E11 maps:", len(MAPS), "| native metric:", metric._NATIVE is not None, flush=True)

def sample_wells(part, n, n_dev):                                  # unchanged from p2_eval_src.py / E8
    df = pd.read_csv(find(f"train_curves_{part}.csv"), dtype={"id": str})
    df = df.sample(min(n, len(df)), random_state=SEED).reset_index(drop=True); df["part"] = part
    df["split"] = np.where(np.arange(len(df)) < n_dev, "DEV", "CONFIRM"); return df
VAL = pd.concat([sample_wells("b12", 60, 30), sample_wells("b11", 30, 15)], ignore_index=True)
VAL["path"] = [f"{find('train_images_' + p)}/{i}.tif" for i, p in zip(VAL.id, VAL.part)]
VAL["k"] = np.arange(len(VAL)); VAL = VAL[VAL.k % SHARD_N == SHARD_K].reset_index(drop=True)
print("wells", len(VAL), "| with E11 map:", sum(i in MAPS for i in VAL.id), flush=True)

def windows(gt_cell, pred_cell, zone_cell):                         # unchanged from E8 ceil_src.py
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

def load_map(wid):                                                  # e10_common.load_map (E8 load_run_map)
    z = np.load(MAPS[wid]); p = z["prob"]; x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
    if p.shape == (h, w): return p
    full = np.zeros((h, w), np.uint8); full[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; return full

FINAL = dict(MIN_TRACK=1200, ACCEPT=12.0, DX_BASE=90.0)
ALLON = dict(WIN_MIN=200, WIN_CHAIN=400, WIDE_PX=6, OVERLAP=40, STEEP=6.0, WRAP_G=30)
CFG = {"base": {}, "W100c200": dict(WIN_MIN=100, WIN_CHAIN=200), "W200c400": dict(WIN_MIN=200, WIN_CHAIN=400),
       "W400c400": dict(WIN_MIN=400, WIN_CHAIN=400), "W200c800": dict(WIN_MIN=200, WIN_CHAIN=800),
       "wide6": dict(WIDE_PX=6), "ovl40": dict(OVERLAP=40), "steep6": dict(STEEP=6.0), "wrap30": dict(WRAP_G=30),
       "all": ALLON, "all_noW": {k: v for k, v in ALLON.items() if not k.startswith("WIN")}}
_z = np.zeros((50, 50), np.uint8) + 200; _i = np.zeros((50, 50, 3), np.uint8)
for c in CFG.values(): D.curves_from_prob(_z, _i, **FINAL, **c)   # numba compile before fork
_z = np.full((60, 60), 250, np.uint8); _i = np.zeros((60, 60, 3), np.uint8); assert D.curves_from_prob(_z, _i, **FINAL) == E5.curves_from_prob(_z, _i, **FINAL)

def job(k):
    r = VAL.iloc[k]; out = []
    try:
        with Image.open(r.path) as im: mode = im.mode; img = np.asarray(im.convert("RGB"))
        H, W = img.shape[:2]
        inputs = {"GT": C.thin_mask(C.gt_rows(json.loads(r.curves)), 0, 0, H, W) * 255}
        if r.id in MAPS: inputs["E11"] = load_map(r.id)
        for src, prob in inputs.items():
            for name, c in CFG.items():
                t = time.time(); cv = D.curves_from_prob(prob, img, **FINAL, **c); sec = time.time() - t
                if name == "base" and k < 2:
                    assert cv == E5.curves_from_prob(prob, img, **FINAL), "E18 base differs from E5"
                assert len(cv) <= metric.MAX_CURVES
                w = windows(r.curves, json.dumps(cv, separators=(",", ":")), r.zone)
                out.append((src, name, sec, [tuple(map(float, x)) for x in w]))
        return k, mode, out, ""
    except Exception as e:
        import traceback; return k, "", out, "FAILED " + repr(e)[:200] + traceback.format_exc()[-600:]

# %%
PW, WIN, NOTES = [], [], []
order = sorted(range(len(VAL)), key=lambda k: -os.path.getsize(VAL.path.iloc[k]))
with Pool(4, maxtasksperchild=4) as pool:
    for n, (k, mode, out, note) in enumerate(pool.imap_unordered(job, order)):
        r = VAL.iloc[k]
        for src, name, sec, w in out:
            if not w: continue
            a = np.array(w); s = a.mean(0)
            PW.append(dict(src=src, config=name, id=r.id, part=r.part, split=r.split, mode=mode, score=s[0], pairs=s[1], missed=s[2], spurious=s[3], sec=sec))
            WIN += [dict(src=src, config=name, id=r.id, split=r.split, mode=mode, gt_n=int(x[1] + x[2]), score=x[0]) for x in w]
        NOTES.append(dict(id=r.id, note=note[:300]))
        b = {f"{s_}:{n_}": round(float(np.mean([x[0] for x in w])), 3) for s_, n_, _, w in out if w and n_ in ("base", "all")}
        print(f"  {n + 1}/{len(VAL)} {r.id} {mode} {b} {note} | {(time.time() - T0) / 60:.0f} min", flush=True)
PW = pd.DataFrame(PW); WIN = pd.DataFrame(WIN); PW.to_csv(f"{OUT}/per_well.csv", index=False); WIN.to_csv(f"{OUT}/windows.csv", index=False)
pd.DataFrame(NOTES).to_csv(f"{OUT}/notes.csv", index=False)
print("failures:", sum(bool(x["note"]) for x in NOTES), f"| total {(time.time() - T0) / 60:.1f} min", flush=True)
