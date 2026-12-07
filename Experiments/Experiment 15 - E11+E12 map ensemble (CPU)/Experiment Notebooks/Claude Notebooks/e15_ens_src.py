# %% [markdown]
# # Experiment 15: does an E11 + E12 map ensemble beat E11 alone? (CPU, no GPU)
# Wells: the 30 DEV wells that rogii2-e12-val scored (E12 EMA maps in val_prob_last_ema), E11 best.pth maps (val_prob_best).
# Every variant is decoded with the final decoder (E3 + MIN_TRACK 1200, ACCEPT 12, DX_BASE 90) and scored with metric.score_well.
# Sanity: E11 alone must reproduce rogii2-e11-infer val_per_well_e3final_best.csv on these wells.

# %%
import os, sys, json, time, glob
import numpy as np, pandas as pd
from PIL import Image
from multiprocessing import Pool
Image.MAX_IMAGE_PIXELS = None
ROOT = "/kaggle/input"; OUT = "/kaggle/working"; T0 = time.time()
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
sys.path.insert(0, OUT); import e5_decoder as E5
FINAL = dict(MIN_TRACK=1200, ACCEPT=12.0, DX_BASE=90.0)
GT = pd.concat([pd.read_csv(find(f"train_curves_{p}.csv"), dtype={"id": str}).assign(part=p) for p in ("b11", "b12")]).set_index("id")
def maps(suffix):
    M = {}
    for dirpath, _, filenames in os.walk(ROOT):
        if dirpath.replace("\\", "/").endswith(suffix):
            for f in filenames:
                if f.endswith(".npz"): M[f[:-4]] = os.path.join(dirpath, f)
    return M
M11, M12 = maps("val_prob_best"), maps("val_prob_last_ema")
IDS = sorted(set(M11) & set(M12) & set(GT.index))
print("E11 maps", len(M11), "| E12 maps", len(M12), "| common wells", len(IDS), flush=True)
REF = pd.concat([pd.read_csv(f) for f in glob.glob(f"{ROOT}/**/val_per_well_e3final_best.csv", recursive=True)]).drop_duplicates("id").set_index("id")

def load_map(path):                                                  # E10 e10_common.load_map
    z = np.load(path); p = z["prob"]; x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
    if p.shape == (h, w): return p
    full = np.zeros((h, w), np.uint8); full[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; return full

VARIANTS = {"E11": lambda a, b: a, "E12": lambda a, b: b,
            "mean": lambda a, b: ((a.astype(np.uint16) + b) // 2).astype(np.uint8),
            "w0.65": lambda a, b: np.rint(0.65 * a + 0.35 * b).astype(np.uint8),
            "max": lambda a, b: np.maximum(a, b),
            "geo": lambda a, b: np.rint(np.sqrt(a.astype(np.float32) * b)).astype(np.uint8)}

def top300(c): return [c[k] for k in sorted(range(len(c)), key=lambda k: -sum(q is not None for q in c[k]))[:metric.MAX_CURVES]]
def job(wid):
    out = dict(id=wid)
    try:
        a, b = load_map(M11[wid]), load_map(M12[wid])
        if a.shape != b.shape: return dict(id=wid, err=f"shape {a.shape} vs {b.shape}")
        img = np.asarray(Image.open(f"{find('train_images_' + GT.at[wid, 'part'])}/{wid}.tif").convert("RGB"))
        G = metric._parse_curves(GT.at[wid, "curves"], ValueError, "solution"); Z = metric._parse_zone(GT.at[wid, "zone"])
        for k, f in VARIANTS.items():
            js = json.dumps(top300(E5.curves_from_prob(f(a, b), img, **FINAL)), separators=(",", ":"))
            out[k] = metric.score_well(G, metric._parse_curves(js, metric.ParticipantVisibleError, wid), Z, chunk=metric.WINDOW)
    except Exception as e: out["err"] = repr(e)[:300]
    return out

_z = np.zeros((50, 50), np.uint8) + 200; E5.curves_from_prob(_z, np.zeros((50, 50, 3), np.uint8))   # numba compile before fork
R = []
with Pool(4, maxtasksperchild=4) as pool:
    for n, r in enumerate(pool.imap_unordered(job, IDS)):
        R.append(r); print(f"  {n + 1}/{len(IDS)} {r} | {(time.time() - T0) / 60:.1f} min", flush=True)
D = pd.DataFrame(R).set_index("id"); D.to_csv(f"{OUT}/e15_per_well.csv")

# %%
V = [k for k in VARIANTS if k in D]; ok = D.dropna(subset=V)
res = {k: float(ok[k].mean()) for k in V}
if len(REF): res["sanity_E11_ref"] = float(REF.loc[REF.index.intersection(ok.index), "score"].mean())
rng = np.random.default_rng(0); B = rng.integers(0, len(ok), (5000, len(ok)))
for k in V:
    if k == "E11": continue
    d = (ok[k] - ok["E11"]).values; res[f"{k}-E11"] = float(d.mean()); res[f"{k}-E11_P>0"] = float((d[B].mean(1) > 0).mean())
    res[f"{k}_up/down"] = f"{int((d > 0.005).sum())}/{int((d < -0.005).sum())}"
res["n"] = len(ok); res["min"] = (time.time() - T0) / 60
json.dump(res, open(f"{OUT}/e15_results.json", "w"), indent=1); print(json.dumps(res, indent=1), flush=True)
