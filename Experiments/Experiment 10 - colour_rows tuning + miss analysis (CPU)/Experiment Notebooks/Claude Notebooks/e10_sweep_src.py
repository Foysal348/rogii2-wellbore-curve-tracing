# %% [markdown]
# # Experiment 10: colour_rows knob sweep on the E7 val maps (CPU), shard SHARD_K of SHARD_N
# Same 90 val wells and DEV/CONFIRM split as E5/E8/E9. Maps: E7 val_prob (kernel source foysalemonshanto/rogii2-e7-full).
# For every colour_rows config (teammate src/colour_rows.py, copied verbatim; c5 base = thr 0.4, merge_px 10, merge_px_far 5):
# curves, curve_feats.feats (26 features, verbatim), labels y (E9 e9_cand_src.py labels()/gt_labels(), unchanged) and the
# teammate c5 filter probability. Pickled to /kaggle/working/cand/<id>.pkl; scored and filtered in rogii2-e10-fit.

# %%
import os, sys, json, time, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd, cv2
from PIL import Image
from multiprocessing import Pool
Image.MAX_IMAGE_PIXELS = None
SHARD_K, SHARD_N = SHARD_K_VALUE, SHARD_N_VALUE
CFGS = json.loads('CFGS_VALUE')          # name -> dict(thr=..., **colour_rows kwargs)
T_START = time.time(); BUDGET = 11.5 * 3600
def left(): return BUDGET - (time.time() - T_START)
SEED = 0; PROCS = min(4, os.cpu_count() or 1)
OUT = os.environ.get("E10_OUT", "/kaggle/working"); os.makedirs(f"{OUT}/cand", exist_ok=True)
sys.path.insert(0, OUT); sys.path.insert(0, os.getcwd())
ROOT = os.environ.get("ROGII_INPUT", "/kaggle/input")
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
import colour_rows, curve_feats
import lightgbm as lgb
FILTER_C5 = os.path.join(os.getcwd(), "filter_c5.txt")
MAPS = {}
for dirpath, dirnames, filenames in os.walk(ROOT):                 # E7 kernel output: .../rogii2-e7-full/val_prob/<id>.npz
    if not dirpath.replace("\\", "/").endswith("val_prob"): continue
    for f in filenames:
        if f.endswith(".npz"): MAPS[f[:-4]] = os.path.join(dirpath, f)
print("shard", SHARD_K, "of", SHARD_N, "| configs", len(CFGS), list(CFGS), "| E7 maps:", len(MAPS), "| cpu", os.cpu_count(), flush=True)

# %%
def sample_wells(part, n, n_dev):                                  # unchanged from p2_eval_src.py
    df = pd.read_csv(find(f"train_curves_{part}.csv"), dtype={"id": str})
    df = df.sample(min(n, len(df)), random_state=SEED).reset_index(drop=True); df["part"] = part
    df["split"] = np.where(np.arange(len(df)) < n_dev, "DEV", "CONFIRM"); return df
VAL = pd.concat([sample_wells("b12", 60, 30), sample_wells("b11", 30, 15)], ignore_index=True)
VAL["path"] = [f"{find('train_images_' + p)}/{i}.tif" for i, p in zip(VAL.id, VAL.part)]
VAL["k"] = np.arange(len(VAL)); VAL = VAL[VAL.k % SHARD_N == SHARD_K].reset_index(drop=True)
if os.environ.get("E10_MAX_WELLS"): VAL = VAL.head(int(os.environ["E10_MAX_WELLS"]))
print(VAL.groupby(["part", "split"]).size().to_dict(), "| with map:", sum(i in MAPS for i in VAL.id), flush=True)

def load_map(wid):                                                  # load_run_map of ceil_src.py (E8)
    z = np.load(MAPS[wid]); p = z["prob"]; x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
    if p.shape == (h, w): return p
    full = np.zeros((h, w), np.uint8); full[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; return full

def gt_labels(gts, H, W, r=3):                                      # E9 e9_cand_src.py, unchanged
    L = np.zeros((H, W), np.uint16)
    for i, c in enumerate(gts):
        part = []
        for q in list(c) + [None]:
            if q is None:
                if len(part) > 1: cv2.polylines(L, [np.rint(np.array(part)).astype(np.int32)], False, int(i + 1), 1)
                elif len(part) == 1: x, y = np.rint(part[0]).astype(int); L[min(max(y, 0), H - 1), min(max(x, 0), W - 1)] = i + 1
                part = []
            else: part.append(q)
    return cv2.dilate(L, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))

def labels(c, lab):                                                 # work/crows_filter.py build() L33-44, unchanged (via E9)
    info = []
    for cv in c:
        P = np.array([q for q in cv if q is not None]).astype(int)
        l = lab[np.clip(P[:, 1], 0, lab.shape[0] - 1), np.clip(P[:, 0], 0, lab.shape[1] - 1)]
        dom = np.bincount(l[l > 0]).argmax() if (l > 0).any() else 0
        info.append(((l > 0).mean(), dom, P[:, 1].min(), P[:, 1].max(), len(P)))
    best = {}
    for i, (on, dom, y0, y1, n) in enumerate(info):
        if on >= 0.5:
            for wd in range(y0 // 1600, y1 // 1600 + 1):
                if (dom, wd) not in best or info[best[(dom, wd)]][4] < n:
                    best[(dom, wd)] = i
    y = np.zeros(len(c)); y[sorted(set(best.values()))] = 1
    return y

_BST = None
def job(k):
    global _BST
    r = VAL.iloc[k]; t0 = time.time(); sec = {}
    try:
        if _BST is None: _BST = lgb.Booster(model_file=FILTER_C5)       # loaded in the worker; no training anywhere in this kernel
        with Image.open(r.path) as im: mode = im.mode
        prob = load_map(r.id); img = np.asarray(Image.open(r.path).convert("RGB")); H, W = img.shape[:2]
        assert prob.shape == (H, W), f"map {prob.shape} vs image {(H, W)}"
        lab = gt_labels(json.loads(r.curves), H, W)
        res = {}
        for name, cfg in CFGS.items():
            kw = {a: b for a, b in cfg.items() if a != "thr"}
            t = time.time(); c = colour_rows.colour_row_curves(prob >= int(round(cfg["thr"] * 255)), img, **kw)
            X = curve_feats.feats(c, prob, img) if c else np.zeros((0, len(curve_feats.FEATS)))
            y = labels(c, lab) if c else np.zeros(0)
            res[name] = dict(curves=c, X=X, y=y, p_c5=_BST.predict(X) if len(X) else np.zeros(0)); sec[name] = time.time() - t
        pickle.dump(dict(id=r.id, part=r.part, split=r.split, H=H, W=W, mode=mode, sets=res, sec=sec), open(f"{OUT}/cand/{r.id}.pkl", "wb"), protocol=4)
        return k, {n: (len(v["curves"]), int(v["y"].sum())) for n, v in res.items()}, time.time() - t0, ""
    except Exception as e:
        import traceback; return k, {}, time.time() - t0, "FAILED " + repr(e)[:300] + traceback.format_exc()[-800:]

# %%
order = sorted(range(len(VAL)), key=lambda k: -(os.path.getsize(VAL.path.iloc[k]) if os.path.exists(VAL.path.iloc[k]) else 0))   # big wells first
order = [k for k in order if VAL.id.iloc[k] in MAPS]
class _Local:                                   # local test on Windows (no fork): run the jobs in-process
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def imap_unordered(self, f, it, chunksize=1): return map(f, it)
    def terminate(self): pass
t0 = time.time(); LOG = []
with (_Local() if os.environ.get("E10_LOCAL") else Pool(PROCS, maxtasksperchild=2)) as pool:
    for n, (k, cnt, sec, note) in enumerate(pool.imap_unordered(job, order, chunksize=1)):
        r = VAL.iloc[k]; LOG.append(dict(id=r.id, part=r.part, split=r.split, sec=sec, note=note[:300], **{f"{a}_n": b[0] for a, b in cnt.items()}, **{f"{a}_pos": b[1] for a, b in cnt.items()}))
        print(f"  {n + 1}/{len(order)} {r.id} {r.part} {r.split} {sec:.0f}s {note} | {(time.time() - t0) / 60:.0f} min", flush=True)
        if left() < 1800: print("time guard: stopping", flush=True); pool.terminate(); break
pd.DataFrame(LOG).to_csv(f"{OUT}/cand_log.csv", index=False)
print("failed:", sum(bool(x["note"]) for x in LOG), "| total", f"{(time.time() - T_START) / 3600:.2f} h")
