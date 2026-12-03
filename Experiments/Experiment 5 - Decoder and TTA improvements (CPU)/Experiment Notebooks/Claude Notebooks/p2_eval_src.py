# %% [markdown]
# # Experiment 5, phase 2: decoder and TTA variants on the saved phase-1 maps (CPU), group GROUP_NAME
# Maps come from the phase-1 kernels (kernel_sources rogii2-e5-maps-k1..k5). Every config is decoded on every well that has the
# maps it needs and scored with the official metric, window by window (1,600 rows). Outputs in /kaggle/working:
#   results.csv  config, all/b12/b11, pairs/missed/spurious, the same for DEV and CONFIRM, per-well median and p10
#   per_well.csv config, id, part, split, score, pairs, missed, spurious, sec
#   windows.csv  config, id, window index, score, pairs, missed, spurious (for the window oracle)

# %%
import os, sys, json, time, glob
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("NUMBA_CACHE_DIR", "/kaggle/temp/numba" if os.path.isdir("/kaggle") else "nb_cache")
import numpy as np, pandas as pd
from PIL import Image
from multiprocessing import Pool
Image.MAX_IMAGE_PIXELS = None
GROUP = GROUP_NAME
T_START = time.time(); BUDGET = 11.5 * 3600
def left(): return BUDGET - (time.time() - T_START)
SEED = 0; PROCS = min(4, os.cpu_count() or 1)
OUT = "p2_out" if os.environ.get("E5_LOCAL") else "/kaggle/working"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, OUT); sys.path.insert(0, os.getcwd())
ROOT = os.environ.get("ROGII_INPUT", "/kaggle/input")
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
import e3_decoder as E3, e5_decoder as E5
MAPS = {}; RUNMAPS = {}
for dirpath, dirnames, filenames in os.walk(ROOT):
    for f in filenames:
        if not f.endswith(".npz"): continue
        b = f[:-4]
        if "_v" in b and b.rsplit("_v", 1)[1].isdigit(): wid, v = b.rsplit("_v", 1); v = int(v)
        else: wid, v = b, "base"                         # E6 format: val_prob/<id>.npz = the model's flip-TTA map (what is submitted)
        MAPS.setdefault((wid, v), os.path.join(dirpath, f))
        run = [q for q in dirpath.replace("\\", "/").split("/") if q.startswith("rogii2-e6-")]
        if run and v == "base": RUNMAPS[(run[0][len("rogii2-e6-"):], wid)] = os.path.join(dirpath, f)   # re-score mode: one map per E6 run
print("runs:", sorted({r for r, _ in RUNMAPS}), "| group", GROUP, "| cpu", os.cpu_count(), "| maps found:", len(MAPS), "| native metric:", metric._NATIVE is not None, flush=True)

# %%
def sample_wells(part, n, n_dev):
    df = pd.read_csv(find(f"train_curves_{part}.csv"), dtype={"id": str})
    df = df.sample(min(n, len(df)), random_state=SEED).reset_index(drop=True); df["part"] = part
    df["split"] = np.where(np.arange(len(df)) < n_dev, "DEV", "CONFIRM"); return df
VAL = pd.concat([sample_wells("b12", 60, 30), sample_wells("b11", 30, 15)], ignore_index=True)
VAL["path"] = [f"{find('train_images_' + p)}/{i}.tif" for i, p in zip(VAL.id, VAL.part)]
VAL["views"] = [[v for (w, v) in MAPS if w == i] for i in VAL.id]
print(VAL.groupby(["part", "split"]).size().to_dict(), "| wells with base:", sum("base" in v for v in VAL.views), "| with v0:", sum(0 in v for v in VAL.views),
      "| with v1:", sum(1 in v for v in VAL.views), "| with all 7 views:", sum(set(range(7)) <= set(v) for v in VAL.views), flush=True)

# %% [markdown]
# ## Configs of this group. Each = (name, decoder params, TTA spec, decoder); TTA spec keys: flip, mask, bin (weights)

# %%
def g(*vals, key):
    return [(f"{key}={v}", {key: v}) for v in vals]
BASE = [("e3 default", {}, {}, "e3")]
GROUPS = {
    # S0a run (lean, after the early ep43 run): #15 grid extended at the edge it peaked on; #9-#11 trimmed to their best/typical values
    "A": [("gt-mask e3", {}, {"gt": 1}, "e3")]
         + [(f"MIN_TRACK={m},ACCEPT={a},DX_BASE={d}", dict(MIN_TRACK=m, ACCEPT=a, DX_BASE=d), {}, "e5")
            for m in (400, 600, 800, 1200) for a in (8.0, 12.0) for d in (15.0, 25.0, 40.0) if (m, a, d) != (400, 8.0, 15.0)]
         + [(n, p, {}, "e5") for n, p in g(0.85, key="REL_PMIN") + g(0.35, key="REL_LEN")],
    "B": [(n, p, {}, "e5") for n, p in g(5.6, key="EMIT_CAP") + g(0.25, 2.0, key="W_PROB")]
         + [("EMIT_KIND=1,EMIT_CAP=3.0", dict(EMIT_KIND=1, EMIT_CAP=3.0), {}, "e5"), ("LINK_PROB=cap,LINK_CAP=4.5", dict(LINK_PROB="cap", LINK_CAP=4.5), {}, "e5"),
            ("LINK_PROB=cauchy,LINK_CAP=2.0", dict(LINK_PROB="cauchy", LINK_CAP=2.0), {}, "e5")]
         + [(n, p, {}, "e5") for n, p in g(1.5, key="W_SLOPE") + g(3.0, key="LAM") + g(0.25, key="W_SMAG")]
         + [("WITNESS_LINK=True", dict(WITNESS_LINK=True), {}, "e5"), ("WITNESS_FILL=True,WIT_SLOPE_TOL=1.0", dict(WITNESS_FILL=True, WIT_SLOPE_TOL=1.0), {}, "e5")],
    "D": [(n, p, {}, "e5") for n, p in g(0.5, 0.75, 1.5, 2.0, 3.0, key="TEMP")]
         + [("TEMP_NEFF=True", dict(TEMP_NEFF=True), {}, "e5")]
         + [(n, p, {}, "e5") for n, p in g(0.5, 1.0, 2.0, 4.0, key="W_INK") + g(0.5, 1.0, 2.0, key="W_INKE") + g(0.5, 1.0, 2.0, key="W_WIDTH")]
         + [(f"W_WIDTH={w},WIDTH_GRAY_ONLY", dict(W_WIDTH=w, WIDTH_GRAY_ONLY=True), {}, "e5") for w in (1.0, 2.0)],
    "E": [("flip=0", {}, {"flip": 0.0}, "e5"), ("flip=0.5", {}, {"flip": 0.5}, "e5")]
         + [(f"mask={w}", {}, {"mask": w}, "e5") for w in (-0.1, -0.05, 0.25, 0.5, 1.0)]
         + [(f"bin={w}", {}, {"bin": w}, "e5") for w in (0.25, 0.5)]
         + [("bin=0.25,mask=0.25", {}, {"bin": 0.25, "mask": 0.25}, "e5")],
}
CUSTOM = [] if GROUP in GROUPS else [tuple(c) + ("e5",) * (4 - len(c)) for c in json.loads(CUSTOM_JSON)]
CONFIGS = CUSTOM if GROUP.startswith("R") else BASE + (GROUPS[GROUP] if GROUP in GROUPS else CUSTOM)   # R*: re-score E6 runs   # round 2: CUSTOM_JSON is written by build_nb.py
for c in CONFIGS: print("  config:", c[0], c[1], c[2], c[3], flush=True)
CHECK_IDENTITY = GROUP in ("A",)                # every well in group A, the first 5 wells elsewhere

# %%
def windows(gt_cell, pred_cell, zone_cell):
    """per-window (score, pairs, missed, spurious), same windows and numbers as metric.score_per_well"""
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

def load_map(wid, v):
    z = np.load(MAPS[(wid, v)])
    if "p" in z: return z["p"]
    p = z["prob"]; x0, y0 = (int(a) for a in z["offset"]); H, W = (int(a) for a in z["shape"])
    if p.shape == (H, W): return p
    full = np.zeros((H, W), np.uint8); full[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; return full   # zone-only map
def build_prob(wid, views, tta, part):
    """base map = E6 val_prob (flip-TTA average) if present, else view v0. TTA: flip=w -> (1-w) v0 + w v1 from the views
    (flip=0 = no flip); mask=w -> P + w (mean(P, v3..v6) - P); bin=w -> (1-w) P + w v2"""
    if tta.get("run"):
        fp = RUNMAPS.get((tta["run"], wid))
        if fp is None: return None
        z = np.load(fp); p = z["prob"]; x0, y0 = (int(a) for a in z["offset"]); H, W = (int(a) for a in z["shape"])
        if p.shape == (H, W): return p
        full = np.zeros((H, W), np.uint8); full[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; return full
    if tta.get("gt"):
        m = np.asarray(Image.open(f"{find('train_masks_' + part)}/{wid}.png")); m = m[..., 0] if m.ndim == 3 else m
        return (m > 0).astype(np.uint8) * 255
    has_base = "base" in views
    need = ({0, 1} if "flip" in tta else set()) | ({3, 4, 5, 6} if "mask" in tta else set()) | ({2} if tta.get("bin") else set())
    if not has_base or "flip" in tta: need |= {0}
    if not need <= set(views): return None
    if "flip" in tta: P = (1 - tta["flip"]) * load_map(wid, 0).astype(np.float32) + tta["flip"] * load_map(wid, 1).astype(np.float32)
    else:
        p0 = load_map(wid, "base" if has_base else 0)
        if not tta: return p0
        P = p0.astype(np.float32)
    if "mask" in tta:
        mean = (P + sum(load_map(wid, v).astype(np.float32) for v in (3, 4, 5, 6))) / 5.0
        P = P + tta["mask"] * (mean - P)
    if tta.get("bin"): P = (1 - tta["bin"]) * P + tta["bin"] * load_map(wid, 2).astype(np.float32)
    return np.clip(np.rint(P), 0, 255).astype(np.uint8)

E3.curves_from_prob(np.zeros((50, 50), np.uint8) + 200, np.zeros((50, 50, 3), np.uint8))   # numba compile before the pool forks
E5.curves_from_prob(np.zeros((50, 50), np.uint8) + 200, np.zeros((50, 50, 3), np.uint8), W_INKE=1.0, EMIT_KIND=1)
def job(k):
    r = VAL.iloc[k]; out = []
    if 0 not in r.views and "base" not in r.views and not RUNMAPS: return k, out, "no map"
    try:
        img = np.asarray(Image.open(r.path).convert("RGB")); note = ""
        for ci, (name, params, tta, dec) in enumerate(CONFIGS):
            prob = build_prob(r.id, r.views, tta, r.part)
            if prob is None: continue
            t = time.time()
            c = (E3.curves_from_prob(prob, img, **params) if dec == "e3" else E5.curves_from_prob(prob, img, **params))
            sec = time.time() - t
            if ci == 0 and not params and dec == "e3" and (CHECK_IDENTITY or k < 5):   # E5 with defaults must equal E3 on the real map
                assert E5.curves_from_prob(prob, img) == c, f"E5 defaults differ from E3 on {r.id}"; note = "identity ok"
            js = json.dumps(c, separators=(",", ":"))
            w = windows(r.curves, js, r.zone)
            if ci == 0:
                ref = metric.score_per_well(pd.DataFrame([dict(id=r.id, curves=r.curves, zone=r.zone)]), pd.DataFrame([dict(id=r.id, curves=js)]),
                                            "id", details=True, n_jobs=1)[r.id]
                assert (ref is None and not w) or (ref is not None and abs(np.mean([x[0] for x in w]) - ref[0]) < 1e-9), "window scores differ from the metric"
            out.append((name, sec, [tuple(map(float, x)) for x in w]))
        return k, out, note
    except Exception as e:
        import traceback; return k, out, "FAILED " + repr(e)[:300] + traceback.format_exc()[-600:]

# %%
t0 = time.time(); PW, WIN = [], []
order = sorted(range(len(VAL)), key=lambda k: -(os.path.getsize(VAL.path.iloc[k]) if os.path.exists(VAL.path.iloc[k]) else 0))           # big wells first
class _Local:                                   # local test on Windows (no fork): run the jobs in-process
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def imap_unordered(self, f, it, chunksize=1): return map(f, it)
    def terminate(self): pass
with (_Local() if os.environ.get("E5_LOCAL") else Pool(PROCS, maxtasksperchild=6)) as pool:
    for n, (k, out, note) in enumerate(pool.imap_unordered(job, order, chunksize=1)):
        r = VAL.iloc[k]
        for name, sec, w in out:
            if not w: continue
            a = np.array(w); s = a.mean(0)
            PW.append(dict(config=name, id=r.id, part=r.part, split=r.split, score=s[0], pairs=s[1], missed=s[2], spurious=s[3], sec=sec))
            WIN += [dict(config=name, id=r.id, win=i, score=x[0], pairs=x[1], missed=x[2], spurious=x[3]) for i, x in enumerate(w)]
        print(f"  {n + 1}/{len(VAL)} {r.id} {r.part} {r.split} {len(out)} configs {note} | {(time.time() - t0) / 60:.0f} min", flush=True)
        if n % 10 == 9: pd.DataFrame(PW).to_csv(f"{OUT}/per_well.csv", index=False)
        if left() < 1800: print("time guard: stopping", flush=True); pool.terminate(); break
PW = pd.DataFrame(PW); PW.to_csv(f"{OUT}/per_well.csv", index=False); pd.DataFrame(WIN).to_csv(f"{OUT}/windows.csv", index=False)

# %%
def summary(d):
    r = {}
    for tag, q in (("", d), ("dev_", d[d.split == "DEV"]), ("conf_", d[d.split == "CONFIRM"])):
        r.update({f"{tag}all": q.score.mean(), f"{tag}b12": q[q.part == "b12"].score.mean(), f"{tag}b11": q[q.part == "b11"].score.mean(),
                  f"{tag}pairs": q.pairs.mean(), f"{tag}missed": q.missed.mean(), f"{tag}spurious": q.spurious.mean(),
                  f"{tag}median": q.score.median(), f"{tag}p10": q.score.quantile(0.1), f"{tag}n": len(q)})
    return r
rows = []
for name, params, tta, dec in CONFIGS:
    d = PW[PW.config == name]
    if len(d): rows.append(dict(config=name, params=json.dumps(params), tta=json.dumps(tta), decoder=dec, sec_per_well=d.sec.mean(), **summary(d)))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/results.csv", index=False)
pd.set_option("display.width", 250)
print(R[["config", "n", "all", "dev_all", "conf_all", "dev_median", "dev_p10", "pairs", "missed", "spurious", "sec_per_well"]].to_string(index=False))
print(f"total {(time.time() - T_START) / 3600:.2f} h")
