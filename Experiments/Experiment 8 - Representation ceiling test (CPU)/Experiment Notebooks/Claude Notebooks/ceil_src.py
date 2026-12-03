# %% [markdown]
# # Experiment 8: representation ceilings on GT-derived inputs (CPU), shard SHARD_K of SHARD_N
# Write-up/PATH_TO_095.md §3. Same 90 val wells and DEV/CONFIRM split as E5 (`p2_eval_src.py`), final decoder
# (E3 + MIN_TRACK 1200, ACCEPT 12, DX_BASE 90), official metric window by window (1,600 rows). Configs per well:
#   T0-e3   GT mask PNG, E3 default decoder (E5 reference 0.772)        T0   GT mask PNG, final decoder
#   T0b     thin 1-px GT from the polylines (E6 S5 code), final          T1   thin GT + true slope + touching cut 2 px (e8_decoder), final
#   T1-4px  as T1 with the plan's 4 px / +-4 cut
#   T2      thin GT, tracer stand-in from GT seeds                       T3   thin GT, tracer from seeds of the final-decoder chains on S0a maps
#   T4      as T2, guides shifted +-3 px and 5 % swapped to the nearest other curve
#   S0a     final decoder on the S0a val_prob map (E5 reference; also the source of the T3 seeds)
# Outputs in /kaggle/working: per_well.csv, windows.csv (with gt_n = GT curves in the window), results.csv, trace_stats.csv

# %%
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("NUMBA_CACHE_DIR", "/kaggle/temp/numba" if os.path.isdir("/kaggle") else "nb_cache")
import numpy as np, pandas as pd
from PIL import Image
from multiprocessing import Pool
Image.MAX_IMAGE_PIXELS = None
SHARD_K, SHARD_N = SHARD_K_VALUE, SHARD_N_VALUE
T_START = time.time(); BUDGET = 11.5 * 3600
def left(): return BUDGET - (time.time() - T_START)
SEED = 0; PROCS = min(4, os.cpu_count() or 1)
OUT = os.environ.get("E8_OUT", "/kaggle/working"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, OUT); sys.path.insert(0, os.getcwd())
ROOT = os.environ.get("ROGII_INPUT", "/kaggle/input")
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
import e5_decoder as E5, e8_decoder as E8, e8_ceil as C
FINAL = dict(MIN_TRACK=1200, ACCEPT=12.0, DX_BASE=90.0)
RUNMAPS = {}
for dirpath, dirnames, filenames in os.walk(ROOT):                 # E6 S0a kernel output: .../rogii2-e6-s0a/val_prob/<id>.npz
    run = [q for q in dirpath.replace("\\", "/").split("/") if q.startswith("rogii2-e6-")]
    if not run or not dirpath.replace("\\", "/").endswith("val_prob"): continue
    for f in filenames:
        if f.endswith(".npz"): RUNMAPS[(run[0][len("rogii2-e6-"):], f[:-4])] = os.path.join(dirpath, f)
print("shard", SHARD_K, "of", SHARD_N, "| runs:", sorted({r for r, _ in RUNMAPS}), "| s0a maps:", sum(r == "s0a" for r, _ in RUNMAPS),
      "| cpu", os.cpu_count(), "| native metric:", metric._NATIVE is not None, flush=True)

# %%
def sample_wells(part, n, n_dev):                                  # unchanged from p2_eval_src.py
    df = pd.read_csv(find(f"train_curves_{part}.csv"), dtype={"id": str})
    df = df.sample(min(n, len(df)), random_state=SEED).reset_index(drop=True); df["part"] = part
    df["split"] = np.where(np.arange(len(df)) < n_dev, "DEV", "CONFIRM"); return df
VAL = pd.concat([sample_wells("b12", 60, 30), sample_wells("b11", 30, 15)], ignore_index=True)
VAL["path"] = [f"{find('train_images_' + p)}/{i}.tif" for i, p in zip(VAL.id, VAL.part)]
VAL["k"] = np.arange(len(VAL)); VAL = VAL[VAL.k % SHARD_N == SHARD_K].reset_index(drop=True)
if os.environ.get("E8_MAX_WELLS"): VAL = VAL.head(int(os.environ["E8_MAX_WELLS"]))
print(VAL.groupby(["part", "split"]).size().to_dict(), "| with s0a map:", sum(("s0a", i) in RUNMAPS for i in VAL.id), flush=True)
CONFIGS = ["T0-e3", "T0", "T0b", "T1", "T1-4px", "T2", "T3", "T4", "S0a"]

# %%
def windows(gt_cell, pred_cell, zone_cell):                         # unchanged from p2_eval_src.py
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

def load_run_map(run, wid, H, W):                                   # build_prob(tta={"run": ...}) of p2_eval_src.py
    fp = RUNMAPS.get((run, wid))
    if fp is None: return None
    z = np.load(fp); p = z["prob"]; x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
    if p.shape == (h, w): return p
    full = np.zeros((h, w), np.uint8); full[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; return full

_z = np.zeros((50, 50), np.uint8) + 200; _i = np.zeros((50, 50, 3), np.uint8)
E5.curves_from_prob(_z, _i); E8.curves_from_prob(_z, _i, SLOPE_MAP=np.zeros((50, 50), np.int8), CUT_MAP=np.zeros((50, 50), bool))   # numba compile before fork
C.trace(np.ones((50, 50), np.uint8), 0, 49, 25.0, 0.0, 24, 4.0, 0.1, 1.5, 0.5, 0.5, 0.02, 0.02, 600)
def job(k):
    r = VAL.iloc[k]; out = []; stats = {}
    try:
        img = np.asarray(Image.open(r.path).convert("RGB")); H, W = img.shape[:2]
        gts = json.loads(r.curves); rows = C.gt_rows(gts)
        thin = C.thin_mask(rows, 0, 0, H, W)
        m = np.asarray(Image.open(f"{find('train_masks_' + r.part)}/{r.id}.png")); m = m[..., 0] if m.ndim == 3 else m
        mask = (m > 0).astype(np.uint8) * 255; del m
        wins = C.windows_of(metric._parse_zone(r.zone), H)
        s0a = load_run_map("s0a", r.id, H, W); s0a_curves = None
        for name in CONFIGS:
            t = time.time()
            if name == "T0-e3":
                c = E5.curves_from_prob(mask, img)
                if k < 3 or os.environ.get("E8_LOCAL"):
                    assert E8.curves_from_prob(mask, img) == c, f"E8 defaults differ from E5 on {r.id}"
            elif name == "T0": c = E5.curves_from_prob(mask, img, **FINAL)
            elif name == "T0b": c = E5.curves_from_prob(thin * 255, img, **FINAL)
            elif name == "T1":
                SM, CUT = C.slope_cut_maps(rows, H, W); stats["cut_share"] = float(CUT.mean())
                c = E8.curves_from_prob(thin * 255, img, SLOPE_MAP=SM, CUT_MAP=CUT, **FINAL); del SM, CUT
            elif name == "T1-4px":
                SM, CUT = C.slope_cut_maps(rows, H, W, near=4.0, rad=4); stats["cut4_share"] = float(CUT.mean())
                c = E8.curves_from_prob(thin * 255, img, SLOPE_MAP=SM, CUT_MAP=CUT, **FINAL); del SM, CUT
            elif name == "T2": c, st = C.trace_well(thin, wins, C.gt_seeds(rows)); stats.update({f"T2_{a}": b for a, b in st.items()})
            elif name == "T4":
                rng = np.random.default_rng(int(r.id[:8], 16) if all(ch in "0123456789abcdef" for ch in r.id[:8].lower()) else k)
                c, st = C.trace_well(thin, wins, C.corrupt_seeds(C.gt_seeds(rows), rows, rng)); stats.update({f"T4_{a}": b for a, b in st.items()})
            elif name == "S0a":
                if s0a is None: continue
                c = s0a_curves = E5.curves_from_prob(s0a, img, **FINAL)
            elif name == "T3":
                if s0a is None: continue
                if s0a_curves is None: s0a_curves = E5.curves_from_prob(s0a, img, **FINAL)
                c, st = C.trace_well(thin, wins, C.chain_seeds(s0a_curves)); stats.update({f"T3_{a}": b for a, b in st.items()})
            sec = time.time() - t
            assert len(c) <= metric.MAX_CURVES, f"{name}: {len(c)} curves"
            js = json.dumps(c, separators=(",", ":"))
            w = windows(r.curves, js, r.zone)
            if name == "T0-e3":
                ref = metric.score_per_well(pd.DataFrame([dict(id=r.id, curves=r.curves, zone=r.zone)]), pd.DataFrame([dict(id=r.id, curves=js)]),
                                            "id", details=True, n_jobs=1)[r.id]
                assert (ref is None and not w) or (ref is not None and abs(np.mean([x[0] for x in w]) - ref[0]) < 1e-9), "window scores differ from the metric"
            out.append((name, sec, [tuple(map(float, x)) for x in w]))
        stats.update(H=H, W=W, n_gt=len(gts), n_win=len(wins))
        return k, out, stats, ""
    except Exception as e:
        import traceback; return k, out, stats, "FAILED " + repr(e)[:300] + traceback.format_exc()[-800:]

# %%
t0 = time.time(); PW, WIN, ST = [], [], []
order = sorted(range(len(VAL)), key=lambda k: -(os.path.getsize(VAL.path.iloc[k]) if os.path.exists(VAL.path.iloc[k]) else 0))   # big wells first
class _Local:                                   # local test on Windows (no fork): run the jobs in-process
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def imap_unordered(self, f, it, chunksize=1): return map(f, it)
    def terminate(self): pass
with (_Local() if os.environ.get("E8_LOCAL") else Pool(PROCS, maxtasksperchild=4)) as pool:
    for n, (k, out, stats, note) in enumerate(pool.imap_unordered(job, order, chunksize=1)):
        r = VAL.iloc[k]
        for name, sec, w in out:
            if not w: continue
            a = np.array(w); s = a.mean(0)
            PW.append(dict(config=name, id=r.id, part=r.part, split=r.split, score=s[0], pairs=s[1], missed=s[2], spurious=s[3], sec=sec))
            WIN += [dict(config=name, id=r.id, part=r.part, split=r.split, win=i, gt_n=int(x[1] + x[2]), score=x[0], pairs=x[1], missed=x[2], spurious=x[3])
                    for i, x in enumerate(w)]
        ST.append(dict(id=r.id, part=r.part, split=r.split, note=note[:200], **stats))
        sc = {name: round(float(np.mean([x[0] for x in w])), 3) for name, _, w in out if w}
        print(f"  {n + 1}/{len(VAL)} {r.id} {r.part} {r.split} {sc} {note} | {(time.time() - t0) / 60:.0f} min", flush=True)
        if n % 5 == 4: pd.DataFrame(PW).to_csv(f"{OUT}/per_well.csv", index=False)
        if left() < 1800: print("time guard: stopping", flush=True); pool.terminate(); break
PW = pd.DataFrame(PW); PW.to_csv(f"{OUT}/per_well.csv", index=False); WIN = pd.DataFrame(WIN); WIN.to_csv(f"{OUT}/windows.csv", index=False)
pd.DataFrame(ST).to_csv(f"{OUT}/trace_stats.csv", index=False)

# %%
BUCKETS = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 10 ** 6, ">8")]
rows = []
for name in CONFIGS:
    d = PW[PW.config == name]; w = WIN[WIN.config == name] if len(WIN) else WIN
    if not len(d): continue
    row = dict(config=name, n=len(d), sec_per_well=d.sec.mean())
    for tag, q, qw in (("all", d, w), ("dev", d[d.split == "DEV"], w[w.split == "DEV"]), ("conf", d[d.split == "CONFIRM"], w[w.split == "CONFIRM"])):
        row.update({f"{tag}": q.score.mean(), f"{tag}_n": len(q), f"{tag}_missed": q.missed.mean(), f"{tag}_spurious": q.spurious.mean()})
        for lo, hi, b in BUCKETS:
            z = qw[(qw.gt_n >= lo) & (qw.gt_n <= hi)]
            row[f"{tag}_win[{b}]"] = z.score.mean() if len(z) else np.nan
    rows.append(row)
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/results.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(R[["config", "n", "all", "dev", "conf"] + [f"all_win[{b}]" for _, _, b in BUCKETS] + ["all_missed", "all_spurious", "sec_per_well"]].round(4).to_string(index=False))
print(f"total {(time.time() - T_START) / 3600:.2f} h")
