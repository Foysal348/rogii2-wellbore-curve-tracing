# %% [markdown]
# # Experiment 17: ceiling of a per-curve output (CPU, GT only, no images)
# Question: if a model outputs every curve separately (per-row x per curve: per-row softmax / conditioned tracer / slots),
# how much score is lost to (a) output stride and x quantisation, (b) x error, (c) a cap of K curves per window,
# (d) breaks at crop borders (no stitching), (e) identity swaps where two curves touch?  Compare with E8 T0b 0.851
# (thin GT through our linking decoder). Same 90 E5 val wells, official metric per 1,600-row window.

# %%
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from skimage.measure import approximate_polygon
T0 = time.time(); SEED = 0; OUT = "/kaggle/working"; ROOT = "/kaggle/input"
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
sys.path.insert(0, os.getcwd()); import e8_ceil as C
def sample_wells(part, n, n_dev):                                  # unchanged from p2_eval_src.py / E8
    df = pd.read_csv(find(f"train_curves_{part}.csv"), dtype={"id": str})
    df = df.sample(min(n, len(df)), random_state=SEED).reset_index(drop=True); df["part"] = part
    df["split"] = np.where(np.arange(len(df)) < n_dev, "DEV", "CONFIRM"); return df
VAL = pd.concat([sample_wells("b12", 60, 30), sample_wells("b11", 30, 15)], ignore_index=True)
print("wells", len(VAL), "| native metric:", metric._NATIVE is not None, flush=True)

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

# %%  representation of one window: matrix X (curves x rows) of per-row x, NaN = no curve
def window_matrix(rows, a, b):
    n = b - a + 1; X = []
    for r in rows:
        x = r["x"]; lo = max(a, r["ymin"]); hi = min(b, r["ymin"] + len(x) - 1)
        if hi < lo: continue
        v = np.full(n, np.nan, np.float32); v[lo - a:hi - a + 1] = x[lo - r["ymin"]:hi - r["ymin"] + 1]
        if np.isfinite(v).sum() >= 2: X.append(v)
    return np.array(X) if X else np.zeros((0, n), np.float32)

def swap_at_touch(X, p, rng, near=2.0):
    """[X] identity error: where two curves come within `near` px (onset of a touching run), their tails are swapped with prob p"""
    X = X.copy(); C_, n = X.shape; ev = []
    for i in range(C_):
        for j in range(i + 1, C_):
            d = np.abs(X[i] - X[j]); c = np.isfinite(d) & (d < near)
            on = np.flatnonzero(c & ~np.r_[False, c[:-1]])
            ev += [(int(r), i, j) for r in on]
    slot = list(range(C_)); nsw = 0
    for r, i, j in sorted(ev):
        if rng.random() >= p: continue
        a, b = slot[i], slot[j]; t = X[a, r:].copy(); X[a, r:] = X[b, r:]; X[b, r:] = t; slot[i], slot[j] = b, a; nsw += 1
    return X, len(ev), nsw

def to_poly(v, a, stride, q, sig, rng, brk):
    """per-row x of one slot -> polyline with nulls: sample every `stride` rows (and the last row of each run), x rounded to q px,
    + gaussian error sig px (smooth over 32 rows, as a learned output), runs cut every `brk` rows (crop borders, no stitching)"""
    ok = np.isfinite(v)
    if sig > 0:
        e = rng.normal(0, sig, len(v) + 64); k = np.ones(32) / 32; e = np.convolve(e, k, "same")[32:32 + len(v)] / np.sqrt(1 / 32)
        v = v + e.astype(np.float32)
    out = []; idx = np.flatnonzero(ok)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []
    for run in runs:
        pieces = [run] if not brk else [run[(a + run) // brk == (a + run[0]) // brk + m] for m in range((a + run[-1]) // brk - (a + run[0]) // brk + 1)]
        for pr in pieces:
            if len(pr) < 2: continue
            s = pr[::stride]
            if s[-1] != pr[-1]: s = np.r_[s, pr[-1]]
            x = v[s]
            if q > 1: x = np.round(x / q) * q
            pts = np.column_stack([x, a + s]).astype(float)
            if len(pts) > 2: pts = approximate_polygon(pts, 0.5)
            if out: out.append(None)
            out.extend(np.round(pts, 1).tolist())
    return out

CFG = {  # name: (stride, q, sig, K, brk, swap_p)
    "exact":    (1, 1, 0, 0, 0, 0),     "s2q2": (2, 2, 0, 0, 0, 0),   "s4q4": (4, 4, 0, 0, 0, 0),   "s8q8": (8, 8, 0, 0, 0, 0),
    "s4_err1":  (4, 1, 1, 0, 0, 0),     "s4_err2": (4, 1, 2, 0, 0, 0), "s4_err4": (4, 1, 4, 0, 0, 0),
    "K8":       (4, 1, 0, 8, 0, 0),     "K16": (4, 1, 0, 16, 0, 0),    "K32": (4, 1, 0, 32, 0, 0),
    "brk512":   (4, 1, 0, 0, 512, 0),   "brk256": (4, 1, 0, 0, 256, 0),
    "swap10":   (4, 1, 0, 0, 0, 0.1),   "swap30": (4, 1, 0, 0, 0, 0.3), "swap50": (4, 1, 0, 0, 0, 0.5),
    "real_guess": (4, 1, 2, 32, 0, 0.1),                                     # s4, 2 px error, 32 slots, 10 % swaps
}

def job(k):
    r = VAL.iloc[k]; out = []; st = {}
    try:
        rows = C.gt_rows(json.loads(r.curves)); zone = metric._parse_zone(r.zone)
        H = int(max(rr["ymin"] + len(rr["x"]) for rr in rows)) + 1
        wins = C.windows_of(zone, H); mats = [(a, window_matrix(rows, a, b)) for a, b in wins]
        st["max_curves_win"] = max([len(M) for _, M in mats] or [0])
        for name, (stride, q, sig, K, brk, sp) in CFG.items():
            rng = np.random.default_rng(k * 1000 + len(name)); lanes = []; nev = nsw = 0
            for a, M in mats:
                if sp > 0 and len(M) > 1: M, e1, e2 = swap_at_touch(M, sp, rng); nev += e1; nsw += e2
                if K and len(M) > K: M = M[np.argsort(-np.isfinite(M).sum(1), kind="stable")[:K]]
                for i, v in enumerate(M):
                    poly = to_poly(v, a, stride, q, sig, rng, brk)
                    if not poly: continue
                    while len(lanes) <= i: lanes.append([])
                    if lanes[i]: lanes[i].append(None)
                    lanes[i].extend(poly)
            lanes = [l for l in lanes if sum(p is not None for p in l) >= 2]
            assert len(lanes) <= metric.MAX_CURVES, f"{name}: {len(lanes)} lanes"
            w = windows(r.curves, json.dumps(lanes, separators=(",", ":")), r.zone)
            if sp: st[f"{name}_touch_events"] = nev; st[f"{name}_swaps"] = nsw
            out.append((name, [tuple(map(float, x)) for x in w]))
        return k, out, st, ""
    except Exception as e:
        import traceback; return k, out, st, "FAILED " + repr(e)[:200] + traceback.format_exc()[-600:]

# %%
PW, WIN, ST = [], [], []
with Pool(4) as pool:
    for n, (k, out, st, note) in enumerate(pool.imap_unordered(job, range(len(VAL)))):
        r = VAL.iloc[k]
        for name, w in out:
            if not w: continue
            a = np.array(w); s = a.mean(0)
            PW.append(dict(config=name, id=r.id, part=r.part, split=r.split, score=s[0], pairs=s[1], missed=s[2], spurious=s[3]))
            WIN += [dict(config=name, id=r.id, split=r.split, gt_n=int(x[1] + x[2]), score=x[0]) for x in w]
        ST.append(dict(id=r.id, note=note[:300], **st))
        if note or n % 15 == 0: print(f"  {n + 1}/{len(VAL)} {r.id} {note} | {(time.time() - T0) / 60:.1f} min", flush=True)
PW = pd.DataFrame(PW); WIN = pd.DataFrame(WIN); PW.to_csv(f"{OUT}/per_well.csv", index=False); WIN.to_csv(f"{OUT}/windows.csv", index=False)
pd.DataFrame(ST).to_csv(f"{OUT}/stats.csv", index=False)
BUCKETS = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 10 ** 6, ">8")]
R = []
for name in CFG:
    d = PW[PW.config == name]; w = WIN[WIN.config == name]
    if not len(d): continue
    row = dict(config=name, n=len(d), all=d.score.mean(), dev=d[d.split == "DEV"].score.mean(), conf=d[d.split == "CONFIRM"].score.mean(),
               missed=d.missed.mean(), spurious=d.spurious.mean())
    for lo, hi, b in BUCKETS:
        z = w[(w.gt_n >= lo) & (w.gt_n <= hi)]; row[f"win[{b}]"] = z.score.mean() if len(z) else np.nan
    R.append(row)
R = pd.DataFrame(R); R.to_csv(f"{OUT}/results.csv", index=False)
pd.set_option("display.width", 250); print(R.round(4).to_string(index=False))
print("reference E8: T0b (thin GT + our linking decoder) 0.851, >8 windows 0.588 | failures:", sum(bool(s["note"]) for s in ST),
      f"| total {(time.time() - T0) / 60:.1f} min", flush=True)
