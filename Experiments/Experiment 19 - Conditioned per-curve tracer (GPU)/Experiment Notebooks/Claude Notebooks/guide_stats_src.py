# %% [markdown]
# # E19 guide stats (CPU): how wrong are real decoder chains as a tracer guide?
# E11 best.pth val maps (rogii2-e11-infer, wells never trained by E11) -> E5 final decoder (E18 "base") -> chains.
# Per GT curve the chain with most rows within 4 px = its guide. Per row: on (|dx| <= 4, signed dx kept), swap (chain sits on
# another GT curve), off (chain > 4 px, no other curve), gap (chain absent). Run lengths of each state, others-channel coverage,
# missed curves. Feeds tracer_label corruption in build_e19.py. Loader / decoder / wells = e18_src.py unchanged.

# %%
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("NUMBA_CACHE_DIR", "/kaggle/temp/numba")
import numpy as np, pandas as pd
from PIL import Image
from multiprocessing import Pool
Image.MAX_IMAGE_PIXELS = None
T0 = time.time(); SEED = 0; OUT = "/kaggle/working"; ROOT = "/kaggle/input"
sys.path.insert(0, os.getcwd())
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
import e18_decoder as D, e8_ceil as C
MAPS = {}
for dirpath, dirnames, filenames in os.walk(ROOT):
    if dirpath.replace("\\", "/").endswith("val_prob_best"):
        for f in filenames:
            if f.endswith(".npz"): MAPS[f[:-4]] = os.path.join(dirpath, f)
def sample_wells(part, n, n_dev):
    df = pd.read_csv(find(f"train_curves_{part}.csv"), dtype={"id": str})
    df = df.sample(min(n, len(df)), random_state=SEED).reset_index(drop=True); df["part"] = part
    df["split"] = np.where(np.arange(len(df)) < n_dev, "DEV", "CONFIRM"); return df
VAL = pd.concat([sample_wells("b12", 60, 30), sample_wells("b11", 30, 15)], ignore_index=True)
VAL["path"] = [f"{find('train_images_' + p)}/{i}.tif" for i, p in zip(VAL.id, VAL.part)]
VAL = VAL[VAL.id.isin(MAPS)].reset_index(drop=True)
print("wells with E11 map:", len(VAL), flush=True)
def load_map(wid):
    z = np.load(MAPS[wid]); p = z["prob"]; x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
    if p.shape == (h, w): return p
    full = np.zeros((h, w), np.uint8); full[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; return full
FINAL = dict(MIN_TRACK=1200, ACCEPT=12.0, DX_BASE=90.0)
_z = np.zeros((50, 50), np.uint8) + 200; _i = np.zeros((50, 50, 3), np.uint8); D.curves_from_prob(_z, _i, **FINAL)
TOL = 4.0; MIN_ASSIGN = 50

def dense(rows, H):                                                  # list of gt_rows dicts -> (n, H) float32 x per row, NaN = absent
    A = np.full((len(rows), H), np.nan, np.float32)
    for i, r in enumerate(rows):
        a, b = int(r["ymin"]), int(r["ymin"]) + len(r["x"]); s, e = max(a, 0), min(b, H)
        if e > s: A[i, s:e] = r["x"][s - a:e - a]
    return A

def runs(state, codes):                                               # run lengths of each state code over a 1-D int array
    out = {c: [] for c in codes}
    if len(state) == 0: return out
    b = np.flatnonzero(np.diff(state)) + 1; st = np.r_[0, b]; en = np.r_[b, len(state)]
    for s, e in zip(st, en): out[int(state[s])].append(int(e - s))
    return out

def job(k):
    r = VAL.iloc[k]
    try:
        with Image.open(r.path) as im: mode = im.mode; img = np.asarray(im.convert("RGB"))
        H = img.shape[0]
        cv = D.curves_from_prob(load_map(r.id), img, **FINAL)
        Gx = dense(C.gt_rows(json.loads(r.curves)), H); Px = dense(C.gt_rows(cv), H) if cv else np.full((0, H), np.nan, np.float32)
        anyP = np.zeros((len(Gx), H), bool)                           # others coverage: GT row has SOME chain within 4 px
        for j in range(len(Px)): anyP |= np.abs(Px[j][None] - Gx) <= TOL
        rec = dict(id=r.id, mode=mode, split=r.split, n_gt=len(Gx), n_chain=len(Px))
        dx_hist = np.zeros(9, np.int64); RL = {c: [] for c in range(4)}; cover_runs = []; missed = []; per_curve = []
        for i in range(len(Gx)):
            ys = np.flatnonzero(~np.isnan(Gx[i]))
            if len(ys) == 0: continue
            g = Gx[i, ys]
            if len(Px):
                hits = (np.abs(Px[:, ys] - g[None]) <= TOL).sum(1); a = int(hits.argmax()); nh = int(hits[a])
            else: nh = 0
            cov = anyP[i, ys]; cover_runs += [(0, l) for l in runs(cov.astype(np.int64), (0, 1))[0]]
            if nh < MIN_ASSIGN: missed.append(len(ys)); per_curve.append((len(ys), 0, 0, 0, len(ys), 1)); continue
            xa = Px[a, ys]; d = xa - g
            st = np.full(len(ys), 3, np.int64)                        # 0 on, 1 swap, 2 off, 3 gap
            pres = ~np.isnan(xa); on = pres & (np.abs(d) <= TOL); st[on] = 0
            oth = np.delete(Gx[:, ys], i, 0)
            near_o = (np.abs(oth - xa[None]) <= TOL).any(0) if len(oth) else np.zeros(len(ys), bool)
            st[pres & ~on & near_o] = 1; st[pres & ~on & ~near_o] = 2
            dx_hist += np.bincount(np.clip(np.rint(d[on]).astype(np.int64) + 4, 0, 8), minlength=9)
            for c, L in runs(st, range(4)).items(): RL[c] += L
            per_curve.append((len(ys), int((st == 0).sum()), int((st == 1).sum()), int((st == 2).sum()), int((st == 3).sum()), 0))
        pc = np.array(per_curve) if per_curve else np.zeros((0, 6))
        rec.update(rows=int(pc[:, 0].sum()), on=int(pc[:, 1].sum()), swap=int(pc[:, 2].sum()), off=int(pc[:, 3].sum()), gap=int(pc[:, 4].sum()),
                   missed_curves=int(pc[:, 5].sum()), missed_rows=int(sum(missed)), others_cov=float(anyP[~np.isnan(Gx)].mean()) if len(Gx) else np.nan)
        return k, rec, dx_hist, RL, [l for _, l in cover_runs], ""
    except Exception as e:
        import traceback; return k, None, None, None, None, "FAILED " + repr(e)[:200] + traceback.format_exc()[-600:]

# %%
RECS, DX, RLS, CR, NOTES = [], np.zeros(9, np.int64), [], [], []
order = sorted(range(len(VAL)), key=lambda k: -os.path.getsize(VAL.path.iloc[k]))
with Pool(4, maxtasksperchild=4) as pool:
    for n, (k, rec, dh, RL, cr, note) in enumerate(pool.imap_unordered(job, order)):
        if rec is None: NOTES.append((VAL.id.iloc[k], note)); print("  ", VAL.id.iloc[k], note, flush=True); continue
        RECS.append(rec); DX += dh
        for c, L in RL.items(): RLS += [dict(id=rec["id"], mode=rec["mode"], state=["on", "swap", "off", "gap"][c], len=l) for l in L]
        CR += [dict(id=rec["id"], mode=rec["mode"], len=l) for l in cr]
        print(f"  {n + 1}/{len(VAL)} {rec['id']} {rec['mode']} gt {rec['n_gt']} chains {rec['n_chain']} | on {rec['on'] / max(1, rec['rows']):.3f} "
              f"swap {rec['swap'] / max(1, rec['rows']):.3f} off {rec['off'] / max(1, rec['rows']):.3f} gap {rec['gap'] / max(1, rec['rows']):.3f} "
              f"| missed curves {rec['missed_curves']} | others cov {rec['others_cov']:.3f} | {(time.time() - T0) / 60:.0f} min", flush=True)
R = pd.DataFrame(RECS); RL = pd.DataFrame(RLS); CRd = pd.DataFrame(CR)
R.to_csv(f"{OUT}/per_well.csv", index=False); RL.to_csv(f"{OUT}/runs.csv", index=False); CRd.to_csv(f"{OUT}/others_gap_runs.csv", index=False)

# %%
def summ(df, tag):
    t = df[["rows", "on", "swap", "off", "gap", "missed_rows"]].sum()
    print(f"[{tag}] wells {len(df)} | row share on {t.on / t.rows:.3f} swap {t.swap / t.rows:.3f} off {t.off / t.rows:.3f} gap {t.gap / t.rows:.3f} "
          f"(missed-curve rows {t.missed_rows / t.rows:.3f}) | curves missed {df.missed_curves.sum()} of {df.n_gt.sum()} | others cov {df.others_cov.mean():.3f}")
summ(R, "all")
for m, d in R.groupby("mode"): summ(d, f"mode {m}")
print("dx of 'on' rows (-4..4):", dict(zip(range(-4, 5), (DX / DX.sum()).round(4).tolist())))
q = [10, 25, 50, 75, 90, 99]
for s, d in RL.groupby("state"): print(f"run length {s}: n {len(d)} pct{q} {np.percentile(d.len, q).astype(int).tolist()} | rows-weighted median {int(np.median(np.repeat(d.len.values, d.len.values)))}")
if len(CRd): print(f"others gap runs: n {len(CRd)} pct{q} {np.percentile(CRd.len, q).astype(int).tolist()}")
json.dump(dict(dx=DX.tolist(), notes=NOTES), open(f"{OUT}/summary.json", "w"))
print("failures:", len(NOTES), f"| total {(time.time() - T0) / 60:.1f} min", flush=True)
