# %% [markdown]
# # Experiment 10 seltest: E9-B test submission + per-window selector (sel_win m 0.05), shard SHARD_K of SHARD_N (CPU)
# Per well: E9-B exactly as e9_test_src.py (colour_rows c5 on the E7 test map, filter B retrained on all 90 E9 val wells, keep 0.15);
# FIN = E7 submission curves (our E5 final decoder on the same maps). Selector = e10_sel_src.py window regressor of S_FIN - S_CRB,
# retrained on all 90 val wells' windows (rogii2-e10-sel windows.csv); FIN in the windows with pred > 0.05, CRB elsewhere.
# Window grid = metric grid (multiples of metric.WINDOW). Outputs shard_SEL.csv and shard_B.csv (E9-B reproduction check).

# %%
import os, sys, json, time, glob, pickle, zipfile, io
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, cv2
from PIL import Image
from scipy.spatial import cKDTree
Image.MAX_IMAGE_PIXELS = None
from e10_common import *
import colour_rows, curve_feats
SHARD_K, SHARD_N = SHARD_K_VALUE, SHARD_N_VALUE
T_START = time.time(); BUDGET = 11.5 * 3600; KEEP = 0.15; MARGIN = 0.05; WIN = metric.WINDOW
CR_THR = int(round(0.4 * 255)); CR_KW = dict(merge_px=10, merge_px_far=5)   # c5 (E9-B, e9_test_src.py L29)
TMAPS = {}
for dirpath, dirnames, filenames in os.walk(ROOT):
    if dirpath.replace("\\", "/").endswith("test_prob"):
        for f in filenames:
            if f.endswith(".npz"): TMAPS[f[:-4]] = os.path.join(dirpath, f)
IMG = {}
for d in ("test_images_01", "test_images_02"):
    for f in os.listdir(find(d)):
        if f.endswith(".tif"): IMG[f[:-4]] = os.path.join(find(d), f)
SAMPLE = pd.read_csv(find("sample_submission.csv"), dtype={"id": str})
IDS = sorted(SAMPLE.id); IDS = [w for k, w in enumerate(IDS) if k % SHARD_N == SHARD_K]
_sub = [f for f in glob.glob(f"{ROOT}/**/submission.csv*", recursive=True) if "e7-full" in f.replace(chr(92), "/")]
assert _sub, "E7 submission not found"; print("FIN source:", _sub[0], flush=True)
FINSUB = (pd.read_csv(_sub[0], dtype={"id": str}) if _sub[0].endswith(".csv") else
          pd.read_csv(io.BytesIO(zipfile.ZipFile(_sub[0]).read("submission.csv")), dtype={"id": str})).set_index("id").curves
print("shard", SHARD_K, "of", SHARD_N, "| wells", len(IDS), "| maps", sum(w in TMAPS for w in IDS), "| images", sum(w in IMG for w in IDS),
      "| FIN", sum(w in FINSUB.index for w in IDS), flush=True)

# %%  filter B (e9_test_src.py, unchanged recipe) and the window selector (e10_sel_src.py REG, 200 rounds), both trained in child processes
Xs, ys = [], []
for f in sorted(glob.glob(f"{ROOT}/**/cand/*.pkl", recursive=True)):
    if "e9-cand" not in f.replace(chr(92), "/"): continue
    s = pickle.load(open(f, "rb"))["sets"]["CR"]
    if len(s["y"]): Xs.append(s["X"]); ys.append(s["y"])
print("filter B: wells", len(Xs), "curves", sum(map(len, ys)), flush=True)
save_model_sub(np.concatenate(Xs), np.concatenate(ys), f"{OUT}/filter_B.txt"); del Xs, ys
FCOLS = ["pos", "H", "W", "mode_c", "n_FIN", "n_CRB", "pts_FIN", "pts_CRB", "rows_FIN", "rows_CRB", "p_FIN", "p_CRB", "p10_FIN", "p10_CRB",
         "pb_mean", "pb_min", "agree_FIN", "agree_CRB", "dn", "drows"]
REG = dict(objective="regression", learning_rate=0.03, num_leaves=7, min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8,
           bagging_freq=1, verbose=-1, seed=0, num_threads=os.cpu_count() or 1)
_wf = [f for f in glob.glob(f"{ROOT}/**/windows.csv", recursive=True) if "e10-sel" in f.replace(chr(92), "/")]
WF = pd.read_csv(_wf[0]); WF = WF[WF.ok == 1]; WF["dS"] = WF.S_FIN - WF.S_CRB
print("selector: windows", len(WF), "wells", WF.id.nunique(), flush=True)
save_model_sub(WF[FCOLS].values.astype(float), WF.dS.values, f"{OUT}/selector.txt", params=REG, rounds=200); del WF

# %%
import e5_decoder as E5
FINAL = dict(MIN_TRACK=1200, ACCEPT=12.0, DX_BASE=90.0)
E5.curves_from_prob(np.zeros((50, 50), np.uint8) + 200, np.zeros((50, 50, 3), np.uint8))   # numba compile before fork
MODE_C = {"RGB": 0, "RGBA": 0, "P": 1, "1": 2, "L": 3}

def dense(c, step=4.0):                                              # e10_sel_src.py, unchanged
    out = []
    for a, b in zip(c[:-1], c[1:]):
        if a is None or b is None: continue
        n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // step))
        t = np.arange(n)[:, None] / n; out.append(np.array(a) + t * (np.array(b) - np.array(a)))
    pts = [q for q in c if q is not None][-1:]
    return np.concatenate(out + [np.array(pts, float)]) if out else np.array(pts, float).reshape(-1, 2)

def win_feats(SRC, pk, pm3, H, W, mode):                             # e10_sel_src.py feat_job, minus the GT parts
    D = {k: [dense(c) for c in v] for k, v in SRC.items()}; rows = []
    for ya in np.arange(0, H, WIN, dtype=float):
        f = dict(ya=ya, pos=ya / H, H=H, W=W, mode_c=MODE_C.get(mode, 4)); pts = {}
        for k in ("FIN", "CRB"):
            sel = [d[(d[:, 1] >= ya) & (d[:, 1] < ya + WIN)] for d in D[k]]
            keep = [i for i, s in enumerate(sel) if len(s) >= 2]
            P = np.concatenate([sel[i] for i in keep]) if keep else np.zeros((0, 2)); pts[k] = P
            f[f"n_{k}"] = len(keep); f[f"pts_{k}"] = len(P); f[f"rows_{k}"] = sum(np.ptp(sel[i][:, 1]) for i in keep) / WIN
            if len(P):
                xi = np.clip(np.rint(P[:, 0]).astype(int), 0, W - 1); yi = np.clip(np.rint(P[:, 1]).astype(int), 0, H - 1)
                v = pm3[yi, xi] / 255.0; f[f"p_{k}"] = v.mean(); f[f"p10_{k}"] = np.percentile(v, 10)
            else: f[f"p_{k}"] = f[f"p10_{k}"] = np.nan
            if k == "CRB":
                pb = [pk[i] for i in keep]; f["pb_mean"] = np.mean(pb) if pb else np.nan; f["pb_min"] = np.min(pb) if pb else np.nan
        for a, b in (("FIN", "CRB"), ("CRB", "FIN")):
            if len(pts[a]) and len(pts[b]):
                dd, _ = cKDTree(pts[b]).query(pts[a], distance_upper_bound=4.0); f[f"agree_{a}"] = float(np.isfinite(dd).mean())
            else: f[f"agree_{a}"] = np.nan
        f["dn"] = f["n_FIN"] - f["n_CRB"]; f["drows"] = f["rows_FIN"] - f["rows_CRB"]; rows.append(f)
    return pd.DataFrame(rows)

def compose(SRC, fin_wins, H):                                       # e10_sel_src.py, unchanged
    if not fin_wins: return SRC["CRB"]
    out = []; edges = sorted(fin_wins)
    ys = sorted(set([0.0] + [y for y in edges] + [y + WIN for y in edges] + [float(H + 1)]))
    for y0, y1 in zip(ys[:-1], ys[1:]):
        out += clip_rows(SRC["FIN" if y0 in fin_wins else "CRB"], y0, y1)
    return out

def cell(curves, wid):
    js = json.dumps([curves[k] for k in top300(curves)], separators=(",", ":"))
    metric._parse_curves(js, metric.ParticipantVisibleError, f"id {wid}"); return js

_B = {}
def job(wid):
    t0 = time.time(); fin_js = FINSUB.get(wid, "[]"); out = {"SEL": fin_js, "B": fin_js}; note = ""; nfin = -1
    try:
        import lightgbm as lgb
        if not _B: _B.update(B=lgb.Booster(model_file=f"{OUT}/filter_B.txt"), S=lgb.Booster(model_file=f"{OUT}/selector.txt"))
        z = np.load(TMAPS[wid]); prob = z["prob"]
        with Image.open(IMG[wid]) as im: mode = im.mode; rgb = np.asarray(im.convert("RGB"))
        if "shape" in z.files and prob.shape != tuple(int(a) for a in z["shape"]):
            x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
            full = np.zeros((h, w), np.uint8); full[y0:y0 + prob.shape[0], x0:x0 + prob.shape[1]] = prob; prob = full
        assert prob.shape == rgb.shape[:2], f"map {prob.shape} vs image {rgb.shape[:2]}"
        H, W = prob.shape; FIN = json.loads(fin_js)
        with cap(900):
            curves = colour_rows.colour_row_curves(prob >= CR_THR, rgb, **CR_KW)
            Xw = curve_feats.feats(curves, prob, rgb) if curves else None
        if curves:
            p = _B["B"].predict(Xw); CRB = [c for c, q in zip(curves, p) if q >= KEEP]; PK = p[p >= KEEP]
        else: CRB, PK = [], np.zeros(0)
        out["B"] = json.dumps(CRB[:300], separators=(",", ":")); metric._parse_curves(out["B"], metric.ParticipantVisibleError, f"id {wid}")
        SRC = dict(FIN=FIN, CRB=CRB)
        with cap(600):
            F = win_feats(SRC, PK, cv2.dilate(prob, np.ones((7, 7), np.uint8)), H, W, mode)
            pred = _B["S"].predict(F[FCOLS].values.astype(float)); fw = set(float(v) for v in F.ya[pred > MARGIN]); nfin = len(fw)
            out["SEL"] = cell(compose(SRC, fw, H), wid)
    except Timeout:
        note = "timeout -> FIN"
    except Exception as e:
        note = "FAILED " + repr(e)[:300]
    return wid, out, time.time() - t0, note, nfin

# %%
order = sorted([w for w in IDS if w in TMAPS and w in IMG], key=lambda w: -os.path.getsize(IMG[w]))     # big wells first
RES = {"SEL": {}, "B": {}}; LOG = []; t0 = time.time()
PART = open(f"{OUT}/partial.jsonl", "a")
pool = make_pool(4, 10)                                              # forked after job exists; the parent never ran LightGBM
for n, (wid, out, sec, note, nfin) in enumerate(pool.imap_unordered(job, order, chunksize=1)):
    for k in RES: RES[k][wid] = out[k]
    PART.write(json.dumps(dict(id=wid, sec=round(sec, 1), note=note, nfin=nfin, **out)) + chr(10)); PART.flush()
    LOG.append(dict(id=wid, sec=sec, note=note, nfin=nfin)); print(f"  {n + 1}/{len(order)} {wid} {sec:.0f}s fin_windows {nfin} {note} | {(time.time() - t0) / 60:.0f} min", flush=True)
    if BUDGET - (time.time() - T_START) < 1200: print("time guard: stopping", flush=True); pool.terminate(); break
pool.terminate()
for k in RES:
    pd.DataFrame({"id": IDS, "curves": [RES[k].get(w, FINSUB.get(w, "[]")) for w in IDS]}).to_csv(f"{OUT}/shard_{k}.csv", index=False)
L = pd.DataFrame(LOG); L.to_csv(f"{OUT}/test_log.csv", index=False)
print("done", len(L), "of", len(IDS), "| notes", int((L.note != "").sum()) if len(L) else 0, "| missing map/img", len(IDS) - len(order),
      f"| wells with FIN windows {(L.nfin > 0).sum()} | mean {L.sec.mean() if len(L) else 0:.1f} s/well | total {(time.time() - T_START) / 3600:.2f} h", flush=True)
