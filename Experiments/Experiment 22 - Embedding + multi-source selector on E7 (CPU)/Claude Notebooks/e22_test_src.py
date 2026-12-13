# %% [markdown]
# # Experiment 22 test: FIN + CR / CRR / CRE with filter B, one window selector per source, 5 policies (CPU), shard SHARD_K of SHARD_N
# Port of e10_seltest_src.py (E10, LB 0.7221). Per test well, on the E7 test map:
#   CR  = colour_rows c5 (E9-B); CRR = CR + prob ridge (E14); CRE = CR + E15 instance embedding (emb_w 40, veto 1.0, r 2, E15/E22)
#   each with filter B retrained on all 90 val wells of that set (keep 0.15); FIN = E7 submission curves.
#   selector_s = E10 window regressor of S_FIN - S_s, retrained on all val windows of source s
#   (rogii2-e14-sel-cr = CR, rogii2-e14-sel = CRR, rogii2-e22-sel-cre = CRE).
# Policies (one shard file each):
#   E10   FIN where pred_CR > 0.05, else CR                      (E10 reproduction, LB 0.7221)
#   K3    best of {CR, CRR} by lowest pred; FIN if that pred > 0 (E16 step 3, local +0.006 vs E10)
#   CRE   FIN where pred_CRE > 0.05, else CRE
#   K3E   best of {CRE, CRR}, FIN if pred > 0
#   K4    best of {CR, CRR, CRE}, FIN if pred > 0
#   CRE0  FIN where pred_CRE > 0, else CRE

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
CR_THR = int(round(0.4 * 255)); CR_KW = dict(merge_px=10, merge_px_far=5); EMB_KW = dict(emb_w=40, emb_veto=1.0, emb_r=2)
SETS = ("CR", "CRR", "CRE")
POL = {"E10": (("CR",), MARGIN), "K3": (("CR", "CRR"), 0.0), "CRE": (("CRE",), MARGIN), "K3E": (("CRE", "CRR"), 0.0), "K4": (("CR", "CRR", "CRE"), 0.0), "CRE0": (("CRE",), 0.0)}
def parts(p): return p.replace(chr(92), "/").split("/")
TMAPS, EMBT = {}, {}
for dirpath, dirnames, filenames in os.walk(ROOT):
    d = dirpath.replace(chr(92), "/")
    if d.endswith("test_prob") and "e7-full" in d:                  # E7 test maps only (rogii2-e12-full also has test_prob)
        for f in filenames:
            if f.endswith(".npz"): TMAPS[f[:-4]] = os.path.join(dirpath, f)
    if d.endswith("emb/test"):                                       # E15 test embeddings (rogii2-e12-full)
        for f in filenames:
            if f.endswith(".npz"): EMBT[f[:-4]] = os.path.join(dirpath, f)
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
print("shard", SHARD_K, "of", SHARD_N, "| wells", len(IDS), "| E7 maps", sum(w in TMAPS for w in IDS), "| E15 emb", sum(w in EMBT for w in IDS),
      "| images", sum(w in IMG for w in IDS), "| FIN", sum(w in FINSUB.index for w in IDS), flush=True)

# %%  filter B per set and one selector per set, trained in child processes (the parent never runs LightGBM before the fork)
for s_ in SETS:
    Xs, ys = [], []
    tag = "e22-cand" if s_ == "CRE" else "e14-cand"
    for f in sorted(glob.glob(f"{ROOT}/**/cand/*.pkl", recursive=True)):
        if tag not in f.replace(chr(92), "/"): continue
        st = pickle.load(open(f, "rb"))["sets"].get(s_)
        if st is not None and len(st["y"]): Xs.append(st["X"]); ys.append(st["y"])
    print(f"filter B {s_}: wells", len(Xs), "curves", sum(map(len, ys)), flush=True)
    assert len(Xs) >= 85, f"filter B {s_}: only {len(Xs)} wells"
    save_model_sub(np.concatenate(Xs), np.concatenate(ys), f"{OUT}/filter_B_{s_}.txt"); del Xs, ys
FCOLS = ["pos", "H", "W", "mode_c", "n_FIN", "n_CRB", "pts_FIN", "pts_CRB", "rows_FIN", "rows_CRB", "p_FIN", "p_CRB", "p10_FIN", "p10_CRB",
         "pb_mean", "pb_min", "agree_FIN", "agree_CRB", "dn", "drows"]
REG = dict(objective="regression", learning_rate=0.03, num_leaves=7, min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8,
           bagging_freq=1, verbose=-1, seed=0, num_threads=os.cpu_count() or 1)
SELK = {"CR": "rogii2-e14-sel-cr", "CRR": "rogii2-e14-sel", "CRE": "rogii2-e22-sel-cre"}
for s_ in SETS:
    _wf = [f for f in glob.glob(f"{ROOT}/**/windows.csv", recursive=True) if SELK[s_] in parts(f)]
    assert len(_wf) == 1, f"selector {s_}: {_wf}"
    WF = pd.read_csv(_wf[0]); WF = WF[WF.ok == 1]; WF["dS"] = WF.S_FIN - WF.S_CRB
    print(f"selector {s_}: {_wf[0]} windows", len(WF), "wells", WF.id.nunique(), flush=True)
    save_model_sub(WF[FCOLS].values.astype(float), WF.dS.values, f"{OUT}/selector_{s_}.txt", params=REG, rounds=200); del WF

# %%
import e5_decoder as E5
E5.curves_from_prob(np.zeros((50, 50), np.uint8) + 200, np.zeros((50, 50, 3), np.uint8))   # numba compile before fork (as E10)
MODE_C = {"RGB": 0, "RGBA": 0, "P": 1, "1": 2, "L": 3}

def dense(c, step=4.0):                                              # e10_sel_src.py, unchanged
    out = []
    for a, b in zip(c[:-1], c[1:]):
        if a is None or b is None: continue
        n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // step))
        t = np.arange(n)[:, None] / n; out.append(np.array(a) + t * (np.array(b) - np.array(a)))
    pts = [q for q in c if q is not None][-1:]
    return np.concatenate(out + [np.array(pts, float)]) if out else np.array(pts, float).reshape(-1, 2)

def win_feats(SRC, pk, pm3, H, W, mode):                             # e10_seltest_src.py, unchanged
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

def compose_multi(SRC, choice, H):
    """choice[k] = source of window k (rows k*WIN .. (k+1)*WIN); runs of equal source are clipped once (as e10 compose)"""
    out, k = [], 0
    while k < len(choice):
        j = k
        while j + 1 < len(choice) and choice[j + 1] == choice[k]: j += 1
        y0 = 0.0 if k == 0 else float(k * WIN); y1 = float(H + 1) if j == len(choice) - 1 else float((j + 1) * WIN)
        out += clip_rows(SRC[choice[k]], y0, y1); k = j + 1
    return out

def policy(preds, srcs, thr):
    P = np.stack([preds[s] for s in srcs], 1); b = P.argmin(1); pb = P[np.arange(len(P)), b]
    return ["FIN" if pb[i] > thr else srcs[b[i]] for i in range(len(P))]

def cell(curves, wid):
    js = json.dumps([curves[k] for k in top300(curves)], separators=(",", ":"))
    metric._parse_curves(js, metric.ParticipantVisibleError, f"id {wid}"); return js

_M = {}
def job(wid):
    t0 = time.time(); fin_js = FINSUB.get(wid, "[]"); out = {p: fin_js for p in POL}; note = ""; nfin = {}
    try:
        import lightgbm as lgb
        if not _M:
            for s_ in SETS: _M["B" + s_] = lgb.Booster(model_file=f"{OUT}/filter_B_{s_}.txt"); _M["S" + s_] = lgb.Booster(model_file=f"{OUT}/selector_{s_}.txt")
        z = np.load(TMAPS[wid]); prob = z["prob"]
        with Image.open(IMG[wid]) as im: mode = im.mode; rgb = np.asarray(im.convert("RGB"))
        if "shape" in z.files and prob.shape != tuple(int(a) for a in z["shape"]):
            x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
            full = np.zeros((h, w), np.uint8); full[y0:y0 + prob.shape[0], x0:x0 + prob.shape[1]] = prob; prob = full
        assert prob.shape == rgb.shape[:2], f"map {prob.shape} vs image {rgb.shape[:2]}"
        H, W = prob.shape; FIN = json.loads(fin_js); m = prob >= CR_THR
        emb = None
        if wid in EMBT:
            ze = np.load(EMBT[wid]); emb = (ze["y"], ze["x"], ze["e"].astype(np.float32) / 16)
        SRC = {"FIN": FIN}; PK = {}
        with cap(1500):
            for s_ in SETS:
                if s_ == "CR": c = colour_rows.colour_row_curves(m, rgb, **CR_KW); raw_cr = c
                elif s_ == "CRR": c = colour_rows.colour_row_curves(m, rgb, extra=colour_rows.ridge(prob, CR_THR), **CR_KW)
                else: c = colour_rows.colour_row_curves(m, rgb, emb=emb, **CR_KW, **EMB_KW) if emb is not None else raw_cr
                if c:
                    p = _M["B" + s_].predict(curve_feats.feats(c, prob, rgb)); SRC[s_] = [q for q, v in zip(c, p) if v >= KEEP]; PK[s_] = p[p >= KEEP]
                else: SRC[s_], PK[s_] = [], np.zeros(0)
        if emb is None: note = "no emb -> CRE = CR"
        pm3 = cv2.dilate(prob, np.ones((7, 7), np.uint8)); preds = {}
        with cap(900):
            for s_ in SETS:
                F = win_feats(dict(FIN=FIN, CRB=SRC[s_]), PK[s_], pm3, H, W, mode); preds[s_] = _M["S" + s_].predict(F[FCOLS].values.astype(float))
            for name, (srcs, thr) in POL.items():
                ch = policy(preds, srcs, thr); nfin[name] = sum(v == "FIN" for v in ch); out[name] = cell(compose_multi(SRC, ch, H), wid)
    except Timeout:
        note = "timeout -> FIN"; out = {p: fin_js for p in POL}
    except Exception as e:
        note = "FAILED " + repr(e)[:300]; out = {p: fin_js for p in POL}
    return wid, out, time.time() - t0, note, nfin

# %%
order = sorted([w for w in IDS if w in TMAPS and w in IMG], key=lambda w: -os.path.getsize(IMG[w]))     # big wells first
RES = {p: {} for p in POL}; LOG = []; t0 = time.time()
PART = open(f"{OUT}/partial.jsonl", "a")
pool = make_pool(4, 10)                                              # forked after job exists; the parent never ran LightGBM
for n, (wid, out, sec, note, nfin) in enumerate(pool.imap_unordered(job, order, chunksize=1)):
    for k in RES: RES[k][wid] = out[k]
    PART.write(json.dumps(dict(id=wid, sec=round(sec, 1), note=note, nfin=nfin)) + chr(10)); PART.flush()
    LOG.append(dict(id=wid, sec=sec, note=note, **{f"nfin_{k}": v for k, v in nfin.items()}))
    print(f"  {n + 1}/{len(order)} {wid} {sec:.0f}s fin_windows {nfin} {note} | {(time.time() - t0) / 60:.0f} min", flush=True)
    if BUDGET - (time.time() - T_START) < 1200: print("time guard: stopping", flush=True); pool.terminate(); break
pool.terminate()
for k in RES:
    pd.DataFrame({"id": IDS, "curves": [RES[k].get(w, FINSUB.get(w, "[]")) for w in IDS]}).to_csv(f"{OUT}/shard_{k}.csv", index=False)
L = pd.DataFrame(LOG); L.to_csv(f"{OUT}/test_log.csv", index=False)
print("done", len(L), "of", len(IDS), "| notes", int((L.note != "").sum()) if len(L) else 0, "| FAILED", int(L.note.str.startswith("FAILED").sum()) if len(L) else 0,
      "| missing map/img", len(IDS) - len(order), f"| mean {L.sec.mean() if len(L) else 0:.1f} s/well | total {(time.time() - T_START) / 3600:.2f} h", flush=True)
