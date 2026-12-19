# E23: our CR, CRR (with the E22 filter-B probabilities) and FIN on the 1,000 test wells (CPU, shard E23_SHARD k/n). Same code and models as on dev32.
import os, sys, json, time, pickle, traceback, zipfile, io, csv, signal
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, multiprocessing as mp
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; ROOT, OUT, T0 = "/kaggle/input", "/kaggle/working", time.time(); sys.path.insert(0, OUT); IDX, IMG = {}, {}
for d, sub, fs in os.walk(ROOT):
    if os.path.basename(d).startswith("test_images"):
        IMG.update({f[:-4]: os.path.join(d, f) for f in fs if f.endswith(".tif")}); sub[:] = []; continue
    for f in fs: IDX.setdefault(f, []).append(os.path.join(d, f))
def find(f, part): q = [p for p in IDX.get(f, []) if part in p.replace(os.sep, "/")]; assert len(q) == 1, (f, part, q); return q[0]
import colour_rows, curve_feats
k, n = map(int, os.environ.get("E23_SHARD", "0/1").split("/")); ids = sorted(IMG)[k::n]; LIM = int(os.environ.get("E23_LIMIT", 0)) or None; ids = ids[:LIM]
CR_THR, CR_KW = int(round(0.4 * 255)), dict(merge_px=10, merge_px_far=5); BF = {q: find(f"filter_B_{q}.txt", "e22-test-k1") for q in ("CR", "CRR")}
csv.field_size_limit(2**31 - 1); FIN = {}
with zipfile.ZipFile(find("submission.csv.zip", "e7-full")) as z, z.open(z.namelist()[0]) as b, io.TextIOWrapper(b, encoding="utf-8", newline="") as t:
    for r in csv.DictReader(t):
        if r["id"] in set(ids): FIN[r["id"]] = r["curves"]
def load_map(w):
    z = np.load(find(w + ".npz", "e7-full/test_prob")); p = z["prob"]
    if "shape" in z.files and p.shape != tuple(int(a) for a in z["shape"]):
        x0, y0 = (int(a) for a in z["offset"]); h, w_ = (int(a) for a in z["shape"]); f = np.zeros((h, w_), np.uint8); f[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; p = f
    return p
class Timeout(Exception): pass
def _alarm(*a): raise Timeout()
os.makedirs(f"{OUT}/ours", exist_ok=True); _B = {}
def job(w):
    t = time.time(); note = ""
    try:
        import lightgbm as lgb
        if not _B: _B.update({q: lgb.Booster(model_file=f) for q, f in BF.items()})
        with Image.open(IMG[w]) as im: mode = im.mode; rgb = np.asarray(im.convert("RGB"))
        prob = load_map(w); assert prob.shape == rgb.shape[:2], (prob.shape, rgb.shape); H, W = prob.shape; S, P = {}, {}
        signal.signal(signal.SIGALRM, _alarm); signal.alarm(int(os.environ.get("E23_CAP", 1500)))
        try:
            m = prob >= CR_THR; S["CR"] = colour_rows.colour_row_curves(m, rgb, **CR_KW); S["CRR"] = colour_rows.colour_row_curves(m, rgb, extra=colour_rows.ridge(prob, CR_THR), **CR_KW)
            for q in ("CR", "CRR"): P[q] = _B[q].predict(curve_feats.feats(S[q], prob, rgb)) if S[q] else np.zeros(0)
        except Timeout: S, P, note = {}, {}, "timeout: CR and CRR left out"
        finally: signal.alarm(0)
        S["FIN"] = json.loads(FIN.get(w, "[]")); P["FIN"] = np.ones(len(S["FIN"]))
        pickle.dump(dict(id=w, H=H, W=W, mode=mode, curves=S, p=P), open(f"{OUT}/ours/{w}.pkl", "wb"), protocol=4); return dict(id=w, sec=round(time.time() - t, 1), note=note, **{q: len(v) for q, v in S.items()})
    except Exception: return dict(id=w, sec=round(time.time() - t, 1), note="FAILED " + traceback.format_exc()[-500:])
colour_rows.colour_row_curves(np.zeros((40, 40), bool), np.zeros((40, 40, 3), np.uint8), **CR_KW)   # numba compile before the fork
with mp.get_context("fork").Pool(4, maxtasksperchild=8) as Q:
    R = []
    for i, r in enumerate(Q.imap_unordered(job, sorted(ids, key=lambda w: -os.path.getsize(IMG[w]))), 1):
        R.append(r)
        if i % 20 == 0 or r["note"]: print(i, len(ids), r, f"| {(time.time() - T0) / 60:.1f} min", flush=True)
import pandas as pd; L = pd.DataFrame(R); L.to_csv(f"{OUT}/testcands_log.csv", index=False); print("wells", len(L), "| failed", int(L.note.str.startswith("FAILED").sum()), "| timeouts", int(L.note.str.startswith("timeout").sum()), f"| {(time.time() - T0) / 60:.1f} min")
