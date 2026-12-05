# %% [markdown]
# # Experiment 13: test submission CRR_B from the E7 test maps (CPU), shard SHARD_K of SHARD_N
# Built from e9_test_src.py: colour_rows c5 + prob ridge (extra=colour_rows.ridge(prob, 102)), filter retrained on the 90 E13 val
# wells' CRR candidates (rogii2-e13-cand-k1..k3), keep 0.15. Output column set kept as in E9: shard_A1 (c5 filter), shard_B (retrained).
#
# colour_rows c5 (thr 0.4, merge_px 10 / merge_px_far 5) on E7 test_prob (kernel source rogii2-e7-full), then
#   A1: teammate c5 filter (filter_c5.txt, unchanged), keep 0.15
#   B : filter retrained on all 90 val wells (CRR candidates from rogii2-e13-cand-k1..k3, params of crows_filter.py L81-84), keep 0.15
# Output: shard_A1.csv, shard_B.csv (id, curves) for this shard's wells; merged locally into submission_*.csv.zip.

# %%
import os, sys, json, time, glob, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from PIL import Image
from multiprocessing import Pool
Image.MAX_IMAGE_PIXELS = None
SHARD_K, SHARD_N = SHARD_K_VALUE, SHARD_N_VALUE
T_START = time.time(); BUDGET = 11.5 * 3600
PROCS = min(4, os.cpu_count() or 1); KEEP = 0.15
OUT = os.environ.get("E13_OUT", "/kaggle/working"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.getcwd())
ROOT = os.environ.get("ROGII_INPUT", "/kaggle/input")
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
import colour_rows, curve_feats
import lightgbm as lgb
CR_KW = dict(merge_px=10, merge_px_far=5); CR_THR = int(round(0.4 * 255))
MAPS = {}
for dirpath, dirnames, filenames in os.walk(ROOT):
    if dirpath.replace("\\", "/").endswith("test_prob"):
        for f in filenames:
            if f.endswith(".npz"): MAPS[f[:-4]] = os.path.join(dirpath, f)
IMG = {}
for d in ("test_images_01", "test_images_02"):
    for f in os.listdir(find(d)):
        if f.endswith(".tif"): IMG[f[:-4]] = os.path.join(find(d), f)
SAMPLE = pd.read_csv(os.environ.get("E9_SAMPLE") or find("sample_submission.csv"), dtype={"id": str})
IDS = sorted(SAMPLE.id); IDS = [w for k, w in enumerate(IDS) if k % SHARD_N == SHARD_K]
print("shard", SHARD_K, "of", SHARD_N, "| wells", len(IDS), "| maps", sum(w in MAPS for w in IDS), "| images", sum(w in IMG for w in IDS), flush=True)

# %%  filter B: all 90 val wells' CR candidates, same params / rounds as the cross-fit (e9_fit_src.py)
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=0, num_threads=os.cpu_count() or 1)
Xs, ys = [], []
for f in sorted(glob.glob(f"{ROOT}/**/cand/*.pkl", recursive=True)):
    s = pickle.load(open(f, "rb"))["sets"]["CRR"]
    if len(s["y"]): Xs.append(s["X"]); ys.append(s["y"])
X, y = np.concatenate(Xs), np.concatenate(ys)
print("filter B: wells", len(Xs), "curves", len(y), f"positive {y.mean():.1%}", flush=True)
# [fix v2] train in a child process: LightGBM's OpenMP thread pool in this (parent) process deadlocks the forked workers
# (v1 hung with no well finished in 8 h). The parent never runs LightGBM itself.
np.savez(f"{OUT}/trainB.npz", X=X, y=y); del Xs, ys, X, y
import subprocess
subprocess.run([sys.executable, "-c", "import json, sys, numpy as np, lightgbm as lgb; d = np.load(sys.argv[1]); "
                "lgb.train(json.loads(sys.argv[2]), lgb.Dataset(d['X'], d['y']), 300).save_model(sys.argv[3])",
                f"{OUT}/trainB.npz", json.dumps(PARAMS), f"{OUT}/filter_B.txt"], check=True)
os.remove(f"{OUT}/trainB.npz")
FILTERS = {"A1": os.path.join(os.getcwd(), "filter_c5.txt"), "B": f"{OUT}/filter_B.txt"}

# %%
import signal, e5_decoder as E5
FINAL = dict(MIN_TRACK=1200, ACCEPT=12.0, DX_BASE=90.0)
CAP_CR, CAP_FIN = int(os.environ.get("E9_CAP_CR", 900)), 900       # [fix v2] per-well caps (cand kernels: median 57 s, max 662 s for all sets)
E5.curves_from_prob(np.zeros((50, 50), np.uint8) + 200, np.zeros((50, 50, 3), np.uint8))   # numba compile before fork
class _Timeout(Exception): pass
def _alarm(*a): raise _Timeout()
if not hasattr(signal, "SIGALRM"):                                  # Windows local test: no alarm (caps inactive)
    signal.SIGALRM = None; signal.signal = lambda *a: None; signal.alarm = lambda *a: None
_B = {}
def job(wid):
    t0 = time.time(); out = {"A1": "[]", "B": "[]"}
    try:
        if not _B: _B.update({k: lgb.Booster(model_file=f) for k, f in FILTERS.items()})
        z = np.load(MAPS[wid]); prob = z["prob"]
        rgb = np.asarray(Image.open(IMG[wid]).convert("RGB"))
        if "shape" in z.files and prob.shape != tuple(int(a) for a in z["shape"]):
            x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
            full = np.zeros((h, w), np.uint8); full[y0:y0 + prob.shape[0], x0:x0 + prob.shape[1]] = prob; prob = full
        assert prob.shape == rgb.shape[:2], f"map {prob.shape} vs image {rgb.shape[:2]}"
        note = ""
        signal.signal(signal.SIGALRM, _alarm); signal.alarm(CAP_CR)
        try:
            curves = colour_rows.colour_row_curves(prob >= CR_THR, rgb, extra=colour_rows.ridge(prob, CR_THR), **CR_KW)
            Xw = curve_feats.feats(curves, prob, rgb) if curves else None
            signal.alarm(0)
            if curves:
                for k, b in _B.items():
                    keep = [c for c, p in zip(curves, b.predict(Xw)) if p >= KEEP]
                    cell = json.dumps(keep[:300], separators=(",", ":"))
                    metric._parse_curves(cell, metric.ParticipantVisibleError, f"id {wid}")
                    out[k] = cell
        except _Timeout:                                            # fallback: our final decoder (E7 submission curves)
            note = f"CR timeout {CAP_CR}s -> FIN"; signal.alarm(CAP_FIN)
            try:
                cell = json.dumps(E5.curves_from_prob(prob, rgb, **FINAL), separators=(",", ":")); signal.alarm(0)
                metric._parse_curves(cell, metric.ParticipantVisibleError, f"id {wid}"); out = {"A1": cell, "B": cell}
            except _Timeout: note += " timeout -> []"
        finally:
            signal.alarm(0)
        return wid, out, time.time() - t0, note
    except Exception as e:
        return wid, out, time.time() - t0, "FAILED " + repr(e)[:300]

# %%
class _Local:
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def imap_unordered(self, f, it, chunksize=1): return map(f, it)
    def terminate(self): pass
order = sorted([w for w in IDS if w in MAPS and w in IMG], key=lambda w: -os.path.getsize(IMG[w]))     # big wells first
RES = {"A1": {}, "B": {}}; LOG = []; t0 = time.time()
PART = open(f"{OUT}/partial.jsonl", "a")                            # [fix v2] every finished well is written at once
with (_Local() if os.environ.get("E9_LOCAL") else Pool(PROCS, maxtasksperchild=10)) as pool:
    for n, (wid, out, sec, note) in enumerate(pool.imap_unordered(job, order, chunksize=1)):
        for k in RES: RES[k][wid] = out[k]
        PART.write(json.dumps(dict(id=wid, sec=round(sec, 1), note=note, **out)) + chr(10)); PART.flush()
        LOG.append(dict(id=wid, sec=sec, note=note, nA1=len(json.loads(out["A1"])), nB=len(json.loads(out["B"]))))
        if True: print(f"  {n + 1}/{len(order)} {wid} {sec:.0f}s {note} | {(time.time() - t0) / 60:.0f} min", flush=True)
        if BUDGET - (time.time() - T_START) < 1200: print("time guard: stopping", flush=True); pool.terminate(); break
for k in RES:
    pd.DataFrame({"id": IDS, "curves": [RES[k].get(w, "[]") for w in IDS]}).to_csv(f"{OUT}/shard_{k}.csv", index=False)
L = pd.DataFrame(LOG); L.to_csv(f"{OUT}/test_log.csv", index=False)
print("done", len(L), "of", len(IDS), "| failed", int((L.note != "").sum()) if len(L) else 0, "| missing map/img", len(IDS) - len(order),
      f"| mean {L.sec.mean() if len(L) else 0:.1f} s/well | total {(time.time() - T_START) / 3600:.2f} h", flush=True)
