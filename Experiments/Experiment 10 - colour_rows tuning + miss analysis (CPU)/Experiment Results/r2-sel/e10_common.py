"""E10 shared helpers (round 2). Every function is copied from an earlier kernel, cited per function; the only new pieces are
train_predict_sub (LightGBM in a child process, E9 e9_test_src.py fix v2 generalised), cap() (per-job SIGALRM, E9 test fix v2)
and clip_rows() (window composition for the selector)."""
import os, sys, json, glob, pickle, signal, subprocess, time
import numpy as np, pandas as pd, cv2

ROOT = os.environ.get("ROGII_INPUT", "/kaggle/input")
OUT = os.environ.get("E10_OUT", "/kaggle/working"); os.makedirs(OUT, exist_ok=True)


def find(name):                                                     # every E-kernel
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)


sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
GT = pd.concat([pd.read_csv(find(f"train_curves_{p}.csv"), dtype={"id": str}) for p in ("b11", "b12")]).set_index("id")
MAPS = {}
for dirpath, dirnames, filenames in os.walk(ROOT):                  # E7 kernel output .../val_prob/<id>.npz
    if dirpath.replace("\\", "/").endswith("val_prob"):
        for f in filenames:
            if f.endswith(".npz"): MAPS[f[:-4]] = os.path.join(dirpath, f)
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=0, num_threads=os.cpu_count() or 1)   # crows_filter.py L81-84 (via E9)


def load_pickles(tag):
    """cand/<id>.pkl of the kernels whose mount path contains `tag` (e.g. 'e10-sweep1', 'e9-cand'); several shards merged per well"""
    C = {}
    for f in sorted(glob.glob(f"{ROOT}/**/cand/*.pkl", recursive=True)):
        if tag not in f.replace("\\", "/"): continue
        d = pickle.load(open(f, "rb"))
        if d["id"] in C: C[d["id"]]["sets"].update(d["sets"])
        else: C[d["id"]] = d
    return C


def img_path(wid, part): return f"{find('train_images_' + part)}/{wid}.tif"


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


def labels(c, lab):                                                 # work/crows_filter.py build() L33-44 (via E9), unchanged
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


def windows(gt_cell, pred_cell, zone_cell):                         # E8 ceil_src.py / E9 / E10 fit (native path first)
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


def gt_windows(wid):
    """ya of the windows that hold an annotated curve, in the order windows() returns them (same loop, GT only)"""
    zone = np.asarray(metric._parse_zone(GT.at[wid, "zone"]), float)
    G_all = metric._Parts(metric._parse_curves(GT.at[wid, "curves"], ValueError, "solution")); out = []; ch = metric.WINDOW
    for ya in np.arange(np.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if G: out.append((float(ya), len(G)))
    return out


def top300(curves):                                                 # E10 fit (as E9 score_one)
    return sorted(range(len(curves)), key=lambda k: -sum(q is not None for q in curves[k]))[:metric.MAX_CURVES]


def score_one(job):
    """(wid, curves) -> (wid, per-window array (n_win, 4) or None)"""
    wid, curves = job
    curves = [curves[k] for k in top300(curves)]
    js = json.dumps(curves, separators=(",", ":")); metric._parse_curves(js, metric.ParticipantVisibleError, wid)
    w = windows(GT.at[wid, "curves"], js, GT.at[wid, "zone"])
    return wid, (np.array(w, float) if len(w) else None)


def train_predict_sub(X, y, Xs, params=None, rounds=300, objective=None):
    """LightGBM trained in a CHILD process (lesson b: the parent never runs LightGBM, so forking Pools stays safe);
    returns the predictions for every matrix of Xs"""
    p = dict(params or PARAMS)
    if objective: p["objective"] = objective
    f = f"{OUT}/_tr_{os.getpid()}_{time.time_ns()}.npz"
    np.savez(f, X=X, y=y, **{f"P{k}": a for k, a in enumerate(Xs)})
    code = ("import json, sys, numpy as np, lightgbm as lgb; d = np.load(sys.argv[1]); p = json.loads(sys.argv[2]); "
            "b = lgb.train(p, lgb.Dataset(d['X'], d['y']), int(sys.argv[3])); "
            "np.savez(sys.argv[1] + '.out.npz', **{k: (b.predict(d[k]) if len(d[k]) else np.zeros(0)) for k in d.files if k.startswith('P')}); "
            "imp = sorted(zip(b.feature_importance('gain').tolist(), range(d['X'].shape[1])), reverse=True); json.dump(imp, open(sys.argv[1] + '.imp', 'w'))")
    subprocess.run([sys.executable, "-c", code, f, json.dumps(p), str(rounds)], check=True, timeout=900)
    with np.load(f + ".out.npz") as o: res = [o[f"P{k}"] for k in range(len(Xs))]
    imp = json.load(open(f + ".imp"))
    for g in (f, f + ".out.npz", f + ".imp"): os.remove(g)
    return res, imp


def save_model_sub(X, y, path, params=None, rounds=300):           # E9 e9_test_src.py fix v2
    f = f"{OUT}/_trm.npz"; np.savez(f, X=X, y=y)
    subprocess.run([sys.executable, "-c", "import json, sys, numpy as np, lightgbm as lgb; d = np.load(sys.argv[1]); "
                    "lgb.train(json.loads(sys.argv[2]), lgb.Dataset(d['X'], d['y']), int(sys.argv[4])).save_model(sys.argv[3])",
                    f, json.dumps(params or PARAMS), path, str(rounds)], check=True)
    os.remove(f)


class Timeout(Exception): pass
def _alarm(*a): raise Timeout()
HAS_ALARM = hasattr(signal, "SIGALRM")
class cap:
    """per-job time cap (E9 test fix v2); inactive on Windows (local test)"""
    def __init__(self, sec): self.sec = int(sec)
    def __enter__(self):
        if HAS_ALARM: signal.signal(signal.SIGALRM, _alarm); signal.alarm(self.sec)
    def __exit__(self, *a):
        if HAS_ALARM: signal.alarm(0)


class Local:                                                        # local test on Windows (no fork)
    """runs jobs in-process; like a forked Pool, it fails if the job function did not exist when the pool was made"""
    def __init__(self, names=None): self.names = names
    def _chk(self, f):
        if self.names is not None and getattr(f, "__module__", None) in ("__main__", None, "builtins") and f.__name__ not in self.names:
            raise RuntimeError(f"{f.__name__} defined after the pool was forked: real workers would not have it")
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def imap_unordered(self, f, it, chunksize=1): self._chk(f); return map(f, it)
    def imap(self, f, it, chunksize=1): self._chk(f); return map(f, it)
    def map(self, f, it, chunksize=1): self._chk(f); return list(map(f, it))
    def terminate(self): pass


def make_pool(n=None, mtpc=None):
    from multiprocessing import Pool
    if os.environ.get("E10_LOCAL"):
        return Local(set(sys._getframe(1).f_globals))
    return Pool(n or os.cpu_count() or 1, maxtasksperchild=mtpc)


def clip_rows(curves, y0, y1):
    """the parts of the curves inside rows [y0, y1), with the boundary points interpolated (window composition)"""
    out = []
    for c in curves:
        parts, cur = [], []
        for q in list(c) + [None]:
            if q is None:
                if cur: parts.append(cur)
                cur = []
            else: cur.append(q)
        new = []
        for P in parts:
            seg = []
            for a, b in zip(P[:-1], P[1:]):
                (xa, ya), (xb, yb) = a, b
                if ya == yb:
                    if y0 <= ya < y1: piece = [(xa, ya), (xb, yb)]
                    else: piece = None
                else:
                    t0 = (y0 - ya) / (yb - ya); t1 = (y1 - 1e-6 - ya) / (yb - ya)
                    lo, hi = max(0.0, min(t0, t1)), min(1.0, max(t0, t1))
                    piece = None if lo > hi else [(xa + lo * (xb - xa), ya + lo * (yb - ya)), (xa + hi * (xb - xa), ya + hi * (yb - ya))]
                if piece is None:
                    if len(seg) > 1: new.append(seg)
                    seg = []
                else:
                    if seg and abs(seg[-1][0] - piece[0][0]) < 1e-6 and abs(seg[-1][1] - piece[0][1]) < 1e-6: seg.append(piece[1])
                    else:
                        if len(seg) > 1: new.append(seg)
                        seg = list(piece)
            if len(seg) > 1: new.append(seg)
        cc = []
        for s in new:
            s = [[round(float(x), 2), round(float(y), 2)] for x, y in s]
            if cc: cc.append(None)
            cc += s
        if sum(v is not None for v in cc) >= 2: out.append(cc)
    return out


def summarize(PW, by=("cfg", "kind", "keep")):
    """all / DEV / CONFIRM / b11 / b12 / missed / spurious per group (E10 fit summarize)"""
    PW = PW.assign(keep=PW.keep.fillna(-1)) if "keep" in PW else PW
    by = list(by)
    RES = PW.groupby(by).agg(all=("score", "mean"), missed=("missed", "mean"), spurious=("spurious", "mean"), n=("score", "size"))
    for col, val, nm in (("split", "DEV", "dev"), ("split", "CONFIRM", "conf"), ("part", "b11", "b11"), ("part", "b12", "b12")):
        RES = RES.join(PW[PW[col] == val].groupby(by).score.mean().rename(nm))
    if "mode" in PW:
        for m in sorted(PW["mode"].dropna().unique()):
            RES = RES.join(PW[PW["mode"] == m].groupby(by).score.mean().rename(f"mode_{m}"))
    return RES.reset_index()


def log_jsonl(name, rec):
    with open(f"{OUT}/{name}", "a") as f: f.write(json.dumps(rec, default=float) + "\n")
