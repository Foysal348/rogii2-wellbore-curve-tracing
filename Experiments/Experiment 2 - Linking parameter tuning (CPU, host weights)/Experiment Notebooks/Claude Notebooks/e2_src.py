# %% [markdown]
# # Experiment 2: linking parameter tuning (CPU only, host weights)
# The host baseline's post-processing (threshold -> skeleton -> chains -> greedy linking -> MIN_TRACK) is kept exactly; only its
# numbers are searched. The probability maps come from the host's own trained `unet.pt` (input: the host notebook's output),
# computed once on CPU for 60 b12 wells (the host's validation sample) + 30 b11 wells (many crossings), then cached.
# Post-processing is split in two stages so a sweep is cheap:
#   stage A (threshold-dependent): skeleton, chains, pieces, piece end points, piece colour
#   stage B (linking): GAP_MAX, DX_BASE + DX_SLOPE*gap, COL_MAX, ABOVE (how far above a piece end a next piece may start), MIN_TRACK
# With the host numbers, stage A+B is line-for-line the host `curves_from_mask` (checked below).
# Every configuration is scored with the official metric (+ pairs / missed / spurious) and appended to `/kaggle/working/sweep.csv`.

# %%
import os, sys, json, time, glob, pickle, zlib, itertools
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from multiprocessing import Pool
Image.MAX_IMAGE_PIXELS = None
T_START = time.time(); DEADLINE = T_START + 11 * 3600 + 40 * 60
def left(): return DEADLINE - time.time()
SEED = 0; PROCS = min(4, os.cpu_count() or 1)
N_B12, N_B11 = int(os.environ.get("N_B12", 60)), int(os.environ.get("N_B11", 30))
WORK = "/kaggle/temp/e2" if os.path.isdir("/kaggle") else "e2_tmp"; os.makedirs(WORK, exist_ok=True)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
def find(name):
    for root in (os.environ.get("ROGII_INPUT", "/kaggle/input"),):
        for dirpath, dirnames, filenames in os.walk(root):
            if name in dirnames or name in filenames: return os.path.join(dirpath, name)
            if dirpath[len(root):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
def _w():   # [E2] tune on the model we will submit: epoch 43 of the E1 full run, else the host unet.pt
    try: return find("unet_ep43.pt")
    except FileNotFoundError: return find("unet.pt")
WEIGHTS = _w()
print("cpu cores:", os.cpu_count(), "| weights:", WEIGHTS, flush=True)

# %% [markdown]
# ## 1. Validation wells: the host's 60 b12 wells + 30 b11 wells

# %%
def sample_wells(part, n):
    df = pd.read_csv(find(f"train_curves_{part}.csv"), dtype={"id": str})
    df = df.sample(min(n, len(df)), random_state=SEED).reset_index(drop=True); df["Usage"] = "Public"; df["part"] = part
    return df
VAL = pd.concat([sample_wells("b12", N_B12), sample_wells("b11", N_B11)], ignore_index=True)
VAL["path"] = [f"{find('train_images_' + p)}/{i}.tif" for i, p in zip(VAL.id, VAL.part)]
print(VAL.part.value_counts().to_dict(), flush=True)

# %% [markdown]
# ## 2. Probability maps from the host weights (CPU, float32), cached as uint8

# %%
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
class UNet(nn.Module):                                   # host architecture, unchanged
    def __init__(s, ch=(16, 32, 64, 128, 192)):
        super().__init__()
        s.enc = nn.ModuleList([block(3, ch[0])] + [block(ch[k], ch[k + 1]) for k in range(len(ch) - 1)])
        s.dec = nn.ModuleList([block(ch[k + 1] + ch[k], ch[k]) for k in range(len(ch) - 1)])
        s.out = nn.Conv2d(ch[0], 1, 1)
    def forward(s, x):
        x = (x - 0.5) / 0.5; f = []
        for k, e in enumerate(s.enc):
            x = e(x if k == 0 else F.max_pool2d(x, 2)); f.append(x)
        x = f[-1]
        for k in range(len(s.dec) - 1, -1, -1):
            x = F.interpolate(x, size=f[k].shape[-2:], mode="bilinear", align_corners=False)
            x = s.dec[k](torch.cat([x, f[k]], 1))
        return s.out(x)
TILE, OVERLAP = 1024, 32
@torch.no_grad()
def predict(image, net):                                 # host predict(), CPU float32
    H, W, _ = image.shape; out = np.zeros((H, W), np.uint8); side = TILE + 2 * OVERLAP
    tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]
    for b in range(0, len(tiles), 4):
        sel = tiles[b:b + 4]; batch = np.full((len(sel), side, side, 3), 255, np.uint8); origin = []
        for j, (y, x) in enumerate(sel):
            y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
            crop = image[y0:min(H, y + TILE + OVERLAP), x0:min(W, x + TILE + OVERLAP)]
            batch[j, :crop.shape[0], :crop.shape[1]] = crop; origin.append((y - y0, x - x0))
        t = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255
        p = (torch.sigmoid(net(t).float()) * 255).round().byte().numpy()[:, 0]
        for j, (y, x) in enumerate(sel):
            hh, ww = min(TILE, H - y), min(TILE, W - x); oy, ox = origin[j]
            out[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]
    return out
torch.set_num_threads(PROCS)
net = UNet(); net.load_state_dict(torch.load(WEIGHTS, map_location="cpu")); net.eval()
t0 = time.time()
for k, (wid, path) in enumerate(zip(VAL.id, VAL.path)):
    fp = f"{WORK}/prob_{wid}.npy"
    if os.path.exists(fp): continue
    np.save(fp, predict(np.asarray(Image.open(path).convert("RGB")), net))
    print(f"  prob {k + 1}/{len(VAL)} {wid} {time.time() - t0:.0f} s", flush=True)
print(f"probability maps done in {time.time() - t0:.0f} s, {left() / 3600:.1f} h left", flush=True)
del net

# %% [markdown]
# ## 3. Host post-processing split into stage A (threshold) and stage B (linking); host numbers as defaults

# %%
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize
HOST = dict(THRESHOLD=0.15, MIN_LINK=20, GAP_MAX=1500, COL_MAX=110, DX_BASE=12, DX_SLOPE=0.06, ABOVE=15, W_GAP=0.05, W_COL=0.3, MIN_TRACK=100, MAX_CURVES=300)

def stage_a(mask, image, MIN_LINK):
    """host curves_from_mask up to the linking: pieces of every skeleton component, their end points and colour"""
    H, W = mask.shape; ys, xs = np.nonzero(skeletonize(mask))
    if len(ys) < MIN_LINK: return None
    key = ys.astype(np.int64) * W + xs; n = len(key); edges = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H); nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk); pos[pos >= n] = n - 1; hit = key[pos] == nk
        edges.append((np.flatnonzero(ok)[hit], pos[hit]))
    a = np.concatenate([e[0] for e in edges]); b = np.concatenate([e[1] for e in edges])
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    ncomp, comp = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
    nj = (deg[a] < 3) & (deg[b] < 3)
    _, chain = connected_components(coo_matrix((np.ones(nj.sum(), np.int8), (a[nj], b[nj])), shape=(n, n)), directed=False)
    order = np.argsort(chain, kind="stable"); groups = np.split(order, np.flatnonzero(np.diff(chain[order])) + 1)
    size = np.bincount(comp); parts = {}
    for g in groups:
        if len(g) < 3 or deg[g[0]] >= 3 or size[comp[g[0]]] < MIN_LINK: continue
        pts = approximate_polygon(np.column_stack([xs[g], ys[g]]).astype(float), 1.0)
        if len(pts) >= 2: parts.setdefault(int(comp[g[0]]), []).append(pts)
    comps = np.array(sorted(parts))
    if len(comps) == 0: return None
    o = np.argsort(comp, kind="stable"); sc = comp[o]; st = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]]); en = np.r_[st[1:], n] - 1
    first = dict(zip(sc[st].tolist(), o[st].tolist())); last = dict(zip(sc[st].tolist(), o[en].tolist()))
    fi = np.array([first[int(c)] for c in comps]); la = np.array([last[int(c)] for c in comps])
    colour = np.stack([np.bincount(comp, weights=image[ys, xs, k].astype(float), minlength=ncomp) / np.maximum(size, 1) for k in range(3)], 1)[comps]
    return dict(comps=comps, parts=parts, size=size, ty=ys[fi].astype(float), tx=xs[fi].astype(float),
                by=ys[la].astype(float), bx=xs[la].astype(float), colour=colour)

def stage_b(A, P):
    """host linking + MIN_TRACK with the numbers in P"""
    if A is None: return []
    comps, parts, size = A["comps"], A["parts"], A["size"]
    root = {int(c): int(c) for c in comps}
    def find_root(x):
        while root[x] != x: root[x] = root[root[x]]; x = root[x]
        return x
    if len(comps) > 1:
        ty, tx, by, bx, colour = A["ty"], A["tx"], A["by"], A["bx"], A["colour"]
        by_top = np.argsort(ty); tys = ty[by_top]; cand = []
        for i in range(len(comps)):
            js = by_top[np.searchsorted(tys, by[i] - P["ABOVE"]):np.searchsorted(tys, by[i] + P["GAP_MAX"], side="right")]; js = js[js != i]
            if len(js) == 0: continue
            gap = np.maximum(ty[js] - by[i], 0); dx = np.abs(tx[js] - bx[i]); cd = np.linalg.norm(colour[js] - colour[i], axis=1)
            m = (dx <= P["DX_BASE"] + P["DX_SLOPE"] * gap) & (cd <= P["COL_MAX"])
            cand += [(d + P["W_GAP"] * g_ + P["W_COL"] * c, i, int(j)) for j, g_, d, c in zip(js[m], gap[m], dx[m], cd[m])]
        cand.sort(); has_next, has_prev = set(), set()
        for _, i, j in cand:
            if i in has_next or j in has_prev: continue
            ri, rj = find_root(int(comps[i])), find_root(int(comps[j]))
            if ri == rj: continue
            root[ri] = rj; has_next.add(i); has_prev.add(j)
    tracks = {}
    for c in comps: tracks.setdefault(find_root(int(c)), []).append(int(c))
    items = sorted([(sum(int(size[c]) for c in v), v) for v in tracks.values() if sum(int(size[c]) for c in v) >= P["MIN_TRACK"]], key=lambda t: -t[0])
    out = []
    for _, v in items[:P["MAX_CURVES"]]:
        cur, first_part = [], True
        for c in v:
            for p in parts[c]:
                if not first_part: cur.append(None)
                first_part = False; cur += np.rint(p).astype(int).tolist()
        out.append(cur)
    return [p for c in out for p in safe_split(c)][:P["MAX_CURVES"]]

def safe_split(c, LIM=1_900_000):
    res, cur, L, prev = [], [], 0.0, None
    for q in c:
        if q is None:
            if cur and cur[-1] is not None: cur.append(None)
            prev = None; continue
        if prev is not None: L += ((q[0] - prev[0]) ** 2 + (q[1] - prev[1]) ** 2) ** 0.5
        if L > LIM and cur: res.append(cur); cur = []; L = 0.0
        cur.append(q); prev = q
    if cur: res.append(cur)
    out = []
    for r in res:
        while r and r[-1] is None: r.pop()
        if sum(q is not None for q in r) >= 2: out.append(r)
    return out

def a_path(wid, thr): return f"{WORK}/A_{int(round(thr * 1000))}_{wid}.pkl"
def job_a(args):
    wid, path, thr = args; fp = a_path(wid, thr)
    if not os.path.exists(fp):
        try:
            A = stage_a(np.load(f"{WORK}/prob_{wid}.npy") >= int(thr * 255), np.asarray(Image.open(path).convert("RGB")), HOST["MIN_LINK"])
        except Exception as e:
            print("  stage A failed:", wid, repr(e)[:100], flush=True); A = None
        with open(fp, "wb") as f: pickle.dump(A, f, protocol=4)
    return wid
def job_b(args):
    wid, thr, P = args
    try:
        with open(a_path(wid, thr), "rb") as f: A = pickle.load(f)
        return wid, json.dumps(stage_b(A, P), separators=(",", ":"))
    except Exception as e:
        print("  stage B failed:", wid, repr(e)[:100], flush=True); return wid, "[]"

if os.environ.get("E2_LOCAL"):                           # local test on Windows: run the jobs in-process
    class _P:
        def map(self, f, it, chunksize=1): return [f(x) for x in it]
    POOL = _P()
else:
    POOL = Pool(PROCS)
def ensure_a(thr):
    t = time.time(); POOL.map(job_a, [(w, p, thr) for w, p in zip(VAL.id, VAL.path)], chunksize=1)
    print(f"  stage A at threshold {thr}: {time.time() - t:.0f} s", flush=True)

# %% [markdown]
# ## 4. Scoring: official metric overall, per batch, and pairs / missed / spurious

# %%
SWEEP = f"{OUT}/sweep.csv"; RESULTS = []
def evaluate(name, P):
    t = time.time(); thr = P["THRESHOLD"]; ensure_a(thr)
    got = dict(POOL.map(job_b, [(w, thr, P) for w in VAL.id], chunksize=2))
    sub = pd.DataFrame({"id": VAL.id, "curves": [got[w] for w in VAL.id]})
    try:
        det = metric.score_per_well(VAL[["id", "curves", "zone", "Usage"]], sub, "id", details=True)
    except Exception as e:
        print(f"{name}: metric error {e}", flush=True); return None
    rows = [(w, p) + tuple(det[w]) for w, p in zip(VAL.id, VAL.part) if det[w] is not None]
    d = pd.DataFrame(rows, columns=["id", "part", "score", "pairs", "missed", "spurious"])
    r = dict(name=name, **{k: P[k] for k in HOST}, score=d.score.mean(), b12=d[d.part == "b12"].score.mean(), b11=d[d.part == "b11"].score.mean(),
             pairs=d.pairs.mean(), missed=d.missed.mean(), spurious=d.spurious.mean(), sec=round(time.time() - t))
    RESULTS.append(r); pd.DataFrame(RESULTS).to_csv(SWEEP, index=False)
    print(f"{name:34s} all {r['score']:.4f} | b12 {r['b12']:.4f} | b11 {r['b11']:.4f} | pairs {r['pairs']:.2f} missed {r['missed']:.2f} "
          f"spurious {r['spurious']:.2f} | {r['sec']} s | {left() / 3600:.1f} h left", flush=True)
    return r["score"]

# %% [markdown]
# ## 5. Check: stage A+B with the host numbers == the host's own curves_from_mask (copied verbatim) on 3 wells

# %%
# the host function, copied verbatim from asimandia/rogii-baseline-unet-2gpu-local (only renamed)
TILE_, OVERLAP_, THRESHOLD = 1024, 32, 0.15
MIN_LINK, MIN_TRACK, MAX_CURVES = 20, 100, 300
GAP_MAX, COL_MAX = 1500, 110
def host_original(mask, image):
    H, W = mask.shape; ys, xs = np.nonzero(skeletonize(mask))
    if len(ys) < MIN_LINK: return []
    key = ys.astype(np.int64) * W + xs; n = len(key); edges = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):                  # 8-neighbourhood of every skeleton pixel
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H); nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk); pos[pos >= n] = n - 1; hit = key[pos] == nk
        edges.append((np.flatnonzero(ok)[hit], pos[hit]))
    a = np.concatenate([e[0] for e in edges]); b = np.concatenate([e[1] for e in edges])
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    ncomp, comp = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
    nj = (deg[a] < 3) & (deg[b] < 3)                                   # edges that do not touch a junction -> chains
    _, chain = connected_components(coo_matrix((np.ones(nj.sum(), np.int8), (a[nj], b[nj])), shape=(n, n)), directed=False)
    order = np.argsort(chain, kind="stable"); groups = np.split(order, np.flatnonzero(np.diff(chain[order])) + 1)
    size = np.bincount(comp); parts = {}
    for g in groups:
        if len(g) < 3 or deg[g[0]] >= 3 or size[comp[g[0]]] < MIN_LINK: continue
        pts = approximate_polygon(np.column_stack([xs[g], ys[g]]).astype(float), 1.0)
        if len(pts) >= 2: parts.setdefault(int(comp[g[0]]), []).append(pts)
    comps = np.array(sorted(parts))
    if len(comps) == 0: return []
    root = {int(c): int(c) for c in comps}
    def find_root(x):
        while root[x] != x: root[x] = root[root[x]]; x = root[x]
        return x
    if len(comps) > 1:                                                 # link: the end of a piece -> the start of another one below
        o = np.argsort(comp, kind="stable"); sc = comp[o]; st = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]]); en = np.r_[st[1:], n] - 1
        first = dict(zip(sc[st].tolist(), o[st].tolist())); last = dict(zip(sc[st].tolist(), o[en].tolist()))
        fi = np.array([first[int(c)] for c in comps]); la = np.array([last[int(c)] for c in comps])
        ty, tx, by, bx = ys[fi].astype(float), xs[fi].astype(float), ys[la].astype(float), xs[la].astype(float)
        colour = np.stack([np.bincount(comp, weights=image[ys, xs, k].astype(float), minlength=ncomp) / np.maximum(size, 1) for k in range(3)], 1)[comps]
        by_top = np.argsort(ty); tys = ty[by_top]; cand = []
        for i in range(len(comps)):
            js = by_top[np.searchsorted(tys, by[i] - 15):np.searchsorted(tys, by[i] + GAP_MAX, side="right")]; js = js[js != i]
            if len(js) == 0: continue
            gap = np.maximum(ty[js] - by[i], 0); dx = np.abs(tx[js] - bx[i]); cd = np.linalg.norm(colour[js] - colour[i], axis=1)
            m = (dx <= 12 + 0.06 * gap) & (cd <= COL_MAX)
            cand += [(d + 0.05 * g_ + 0.3 * c, i, int(j)) for j, g_, d, c in zip(js[m], gap[m], dx[m], cd[m])]
        cand.sort(); has_next, has_prev = set(), set()
        for _, i, j in cand:                                           # cheapest links first, one successor and one predecessor each
            if i in has_next or j in has_prev: continue
            ri, rj = find_root(int(comps[i])), find_root(int(comps[j]))
            if ri == rj: continue
            root[ri] = rj; has_next.add(i); has_prev.add(j)
    tracks = {}
    for c in comps: tracks.setdefault(find_root(int(c)), []).append(int(c))
    items = sorted([(sum(int(size[c]) for c in v), v) for v in tracks.values() if sum(int(size[c]) for c in v) >= MIN_TRACK], key=lambda t: -t[0])
    out = []
    for _, v in items[:MAX_CURVES]:
        cur, first_part = [], True
        for c in v:
            for p in parts[c]:
                if not first_part: cur.append(None)
                first_part = False; cur += np.rint(p).astype(int).tolist()   # whole pixels keep the file small
        out.append(cur)
    return out

for wid, path in list(zip(VAL.id, VAL.path))[:3]:
    m = np.load(f"{WORK}/prob_{wid}.npy") >= int(0.15 * 255); im = np.asarray(Image.open(path).convert("RGB"))
    ref = [p for c in host_original(m, im) for p in safe_split(c)][:300]; mine = stage_b(stage_a(m, im, HOST["MIN_LINK"]), HOST)
    assert ref == mine, f"stage A+B differs from the host function on {wid}"
    print(f"  {wid}: stage A+B == host curves_from_mask ({len(mine)} curves)", flush=True)

# %% [markdown]
# ## 6. Sweep: host numbers, then one parameter at a time, then the best of each together

# %%
def P_(**kw): p = dict(HOST); p.update(kw); return p
base = evaluate("host", P_())
GRID = {
    "MIN_TRACK": [50, 25, 10],
    "GAP_MAX":   [3000, 6000, 20000],
    "DX_BASE":   [20, 35, 60],
    "DX_SLOPE":  [0.1, 0.2, 0.4],
    "COL_MAX":   [160, 250, 1000],
    "ABOVE":     [40, 100],
    "THRESHOLD": [0.08, 0.25, 0.35],
}
best = {}
for k, vals in GRID.items():
    sc = {HOST[k]: base}
    for v in vals:
        if left() < 1800: break
        s = evaluate(f"{k}={v}", P_(**{k: v}))
        if s is not None: sc[v] = s
    best[k] = max(sc, key=sc.get); print(f"-> best {k} = {best[k]} ({sc[best[k]]:.4f}, host {base:.4f})", flush=True)
combo = P_(**best)
if left() > 1800: evaluate("best of each together", combo)
# a second round around the combination (one step each way on the parameters that moved)
for k, vals in GRID.items():
    if best[k] == HOST[k] or left() < 1800: continue
    allv = sorted(set(vals + [HOST[k]])); i = allv.index(best[k])
    for v in {allv[max(0, i - 1)], allv[min(len(allv) - 1, i + 1)]} - {best[k]}:
        if left() < 1800: break
        evaluate(f"combo, {k}={v}", dict(combo, **{k: v}))

# %% [markdown]
# ## 7. Summary

# %%
R = pd.DataFrame(RESULTS).sort_values("score", ascending=False)
print(R.head(15).to_string(index=False))
top = R.iloc[0]
print("\nBEST:", {k: top[k] for k in HOST}, f"score {top.score:.4f} (host {base:.4f}, {top.score - base:+.4f})")
json.dump({k: (float(top[k]) if isinstance(top[k], (np.floating, float)) else int(top[k])) for k in HOST}, open(f"{OUT}/best_linking_params.json", "w"), indent=1)
print(f"total {(time.time() - T_START) / 3600:.2f} h")
