# %% [markdown]
# # Experiment 3: E3 decoder vs host linking (CPU, E1 epoch-43 weights)
# Probability maps for 30 b12 + 20 b11 wells (the first wells of the E2 sampling), then the host post-processing with the
# E2-tuned numbers (THRESHOLD 0.35, DX_BASE 60) vs the E3 decoder (`e3_decoder.py`, written by the first cell) with a few
# variants. Every configuration is scored with the official metric (+ pairs / missed / spurious) into `/kaggle/working/eval.csv`.

# %%
import os, sys, json, time, pickle
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("NUMBA_CACHE_DIR", "/kaggle/temp/numba" if os.path.isdir("/kaggle") else "nb_cache")
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from multiprocessing import Pool
Image.MAX_IMAGE_PIXELS = None
T_START = time.time()
SEED = 0; PROCS = min(4, os.cpu_count() or 1)
N_B12, N_B11 = int(os.environ.get("N_B12", 30)), int(os.environ.get("N_B11", 20))
WORK = "/kaggle/temp/e3" if os.path.isdir("/kaggle") else "e3_tmp"; os.makedirs(WORK, exist_ok=True)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
sys.path.insert(0, OUT); sys.path.insert(0, os.getcwd())
def find(name):
    for root in (os.environ.get("ROGII_INPUT", "/kaggle/input"),):
        for dirpath, dirnames, filenames in os.walk(root):
            if name in dirnames or name in filenames: return os.path.join(dirpath, name)
            if dirpath[len(root):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
import e3_decoder as E3
WEIGHTS = find("unet_ep43.pt")
print("cpu cores:", os.cpu_count(), "| weights:", WEIGHTS, flush=True)

# %%
def sample_wells(part, n, n_e2):
    df = pd.read_csv(find(f"train_curves_{part}.csv"), dtype={"id": str})
    df = df.sample(min(n_e2, len(df)), random_state=SEED).reset_index(drop=True).head(n); df["Usage"] = "Public"; df["part"] = part
    return df
VAL = pd.concat([sample_wells("b12", N_B12, 60), sample_wells("b11", N_B11, 30)], ignore_index=True)
VAL["path"] = [f"{find('train_images_' + p)}/{i}.tif" for i, p in zip(VAL.id, VAL.part)]
print(VAL.part.value_counts().to_dict(), flush=True)

# %%
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
class UNet(nn.Module):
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
def predict(image, net):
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
print(f"probability maps done in {time.time() - t0:.0f} s", flush=True)
del net

# %%
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize
HOST = dict(THRESHOLD=0.35, MIN_LINK=20, GAP_MAX=1500, COL_MAX=110, DX_BASE=60, DX_SLOPE=0.06, ABOVE=15, W_GAP=0.05, W_COL=0.3, MIN_TRACK=100, MAX_CURVES=300)
#HOSTCODE

# %%
E3.curves_from_prob(np.zeros((50, 50), np.uint8) + 200, np.zeros((50, 50, 3), np.uint8))   # numba compile before the pool forks
def job(args):
    wid, path, method, P = args
    try:
        prob = np.load(f"{WORK}/prob_{wid}.npy"); img = np.asarray(Image.open(path).convert("RGB"))
        t = time.time()
        if method == "host":
            c = stage_b(stage_a(prob >= int(P["THRESHOLD"] * 255), img, P["MIN_LINK"]), P)
        else:
            c = E3.curves_from_prob(prob, img, **P)
        return wid, json.dumps(c, separators=(",", ":")), time.time() - t, prob.shape[0]
    except Exception as e:
        print("  failed:", wid, method, repr(e)[:200], flush=True); return wid, "[]", 0.0, 0
POOL = Pool(PROCS)
RESULTS = []
def evaluate(name, method, P):
    t = time.time()
    got = {w: r for w, *r in POOL.map(job, [(w, p, method, P) for w, p in zip(VAL.id, VAL.path)], chunksize=1)}
    sub = pd.DataFrame({"id": VAL.id, "curves": [got[w][0] for w in VAL.id]})
    det = metric.score_per_well(VAL[["id", "curves", "zone", "Usage"]], sub, "id", details=True)
    rows = [(w, p) + tuple(det[w]) for w, p in zip(VAL.id, VAL.part) if det[w] is not None]
    d = pd.DataFrame(rows, columns=["id", "part", "score", "pairs", "missed", "spurious"])
    dec = np.array([got[w][1] for w in VAL.id]); rows_ = np.array([got[w][2] for w in VAL.id])
    r = dict(name=name, method=method, score=d.score.mean(), b12=d[d.part == "b12"].score.mean(), b11=d[d.part == "b11"].score.mean(),
             pairs=d.pairs.mean(), missed=d.missed.mean(), spurious=d.spurious.mean(),
             sec_per_well=dec.mean(), sec_per_well_max=dec.max(), sec_per_100k_rows=1e5 * dec.sum() / max(1, rows_.sum()),
             params=json.dumps({k: v for k, v in P.items()}), wall=round(time.time() - t))
    RESULTS.append(r); pd.DataFrame(RESULTS).to_csv(f"{OUT}/eval.csv", index=False)
    d.to_csv(f"{OUT}/per_well_{name.replace(' ', '_').replace('=', '-')}.csv", index=False)
    print(f"{name:28s} all {r['score']:.4f} | b12 {r['b12']:.4f} | b11 {r['b11']:.4f} | pairs {r['pairs']:.2f} missed {r['missed']:.2f} "
          f"spurious {r['spurious']:.2f} | decode {r['sec_per_well']:.2f} s/well (max {r['sec_per_well_max']:.1f}) | {r['wall']} s", flush=True)
    return r["score"]

# %%
evaluate("host E2-tuned", "host", HOST)
evaluate("e3 default", "e3", {})
VARIANTS = [dict(THRESHOLD=0.25), dict(THRESHOLD=0.5), dict(ACCEPT=3.0), dict(ACCEPT=8.0), dict(MIN_TRACK=50), dict(MIN_TRACK=200),
            dict(MIN_TRACK=400), dict(DX_BASE=15.0), dict(FILL_MAX=0), dict(W_COL=0.0), dict(MIN_SEG=15)]
for v in VARIANTS:
    evaluate("e3 " + ",".join(f"{k}={x}" for k, x in v.items()), "e3", v)
R = pd.DataFrame(RESULTS).sort_values("score", ascending=False)
best = json.loads(R[R.method == "e3"].iloc[0].params)
# one combined run: the best value of each improving variant together
base = R[R.name == "e3 default"].score.iloc[0]; combo = {}
for v in VARIANTS:
    n = "e3 " + ",".join(f"{k}={x}" for k, x in v.items())
    if R[R.name == n].score.iloc[0] > base + 0.002:
        for k, x in v.items():
            if k not in combo or R[R.name == n].score.iloc[0] > combo[k][1]: combo[k] = (x, R[R.name == n].score.iloc[0])
if len(combo) > 1: evaluate("e3 combo", "e3", {k: x for k, (x, _) in combo.items()})
R = pd.DataFrame(RESULTS).sort_values("score", ascending=False)
print(R[["name", "score", "b12", "b11", "pairs", "missed", "spurious", "sec_per_well", "sec_per_100k_rows"]].to_string(index=False))
print(f"total {(time.time() - T_START) / 3600:.2f} h")
