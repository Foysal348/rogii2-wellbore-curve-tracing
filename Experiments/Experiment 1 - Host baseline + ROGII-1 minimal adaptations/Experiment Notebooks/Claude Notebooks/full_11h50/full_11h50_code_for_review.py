# ===== CELL 2 =====
import json, os, sys, time, zipfile, zlib
# [E1v2-budget] hard wall-clock budget: 11 h 50 min from the first cell
T_START = time.time(); DEADLINE = T_START + 11 * 3600 + 50 * 60
SEC_PER_TEST_WELL = 9.0          # smoke run: 10 test wells in 77 s on 2xT4 -> 7.7 s/well, with margin
TEST_RESERVE = 1000 * SEC_PER_TEST_WELL + 600 + 600   # test inference + 60 val wells (~9 min) + slack
ZIP_RESERVE = 600                # writing submission.csv.zip
def left(): return DEADLINE - time.time()
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

Image.MAX_IMAGE_PIXELS = None                       # the images are huge
SEED = 0
# settings (the defaults reproduce the baseline; smaller values give a quick smoke test)
TRAIN_WELLS, CROPS, POSITIVE = int(os.environ.get("TRAIN_WELLS", 500)), 64, 46   # [E1v1] 500 wells drawn evenly from b01-b11 (was: batch 1 only)
EPOCHS = int(os.environ.get("EPOCHS", 50))           # [E1v3] 50 epochs (~11.2 h total, from the v2 logs: ~600 s per epoch)
VAL_WELLS = int(os.environ.get("VAL_WELLS", 60))        # wells of batch 12 used for a local score
TEST_LIMIT = int(os.environ.get("TEST_LIMIT", 0))       # 0 = all test wells
PROCS = min(4, os.cpu_count() or 1)

def find(name):
    """Path of a file or folder of the competition input (Kaggle mounts it under /kaggle/input/...)."""
    for root in (os.environ.get("ROGII_INPUT", "/kaggle/input"),):
        for dirpath, dirnames, filenames in os.walk(root):
            if name in dirnames or name in filenames:
                return os.path.join(dirpath, name)
            if dirpath[len(root):].count(os.sep) > 2:
                dirnames[:] = []
    raise FileNotFoundError(name)

# ===== CELL 4 =====
INPUT = os.path.dirname(find("sample_submission.csv"))
print("input:", INPUT)
w = sorted(os.listdir(find("train_images_b01")))[0][:-4]
im = Image.open(f"{find('train_images_b01')}/{w}.tif"); mk = np.asarray(Image.open(f"{find('train_masks_b01')}/{w}.png"))
print(f"well {w}: image {im.size[0]} x {im.size[1]} px ({im.mode}), mask share of curve pixels {mk.mean():.3f}")
row = pd.read_csv(find("train_curves_b01.csv"), nrows=1).iloc[0]
print("curves:", len(json.loads(row["curves"])), "| first points of curve 0:", json.loads(row["curves"])[0][:3], "| zone:", row["zone"])

# ===== CELL 6 =====
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

TILE, OVERLAP, THRESHOLD = 1024, 32, 0.15
MIN_LINK, MIN_TRACK, MAX_CURVES = 20, 100, 300       # the metric accepts at most 300 curves per well
GAP_MAX, COL_MAX = 1500, 110                          # linking: largest gap (rows), largest colour distance

def curves_from_mask(mask, image):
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
    return [p for c in out for p in safe_split(c)][:MAX_CURVES]

def safe_split(c, LIM=1_900_000):
    """[E1v1] metric limits: one curve <= 2,000,000 px long and >= 2 points"""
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

# the crop sampler of step 3 also lives here, so that the workers know it
C = 256
# [E1v1] batch of every training well (the workers are forked after this line, so they see it)
PART_OF = {i: p for p in [f'b{k:02d}' for k in range(1, 12)] for i in (f[:-4] for f in os.listdir(find(f'train_images_{p}')) if f.endswith('.tif'))}
# [E1v3-zone] zone of every training well (labels are complete only inside the zone): read id+zone in parallel
def _zones_of(p):
    z = pd.read_csv(find(f"train_curves_{p}.csv"), usecols=["id", "zone"], dtype={"id": str})
    return {i: np.asarray(json.loads(s), float).reshape(-1, 4) for i, s in zip(z.id, z.zone)}
def _mode_of(path):
    with Image.open(path) as im: return im.mode
_t = time.time()
with Pool(PROCS) as _p:
    ZONE_OF = {k: v for d in _p.map(_zones_of, sorted(set(PART_OF.values()))) for k, v in d.items()}
    _tr = sorted(PART_OF); _te = [f"{d}/{f}" for d in (find("test_images_01"), find("test_images_02")) for f in os.listdir(d) if f.endswith(".tif")]
    MODE_OF = dict(zip(_tr, _p.map(_mode_of, [f"{find('train_images_' + PART_OF[i])}/{i}.tif" for i in _tr], chunksize=16)))
    TEST_MODES = _p.map(_mode_of, _te, chunksize=16)
print(f"[E1v3] zones of {len(ZONE_OF)} wells and modes of {len(MODE_OF)} train + {len(TEST_MODES)} test images in {time.time() - _t:.0f} s", flush=True)

def crops_of(wid, ep=0):
    rng = np.random.default_rng(zlib.crc32(f"{wid}-{ep}".encode()))   # [E1v3-fix] new crops every time a well is drawn (was seeded by the well only)
    part = PART_OF[wid]                                                  # [E1v1] the well's batch
    X = np.asarray(Image.open(f"{find('train_images_' + part)}/{wid}.tif").convert("RGB"))
    M = np.asarray(Image.open(f"{find('train_masks_' + part)}/{wid}.png")) > 0
    H, W = M.shape
    xs_, ys_ = np.zeros((CROPS, C, C, 3), np.uint8) + 255, np.zeros((CROPS, C, C), np.uint8)
    yy, xx = np.nonzero(M)
    # [E1v3-zone] crops are centred inside the zone only: outside it real curves exist but are not annotated (they would
    # be taught as background). Positive crops: mask pixels inside the zone; background crops: a random point of a zone rectangle.
    Z = ZONE_OF.get(wid, np.zeros((0, 4)))
    Z = np.stack([Z[:, 0].clip(0, W - 1), Z[:, 1].clip(0, H - 1), Z[:, 2].clip(0, W - 1), Z[:, 3].clip(0, H - 1)], 1) if len(Z) else Z
    Z = Z[(Z[:, 2] > Z[:, 0]) & (Z[:, 3] > Z[:, 1])] if len(Z) else Z
    if len(Z):
        inz = np.zeros(len(yy), bool)
        for x0_, y0_, x1_, y1_ in Z: inz |= (xx >= x0_) & (xx <= x1_) & (yy >= y0_) & (yy <= y1_)
        yy, xx = yy[inz], xx[inz]; area = (Z[:, 2] - Z[:, 0]) * (Z[:, 3] - Z[:, 1]); area = area / area.sum()
    if len(yy) == 0:
        return xs_, ys_
    lo, hi = int(yy.min()), int(yy.max())
    for t in range(CROPS):
        if t < POSITIVE:
            j = rng.integers(len(yy)); y0 = int(yy[j]) - int(rng.integers(32, C - 32)); x0 = int(xx[j]) - int(rng.integers(32, C - 32))
        elif len(Z):
            x0_, y0_, x1_, y1_ = Z[rng.choice(len(Z), p=area)]
            y0 = int(rng.uniform(y0_, y1_)) - C // 2; x0 = int(rng.uniform(x0_, x1_)) - C // 2
        else:
            y0 = int(rng.integers(lo, max(lo + 1, hi - C))); x0 = int(rng.integers(0, max(1, W - C + 1)))
        y0 = max(0, min(y0, H - C)) if H >= C else 0; x0 = max(0, min(x0, W - C)) if W >= C else 0
        h, w_ = min(C, H - y0), min(C, W - x0)
        xs_[t, :h, :w_] = X[y0:y0 + h, x0:x0 + w_]; ys_[t, :h, :w_] = M[y0:y0 + h, x0:x0 + w_]
    return xs_, ys_

# [E1v2-mem] The first full run died in epoch 11 ("Kernel died", no Python error: out of RAM). The main process held this
# epoch's crops (32,000 x 256 x 256 x 4 bytes = 8.4 GB) plus the prefetched next epoch (another 8.4 GB) as ordinary memory.
# Now the workers write the crops straight into two memmap files on disk (slots A/B, alternating per epoch) and the
# training reads from them. Same crops in the same order (well k -> rows k*CROPS ...), so the data does not change; the
# page cache keeps the files in RAM while there is room and can drop them when there is not.
import shutil
def _fstype(d):
    best, typ = "", "?"
    try:
        for line in open("/proc/mounts"):
            _, mnt, t = line.split()[:3]
            if (d == mnt or d.startswith(mnt.rstrip("/") + "/")) and len(mnt) > len(best): best, typ = mnt, t
    except OSError: pass
    return typ
def _crop_dir():
    need = 2.2 * TRAIN_WELLS * CROPS * C * C * 4
    for d in ("/kaggle/temp", "/tmp/crops", "/kaggle/working/crops"):
        try:
            os.makedirs(d, exist_ok=True); d = os.path.realpath(d)
            if _fstype(d) not in ("tmpfs", "ramfs") and shutil.disk_usage(d).free > need: return d
        except OSError: pass
    raise RuntimeError("no disk with room for the crop files")
CROP_DIR = _crop_dir()
CROP_FILES = [(f"{CROP_DIR}/crops_{s}_x.u8", f"{CROP_DIR}/crops_{s}_y.u8") for s in "ab"]
print(f"[E1v2-mem] crop files in {CROP_DIR} ({_fstype(CROP_DIR)}, {shutil.disk_usage(CROP_DIR).free / 1e9:.0f} GB free)")
def crop_buffer(slot, n, mode):
    fx, fy = CROP_FILES[slot]
    return np.memmap(fx, np.uint8, mode, shape=(n * CROPS, C, C, 3)), np.memmap(fy, np.uint8, mode, shape=(n * CROPS, C, C))
def crops_into(job):
    """worker: the crops of one well -> its rows of the memmap files"""
    slot, n, k, wid, ep = job
    try: xs_, ys_ = crops_of(wid, ep)
    except Exception as e:                                                # [E1v3-fix] a bad well gives blank crops instead of killing training
        print("  crop failed, blank crops:", wid, repr(e)[:100], flush=True); xs_, ys_ = np.full((CROPS, C, C, 3), 255, np.uint8), np.zeros((CROPS, C, C), np.uint8)
    X, Y = crop_buffer(slot, n, "r+")
    X[k * CROPS:(k + 1) * CROPS] = xs_; Y[k * CROPS:(k + 1) * CROPS] = ys_; X.flush(); Y.flush(); del X, Y
def fill_jobs(slot, ids, ep=0):
    """(re)create the files of a slot at the right size; the jobs that fill them"""
    X, Y = crop_buffer(slot, len(ids), "w+"); del X, Y
    return [(slot, len(ids), k, w, ep) for k, w in enumerate(ids)]

def post(args):
    """CPU part, run in a worker: probability map saved by the main process -> JSON curves."""
    path, prob_path = args
    image = np.asarray(Image.open(path).convert("RGB")); prob = np.load(prob_path); os.remove(prob_path)
    return json.dumps(curves_from_mask(prob >= int(THRESHOLD * 255), image), separators=(",", ":"))

# The workers must be forked BEFORE the main process touches the GPU (a CUDA context does not survive a fork).
# The GPUs stay in the main process; the workers only do the CPU work above.
POOL = Pool(PROCS)

# ===== CELL 8 =====
# [E1v2] fresh wells every epoch (ROGII-1 top teams: new samples each epoch, never a fixed crop set).
# All b01-b11 wells are shuffled and cut into chunks of TRAIN_WELLS; epoch e uses chunk e (wrapping around).
_r = np.random.default_rng(SEED); _all = sorted(PART_OF)
# [E1v3-mode] the test set has far more binary ('1') and palette ('P') scans than train (EDA: test 19% + 18%, train 5% + 5%).
# Every epoch draws its wells (without replacement) with weights test_share/train_share of the image mode, so the mix
# the model sees matches the test set.
_grp = lambda m: m if m in ("1", "P") else "colour"
_trs = pd.Series([_grp(MODE_OF[i]) for i in _all]).value_counts(normalize=True); _tes = pd.Series([_grp(m) for m in TEST_MODES]).value_counts(normalize=True)
_w = np.array([_tes.get(_grp(MODE_OF[i]), 0) / _trs[_grp(MODE_OF[i])] for i in _all]); _w = _w / _w.sum()
print("[E1v3-mode] train mix:", _trs.round(3).to_dict(), "| test mix:", _tes.round(3).to_dict(), flush=True)
EPOCH_IDS = [list(_r.choice(_all, TRAIN_WELLS, replace=False, p=_w)) for e in range(EPOCHS)]
print("[E1v3-mode] epoch-1 mix:", pd.Series([_grp(MODE_OF[i]) for i in EPOCH_IDS[0]]).value_counts(normalize=True).round(3).to_dict(), flush=True)
print("distinct wells seen over all epochs:", len(set(sum(EPOCH_IDS, []))), "of", len(_all))
ids = EPOCH_IDS[0]
print("epoch-1 wells per batch:", pd.Series([PART_OF[i] for i in ids]).value_counts().sort_index().to_dict())
t0 = time.time()
POOL.map(crops_into, fill_jobs(0, ids, 0), chunksize=4)                        # [E1v2-mem] crops go to the memmap files
Xtr, Ytr = crop_buffer(0, len(ids), "r")
print(f"{len(Xtr)} crops from {len(ids)} wells in {time.time() - t0:.0f} s | curve pixels: {float(np.mean(Ytr)):.3f}")

# ===== CELL 10 =====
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

dev = "cuda:0" if torch.cuda.is_available() else "cpu"
GPUS = [int(g) for g in os.environ["ROGII_GPUS"].split(",")] if os.environ.get("ROGII_GPUS") else list(range(torch.cuda.device_count()))   # all GPUs (Kaggle: 2 x T4)
# [E1v2-speed] bfloat16 only where the GPU runs it natively (compute capability >= 8, e.g. A100). On a T4 (7.5)
# torch.cuda.is_bf16_supported() is also True (emulation), and the profile showed every step GPU-bound at ~99%
# utilisation: 1.6 s/step for a 1.56M-parameter U-Net. float16 + the GradScaler below is the native T4 path.
_cc = torch.cuda.get_device_capability(0) if dev != "cpu" else (0, 0)
amp = torch.bfloat16 if (dev != "cpu" and _cc[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
print("[E1v2-speed] autocast dtype:", amp, "| GPU compute capability:", _cc, flush=True)
torch.manual_seed(SEED); torch.backends.cudnn.benchmark = True
net = UNet().to(dev)
class Amp(nn.Module):
    """DataParallel runs every replica in its own thread, and autocast does not follow into those threads: switch it on inside."""
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        with torch.autocast("cuda", dtype=amp, enabled=(dev != "cpu")): return s.m(x)
train_gpus = sorted(set(GPUS))
model = nn.DataParallel(Amp(net), device_ids=train_gpus) if len(train_gpus) > 1 else Amp(net)      # the batch of 64 is split between the GPUs
if len(train_gpus) > 1:                                                                           # a safety net: fall back to one GPU instead of failing
    try:
        model(torch.zeros(2 * len(train_gpus), 3, 64, 64, device=dev))
    except Exception as e:
        print("DataParallel did not work, training on one GPU:", repr(e)[:150]); model = Amp(net)
print("GPUs:", GPUS if GPUS else "none (CPU)")
BS = 64; steps = len(Xtr) // BS
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=max(1, EPOCHS * steps), pct_start=0.15)
scaler = torch.amp.GradScaler(enabled=(dev != "cpu" and amp == torch.float16))
pos_weight = torch.tensor(4.0, device=dev)

def loss_fn(logits, y):
    logits = logits.float(); p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3)); dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + dice.mean()

rng = np.random.default_rng(SEED); t0 = time.time()
nxt = POOL.map_async(crops_into, fill_jobs(1, EPOCH_IDS[1], 1), chunksize=4) if EPOCHS > 1 else None   # [E1v2] prefetch the next epoch in the workers ([E1v2-mem] into slot B)
ep_time = None
for ep in range(EPOCHS):
    t_ep = time.time()
    if ep > 0:                                                                         # [E1v2] swap in this epoch's fresh crops
        tw = time.time(); nxt.get(); del Xtr, Ytr; Xtr, Ytr = crop_buffer(ep % 2, len(EPOCH_IDS[ep]), "r")   # [E1v2-mem]
        nxt = POOL.map_async(crops_into, fill_jobs((ep + 1) % 2, EPOCH_IDS[ep + 1], ep + 1), chunksize=4) if ep + 1 < EPOCHS else None
        print(f"  epoch {ep + 1}: fresh crops from {len(EPOCH_IDS[ep])} wells (waited {time.time() - tw:.0f} s)", flush=True)
    model.train(); perm = rng.permutation(len(Xtr)); total = 0.0
    for b in range(min(steps, len(Xtr) // BS)):
        idx = np.sort(perm[b * BS:(b + 1) * BS])
        x = torch.from_numpy(Xtr[idx]).to(dev).permute(0, 3, 1, 2).float() / 255
        y = torch.from_numpy(Ytr[idx]).to(dev).float().unsqueeze(1)
        if rng.random() < .5: x, y = x.flip(3), y.flip(3)                       # augmentation: flips and brightness
        if rng.random() < .5: x, y = x.flip(2), y.flip(2)
        x = (x * (0.85 + 0.3 * torch.rand(len(x), 1, 1, 1, device=dev))).clamp_(0, 1)
        logits = model(x)
        loss = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        total += loss.item() if b % 50 == 0 else 0
    print(f"epoch {ep + 1}/{EPOCHS} loss~{total / max(1, steps // 50):.3f}  {time.time() - t0:.0f} s", flush=True)
    ep_time = time.time() - t_ep                                # [E1v2-budget] wall time of this epoch (incl. waiting for crops)
    torch.save(net.state_dict(), "unet.pt")                    # [E1v2-mem] checkpoint every epoch: a crash keeps the weights
    os.makedirs("checkpoints", exist_ok=True); torch.save(net.state_dict(), f"checkpoints/unet_ep{ep + 1:02d}.pt")   # [E1v3-ckpt] keep every epoch (~6 MB each) for checkpoint averaging later
    try:
        import psutil; _vm = psutil.virtual_memory()
        print(f"  [E1v2-mem] RAM used {_vm.used / 1e9:.1f} GB, available {_vm.available / 1e9:.1f} GB of {_vm.total / 1e9:.1f} GB", flush=True)
    except ImportError: pass
if nxt is not None: nxt.wait()                                 # [E1v2-budget] after an early stop, let the prefetch finish before its files are removed
print(f"[E1v2-budget] training done at {(time.time() - T_START) / 3600:.2f} h, {left() / 3600:.2f} h left", flush=True)
if os.environ.get("WEIGHTS"):                                    # skip training: use given weights (a quick check)
    net.load_state_dict(torch.load(os.environ["WEIGHTS"], map_location=dev))
else:
    torch.save(net.state_dict(), "unet.pt")
import copy
net.eval(); del Xtr, Ytr; # inference mode: BatchNorm must use its running statistics
[os.remove(f) for f in sum(map(list, CROP_FILES), []) if os.path.exists(f)]   # [E1v2-mem] the crop files are not needed any more
devices = [f"cuda:{g}" for g in GPUS] or ["cpu"]
nets = [copy.deepcopy(net).to(d).eval() for d in devices]       # one copy of the network per GPU

# ===== CELL 12 =====
@torch.no_grad()
def predict(image, k=0):
    """Curve probability 0..255 for every pixel of an (H, W, 3) image, computed on GPU number k."""
    d, m = devices[k], nets[k]
    H, W, _ = image.shape; out = np.zeros((H, W), np.uint8); side = TILE + 2 * OVERLAP
    tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]
    for b in range(0, len(tiles), 4):
        sel = tiles[b:b + 4]; batch = np.full((len(sel), side, side, 3), 255, np.uint8); origin = []
        for j, (y, x) in enumerate(sel):
            y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
            crop = image[y0:min(H, y + TILE + OVERLAP), x0:min(W, x + TILE + OVERLAP)]
            batch[j, :crop.shape[0], :crop.shape[1]] = crop; origin.append((y - y0, x - x0))
        t = torch.from_numpy(batch).to(d).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=amp, enabled=(d != "cpu")):
            p = (torch.sigmoid(m(t).float()) * 255).round().byte().cpu().numpy()[:, 0]
        for j, (y, x) in enumerate(sel):
            hh, ww = min(TILE, H - y), min(TILE, W - x); oy, ox = origin[j]
            out[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]
    return out

from concurrent.futures import ThreadPoolExecutor
GPU_THREADS = [ThreadPoolExecutor(1) for _ in devices]          # one thread per GPU: the GPUs work in parallel

def gpu_job(path, k):
    image = np.asarray(Image.open(path).convert("RGB")); prob_path = f"/tmp/prob/{os.path.basename(path)[:-4]}.npy"
    np.save(prob_path, predict(image, k)); return prob_path

def trace_many(paths):
    """JSON curves for a list of image paths. The networks run here, one thread per GPU; skeletons and links run in the worker pool.
    The wells go in small chunks: while the GPUs work on a chunk, the workers finish the previous one."""
    os.makedirs("/tmp/prob", exist_ok=True); out, waiting, C = {}, [], len(devices) * PROCS * 2
    for c0 in range(0, len(paths), C):
        if left() < ZIP_RESERVE + 600:                           # [E1v2-budget] no new wells this close to the deadline; the rest stay []
            print(f"[E1v2-budget] inference stopped at {c0} / {len(paths)} wells, the rest are written as []", flush=True); break
        chunk = paths[c0:c0 + C]
        futs = [GPU_THREADS[i % len(devices)].submit(gpu_job, p, i % len(devices)) for i, p in enumerate(chunk)]
        for p, r in waiting:                                     # the CPU part of the previous chunk
            try: out[p] = r.get()
            except Exception as e: print("  well failed, written as []:", os.path.basename(p), repr(e)[:120], flush=True); out[p] = "[]"   # [E1v3-fix]
        waiting = []
        for p, f in zip(chunk, futs):
            try: waiting.append((p, POOL.apply_async(post, ((p, f.result()),))))
            except Exception as e: print("  GPU part failed, written as []:", os.path.basename(p), repr(e)[:120], flush=True); out[p] = "[]"   # [E1v3-fix]
        print(f"  {c0 + len(chunk)} / {len(paths)}", flush=True)
    for p, r in waiting:
        try: out[p] = r.get()
        except Exception as e: print("  well failed, written as []:", os.path.basename(p), repr(e)[:120], flush=True); out[p] = "[]"   # [E1v2-budget]
    return [out.get(p, "[]") for p in paths]

# ===== CELL 14 =====
try:
    sys.path.insert(0, os.path.dirname(find("metric.py")))
    import metric
except FileNotFoundError:
    metric = None
    print("metric.py is not in the competition files: the local score is skipped")
if metric is not None:
    val = pd.read_csv(find("train_curves_b12.csv"), dtype={"id": str})
    val = val.sample(min(VAL_WELLS, len(val)), random_state=SEED).reset_index(drop=True); val["Usage"] = "Public"
    t0 = time.time()
    sub_val = pd.DataFrame({"id": val["id"], "curves": trace_many([f"{find('train_images_b12')}/{i}.tif" for i in val["id"]])})
    print(f"{len(val)} validation wells traced in {time.time() - t0:.0f} s")
    try: print("validation score (Curve-PQ, windows of 1600 rows): %.4f" % metric.score(val, sub_val, "id"))
    except Exception as e: print("[E1v3-fix] validation scoring failed, going on to the test set:", repr(e)[:300], flush=True)

# ===== CELL 16 =====
paths = sorted(f"{d}/{f}" for d in (find("test_images_01"), find("test_images_02")) for f in os.listdir(d) if f.endswith(".tif"))
if TEST_LIMIT: paths = paths[:TEST_LIMIT]
t0 = time.time(); rows = list(zip([os.path.basename(p)[:-4] for p in paths], trace_many(paths)))
print(f"{len(paths)} test wells traced in {time.time() - t0:.0f} s")
sample = pd.read_csv(find("sample_submission.csv"), dtype={"id": str})
got = dict(rows); out = pd.DataFrame({"id": sample["id"], "curves": [got.get(i, "[]") for i in sample["id"]]})
with zipfile.ZipFile("submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("submission.csv", out.to_csv(index=False))
print("submission.csv.zip:", f"{os.path.getsize('submission.csv.zip') / 1e6:.0f} MB,", len(out), "wells")
print(f"[E1v2-budget] total {(time.time() - T_START) / 3600:.2f} h, {left() / 60:.0f} min of the 11 h 50 min budget left", flush=True)