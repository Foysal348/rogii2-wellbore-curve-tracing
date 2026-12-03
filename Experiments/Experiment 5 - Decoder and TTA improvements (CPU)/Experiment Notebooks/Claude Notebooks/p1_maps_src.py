# %% [markdown]
# # Experiment 5, phase 1: probability maps (CPU, E1 epoch-43 weights), kernel KERNEL_K of 5
# The 90 wells of the E2 sampling (60 b12 + 30 b11, random_state 0) are split into DEV (first 30 b12 + first 15 b11) and
# CONFIRM (the rest). This kernel handles 18 of them (6 DEV b12, 3 DEV b11, 6 CONFIRM b12, 3 CONFIRM b11).
# Every map is saved as uint8 npz in /kaggle/working/maps/<id>_v<k>.npz:
#   v0 original | v1 horizontal flip, flipped back | (first 6 wells only) v2 binary (gray, Otsu, black on white),
#   v3..v6 mask-TTA (23rd place): 2 horizontal row bands of height U[8,32] blanked to the image median colour in every
#   1024-row tile row, seed = int(id, 16) ^ (0x9E3779B9 * (m + 1)), m = 0..3.
# Order: v0 of every well, then v1, then the extra views; a time guard stops new work with < 40 min left of 11.5 h.

# %%
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
KERNEL = KERNEL_K                     # 1..5, set by the build script
T_START = time.time(); BUDGET = 11.5 * 3600; GUARD = 40 * 60
def left(): return BUDGET - (time.time() - T_START)
SEED = 0
OUT = "/kaggle/working"
MAPS = f"{OUT}/maps"; os.makedirs(MAPS, exist_ok=True)
def find(name):
    for root in (os.environ.get("ROGII_INPUT", "/kaggle/input"),):
        for dirpath, dirnames, filenames in os.walk(root):
            if name in dirnames or name in filenames: return os.path.join(dirpath, name)
            if dirpath[len(root):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
WEIGHTS = find("unet_ep43.pt")
print("cpu cores:", os.cpu_count(), "| weights:", WEIGHTS, "| kernel", KERNEL, flush=True)

# %%
def sample_wells(part, n):
    df = pd.read_csv(find(f"train_curves_{part}.csv"), dtype={"id": str})
    df = df.sample(min(n, len(df)), random_state=SEED).reset_index(drop=True); df["part"] = part; df["rank"] = np.arange(len(df))
    return df[["id", "part", "rank"]]
b12, b11 = sample_wells("b12", 60), sample_wells("b11", 30)
b12["split"] = np.where(b12["rank"] < 30, "DEV", "CONFIRM"); b11["split"] = np.where(b11["rank"] < 15, "DEV", "CONFIRM")
k = KERNEL - 1
def pick(df, split): return df[df.split == split].iloc[k::5]
groups = [pick(b12, "DEV"), pick(b11, "DEV"), pick(b12, "CONFIRM"), pick(b11, "CONFIRM")]
# first 6 wells (the ones that get all views): 3 DEV b12, 1 DEV b11, 1 CONFIRM b12, 1 CONFIRM b11
head = pd.concat([groups[0].iloc[:3], groups[1].iloc[:1], groups[2].iloc[:1], groups[3].iloc[:1]])
rest = pd.concat([groups[0].iloc[3:], groups[1].iloc[1:], groups[2].iloc[1:], groups[3].iloc[1:]])
WELLS = pd.concat([head, rest], ignore_index=True); WELLS["views_all"] = np.arange(len(WELLS)) < 6
WELLS["path"] = [f"{find('train_images_' + p)}/{i}.tif" for i, p in zip(WELLS.id, WELLS.part)]
print(WELLS[["id", "part", "rank", "split", "views_all"]].to_string(), flush=True)
assert len(WELLS) == 18 and WELLS.id.is_unique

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

def id_hash(wid):
    try: return int(wid, 16)
    except ValueError:
        import zlib; return zlib.crc32(wid.encode())
def otsu(gray):
    h = np.bincount(gray.ravel(), minlength=256).astype(np.float64); p = h / h.sum(); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return int(np.nanargmax(s))
def view_image(img, wid, v):
    """input image of view v (v0/v1 handled by the caller)"""
    if v == 2:
        g = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.uint8); t = otsu(g)
        b = np.where(g <= t, 0, 255).astype(np.uint8); return np.repeat(b[..., None], 3, 2)
    m = v - 3; rng = np.random.default_rng((id_hash(wid) ^ (0x9E3779B9 * (m + 1))) & 0xFFFFFFFFFFFF)
    med = np.median(img[::7, ::7].reshape(-1, 3), 0).astype(np.uint8); out = img.copy(); H = img.shape[0]
    for y in range(0, H, TILE):
        for _ in range(2):
            h = int(rng.integers(8, 33)); a = int(rng.integers(y, min(H, y + TILE)))
            out[a:min(H, a + h)] = med
    return out

# %%
torch.set_num_threads(min(4, os.cpu_count() or 1))
net = UNet(); net.load_state_dict(torch.load(WEIGHTS, map_location="cpu")); net.eval()
MANIFEST = []; SKIPPED = []
def save_manifest():
    pd.DataFrame(MANIFEST).to_csv(f"{OUT}/manifest.csv", index=False)
    json.dump(dict(kernel=KERNEL, skipped=SKIPPED, hours=(time.time() - T_START) / 3600,
                   wells=WELLS.drop(columns=["path"]).to_dict("records")), open(f"{OUT}/manifest.json", "w"), indent=1)
jobs = [(i, 0) for i in range(18)] + [(i, 1) for i in range(18)] + [(i, v) for i in range(6) for v in range(2, 7)]
cache = (None, None)
for i, v in jobs:
    r = WELLS.iloc[i]
    if left() < GUARD:
        SKIPPED.append(dict(id=r.id, view=v)); print(f"  SKIP {r.id} v{v}: {left() / 60:.0f} min left", flush=True); continue
    t = time.time()
    if cache[0] != r.id: cache = (r.id, np.asarray(Image.open(r.path).convert("RGB")))
    img = cache[1]
    if v == 0: p = predict(img, net)
    elif v == 1: p = np.ascontiguousarray(predict(np.ascontiguousarray(img[:, ::-1]), net)[:, ::-1])
    else: p = predict(view_image(img, r.id, v), net)
    np.savez_compressed(f"{MAPS}/{r.id}_v{v}.npz", p=p)
    MANIFEST.append(dict(id=r.id, part=r.part, split=r.split, rank=int(r["rank"]), view=v, H=p.shape[0], W=p.shape[1],
                         sec=round(time.time() - t, 1), mean=float(p.mean())))
    save_manifest()
    print(f"  {r.id} {r.part} {r.split} v{v} {p.shape} {time.time() - t:.0f} s | {(time.time() - T_START) / 3600:.2f} h", flush=True)
save_manifest()
print(f"done: {len(MANIFEST)} maps, {len(SKIPPED)} skipped, {(time.time() - T_START) / 3600:.2f} h", flush=True)
