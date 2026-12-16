# E23 O4: the E19 per-curve tracer (best_w2_ema) guided by the public baseline curves. One network pass per crop; x and peak probability are
# stored for every row, so every readout rule (keep gaps, distance limit, probability cut) can be applied later without the GPU.
# Crops, rasteriser and network input are those of E21 trace_well() (e21_tracer.py steps 3-4, readout top5).
import os, sys, json, time, csv, io, zipfile, copy, traceback, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; ROOT, OUT = "/kaggle/input", "/kaggle/working"; sys.path.insert(0, OUT); T0 = time.time(); IDS = os.environ.get("E23_IDS", "").split(); GUARD = float(os.environ.get("E23_GUARD_H", 0.75)) * 3600
IDX = {}
for d, _, fs in os.walk(ROOT):
    for f in fs: IDX.setdefault(f, []).append(os.path.join(d, f))
def path(f, part=""): q = [p for p in IDX.get(f, []) if part in p]; assert len(q) == 1, (f, part, len(q)); return q[0]
import torch, torch.nn as nn
from e19_raster import gt_rows, _vis_rows, thin_mask
C = 512; ns = dict(C=C, gt_rows=gt_rows, thin_mask=thin_mask, _vis_rows=_vis_rows); exec(compile(open(f"{OUT}/e21_tracer.py").read(), "e21_tracer.py", "exec"), ns); STRIDE, EDGE, BS = ns["E21_STRIDE"], ns["E21_EDGE"], int(os.environ.get("E23_BS", 16))
import shutil; shutil.copytree(os.path.dirname(os.path.dirname(path("stage2_net.py", "e19-train"))), "/tmp/donor19", dirs_exist_ok=True); sys.path.insert(0, "/tmp/donor19");   # the donor config creates folders next to itself
from configs.stage2 import Stage2ConvNeXtV2Config_4352x1696; from models.stage2_net import Stage2ConvNeXtV2
cfg = Stage2ConvNeXtV2Config_4352x1696(); cfg.num_output_channels = 1; cfg.pretrained = False; net = Stage2ConvNeXtV2(cfg); c = net.encoder.stem_0; net.encoder.stem_0 = nn.Conv2d(5, c.out_channels, kernel_size=c.kernel_size, stride=c.stride, padding=c.padding); net.pixel = nn.Conv2d(net.pixel.in_channels, 2, 1)   # E19 adapters
ck = torch.load(path("best_w2_ema.pth", "e19-train"), map_location="cpu", weights_only=False); net.load_state_dict(ck["state_dict"], strict=True); net.eval(); print("weights: epoch", ck.get("epoch", -1) + 1, "w2", ck.get("w2"), flush=True)
DEV = [f"cuda:{g}" for g in range(torch.cuda.device_count())] or ["cpu"]; W = [ns["e21_infer_wrap"](copy.deepcopy(net).to(d)) for d in DEV]; print("device", DEV, flush=True)
from concurrent.futures import ThreadPoolExecutor
TP = ThreadPoolExecutor(len(DEV)); T = dict(net=0.0, prep=0.0, crops=0)
def top5(lg):                                                          # readout("top5") on the device: same formula as e21_tracer.readout
    p = torch.softmax(lg, -1); v, i = p.topk(5, -1); return ((v * i).sum(-1) / v.sum(-1)), p.amax(-1)
def run(batch):
    parts = np.array_split(np.arange(len(batch)), len(DEV))
    def f(k):
        if len(parts[k]) == 0: return np.zeros((0, C), np.float32), np.zeros((0, C), np.float32)
        with torch.no_grad(): x, p = top5(W[k](torch.from_numpy(np.ascontiguousarray(batch[parts[k]])).to(DEV[k]))[:, 0]); return x.float().cpu().numpy(), p.float().cpu().numpy()
    r = list(TP.map(f, range(len(DEV)))); return np.concatenate([a for a, _ in r]), np.concatenate([b for _, b in r])
def trace(image, chains):
    H, Wd = image.shape[:2]; R = gt_rows(chains); jobs = []
    for k, r in enumerate(R):                                          # = E21 trace_well: owned rows of at most STRIDE rows and STRIDE px sideways
        n = len(r["x"]); ok = np.isfinite(r["x"])
        if ok.sum() < 2: continue
        xi = np.interp(np.arange(n), np.flatnonzero(ok), r["x"][ok]); y_lo = r["ymin"]; a = 0
        while a < n:
            hi = min(n, a + STRIDE); mx = np.maximum.accumulate(xi[a:hi]); mn = np.minimum.accumulate(xi[a:hi]); b = a + max(1, int(np.searchsorted((mx - mn) > STRIDE, True))); x0 = int(np.clip(round(float(mx[b - a - 1] + mn[b - a - 1]) / 2) - C // 2, 0, max(0, Wd - C))); jobs.append((k, y_lo + a - EDGE, x0, y_lo + a, y_lo + b)); a = b
    X = [np.full(len(r["x"]), np.nan, np.float32) for r in R]; P = [np.zeros(len(r["x"]), np.float16) for r in R]
    for s in range(0, len(jobs), BS):
        sel = jobs[s:s + BS]; t = time.time(); B = np.zeros((len(sel), 5, C, C), np.uint8)
        for j, (k, y0, x0, _, _) in enumerate(sel): B[j, :3] = ns["_crop"](image, y0, x0).transpose(2, 0, 1); B[j, 3] = thin_mask([R[k]], y0, x0, C, C) * 255; B[j, 4] = thin_mask([q for i, q in enumerate(R) if i != k], y0, x0, C, C) * 255
        t1 = time.time(); x, p = run(B); T["prep"] += t1 - t; T["net"] += time.time() - t1; T["crops"] += len(sel)
        for j, (k, y0, x0, a, b) in enumerate(sel): X[k][a - R[k]["ymin"]:b - R[k]["ymin"]] = x[j, a - y0:b - y0] + x0; P[k][a - R[k]["ymin"]:b - R[k]["ymin"]] = p[j, a - y0:b - y0]
    return R, X, P
CH = {}
for f in [p for q in IDX.values() for p in q if "/final/" in p and p.endswith(".json")]: CH[os.path.basename(f)[:-5]] = f
def chains_of(w):
    if w in CH: return json.load(open(CH[w]))
    csv.field_size_limit(2**31 - 1)                                    # test wells: read them from our reproduced baseline submission
    with zipfile.ZipFile(path("submission.csv.zip", "e23-pub8545")) as z, z.open("submission.csv") as b, io.TextIOWrapper(b, encoding="utf-8", newline="") as t:
        for r in csv.DictReader(t):
            if r["id"] == w: return json.loads(r["curves"])
    raise KeyError(w)
IDS = IDS or sorted(CH); os.makedirs(f"{OUT}/traced", exist_ok=True); L = []
for w in IDS:
    if time.time() - T0 > GUARD: print("time guard: stopped before", w, flush=True); break
    try:
        t = time.time(); c0 = dict(T); im = np.asarray(Image.open(path(w + ".tif")).convert("RGB")); ch = chains_of(w); t1 = time.time(); R, X, P = trace(im, ch); t2 = time.time()
        np.savez_compressed(f"{OUT}/traced/{w}.npz", ymin=np.array([r["ymin"] for r in R]), n=np.array([len(r["x"]) for r in R]), guide=np.concatenate([r["x"] for r in R]) if R else np.zeros(0), x=np.concatenate(X) if X else np.zeros(0), p=np.concatenate(P) if P else np.zeros(0))
        g = np.concatenate([r["x"] for r in R]); x = np.concatenate(X); ok = np.isfinite(g) & np.isfinite(x); d = np.abs(g[ok] - x[ok]); o = dict(id=w, H=im.shape[0], W=im.shape[1], curves=len(R), crops=T["crops"] - c0["crops"], load_s=round(t1 - t, 1), trace_s=round(t2 - t1, 1), net_s=round(T["net"] - c0["net"], 1), prep_s=round(T["prep"] - c0["prep"], 1), within4=float((d <= 4).mean()), within16=float((d <= 16).mean()), err="")
    except Exception: o = dict(id=w, err=traceback.format_exc()[-700:])
    L.append(o); print(o, f"| {(time.time() - T0) / 60:.1f} min", flush=True)
q = sorted({k for o in L for k in o}, key=lambda k: list(max(L, key=len)).index(k) if k in max(L, key=len) else 99)
with open(f"{OUT}/tracer_timing.csv", "w", newline="") as f: z = csv.DictWriter(f, q); z.writeheader(); z.writerows(L)
g = [o for o in L if not o["err"]]; n = sum(o["crops"] for o in g); print(f"DONE {len(g)} wells, failed {len(L) - len(g)} | {n} crops | network {sum(o['net_s'] for o in g) / max(1, n) * 1000:.1f} ms/crop, preparation {sum(o['prep_s'] for o in g) / max(1, n) * 1000:.1f} ms/crop | total {(time.time() - T0) / 60:.1f} min")
