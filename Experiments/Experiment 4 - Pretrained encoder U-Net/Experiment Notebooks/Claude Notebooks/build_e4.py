import json, copy, ast, sys, os
R = "D:/Machine Learning 1 Year Challenge/Kaggle/ROGII Wellbore curves recognition/Experiments/"
base = json.load(open(R + "Experiment 1 - Host baseline + ROGII-1 minimal adaptations/Experiment Notebooks/Claude Notebooks/full_11h50/e1-v2-full-11h50.ipynb", encoding="utf8"))
OUT = R + "Experiment 4 - Pretrained encoder U-Net/Experiment Notebooks/Claude Notebooks/"
os.makedirs(OUT + "smoke_gpu", exist_ok=True)
cells = base["cells"]
def src(i): return "".join(cells[i]["source"])
def rep(s, a, b):
    assert s.count(a) == 1, (a, s.count(a)); return s.replace(a, b)

# ---- cell 2
s = src(2)
s = rep(s, "import json, os, sys, time, zipfile, zlib\n",
"""import json, os, sys, time, zipfile, zlib, subprocess
# [E4] pretrained-encoder U-Net from segmentation_models_pytorch (internet is on: pip + imagenet weights)
try:
    import segmentation_models_pytorch, timm
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch", "timm"], check=False)
""")
s = rep(s, "SEC_PER_TEST_WELL = 9.0 ", "SEC_PER_TEST_WELL = 16.0  # [E4] bigger encoder + flip TTA (conservative)\n#")
s = rep(s, 'EPOCHS = int(os.environ.get("EPOCHS", 47))', 'EPOCHS = int(os.environ.get("EPOCHS", __EPOCHS__))   # [E4] sized for ~9 h total (train + 60 val wells + ~1000 test wells)\n#')
s += '''
def cgroup_mem():
    """[E4] RAM the container is charged for (cgroup v2 memory.current, v1 memory.usage_in_bytes), in GB."""
    for f in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory.usage_in_bytes"):
        try: return int(open(f).read().strip()) / 1e9
        except (OSError, ValueError): pass
    return float("nan")
print(f"[E4] cgroup RAM at start: {cgroup_mem():.2f} GB", flush=True)
'''
cells[2]["source"] = s

# ---- cell 6
s = src(6)
s = rep(s, "TILE, OVERLAP, THRESHOLD = 1024, 32, 0.15", "TILE, OVERLAP, THRESHOLD = 1024, 32, 0.35   # [E4] threshold 0.35 (Experiment 2; was 0.15)")
s = rep(s, "m = (dx <= 12 + 0.06 * gap) & (cd <= COL_MAX)", "m = (dx <= 60 + 0.06 * gap) & (cd <= COL_MAX)   # [E4] dx base 60 (Experiment 2; was 12)")
s = rep(s.rstrip() + "\n", "POOL = Pool(PROCS)\n", """# [E4] maxtasksperchild: workers that opened huge TIFFs are replaced regularly (E1: RAM grew ~0.47 GB/epoch -> OOM at epoch 44)
POOL = Pool(PROCS, maxtasksperchild=50)
def drop_cache(slot):
    \"\"\"[E4] ask the kernel to drop the page cache of a slot's crop files (page cache counts against the cgroup)\"\"\"
    for f in CROP_FILES[slot]:
        try:
            fd = os.open(f, os.O_RDONLY)
            try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally: os.close(fd)
        except (OSError, AttributeError): pass
""")
cells[6]["source"] = s

# ---- cell 10
s = src(10)
a = s.index("def block(i, o):"); b = s.index('dev = "cuda:0"')
s = s[:a] + '''# [E4] the small U-Net is replaced by a segmentation_models_pytorch Unet with an imagenet-pretrained encoder
import segmentation_models_pytorch as smp
ENCODERS = [os.environ.get("ENCODER", "tu-tf_efficientnetv2_s"), "efficientnet-b3", "resnet34"]
class SegNet(nn.Module):
    """[E4] input 0..1 RGB -> imagenet mean/std normalisation -> smp Unet, 1 output channel (logits)"""
    def __init__(s):
        super().__init__()
        for enc in ENCODERS:
            try:
                s.m = smp.Unet(enc, encoder_weights=(True if enc.startswith("tu-") else "imagenet"), in_channels=3, classes=1); s.encoder = enc; break
            except Exception as e: print("[E4] encoder", enc, "failed:", repr(e)[:200], flush=True)
        else: raise RuntimeError("no encoder could be built")
        s.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        s.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(s, x): return s.m(((x - s.mean) / s.std).contiguous())   # [E4] contiguous NCHW (permuted input gave CUDA misaligned address)

''' + s[b:]
s = rep(s, "net = UNet().to(dev)", 'net = SegNet().to(dev)   # [E4]\nprint(f"[E4] encoder {net.encoder}, {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters", flush=True)')
s = rep(s, "torch.backends.cudnn.benchmark = True", "torch.backends.cudnn.benchmark = False   # [E4] avoid a cudnn algo that hit 'misaligned address' with the timm encoder")
s = rep(s, "BS = 64; steps", 'BS = int(os.environ.get("BS", 48)); steps')
s = rep(s, "opt = torch.optim.AdamW(net.parameters(), lr=2e-3,", 'LR = float(os.environ.get("LR", 7e-4))   # [E4] BS 48 (24 per T4) and LR 7e-4 for the pretrained encoder (was 64, 2e-3)\nopt = torch.optim.AdamW(net.parameters(), lr=LR,')
s = rep(s, "max_lr=2e-3,", "max_lr=LR,")
s = rep(s, "        x = (x * (0.85 + 0.3 * torch.rand(len(x), 1, 1, 1, device=dev))).clamp_(0, 1)\n",
"        x = (x * (0.85 + 0.3 * torch.rand(len(x), 1, 1, 1, device=dev))).clamp_(0, 1)\n        x = scan_aug(x).contiguous()                                                      # [E4] binary / palette / grayscale\n")
s = rep(s, "rng = np.random.default_rng(SEED); t0 = time.time()", '''def scan_aug(x):
    """[E4] the test set has ~37% binary/palette scans (train ~10%). Per crop: p=0.35 binary (grayscale threshold,
    black on white) or reduced palette (2-3 levels per channel = 8 or 27 colours, half the time each), p=0.15 grayscale."""
    n = len(x); u = torch.rand(n, device=x.device); v = torch.rand(n, device=x.device)
    g = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    thr = 0.55 + 0.35 * torch.rand(n, 1, 1, 1, device=x.device)
    binary = (g > thr).float().expand_as(x)
    lev = 1 + (torch.rand(n, 1, 1, 1, device=x.device) < 0.5).float()
    palette = (x * lev).round() / lev
    alt = torch.where((v < 0.5).view(n, 1, 1, 1), binary, palette)
    x = torch.where((u < 0.35).view(n, 1, 1, 1), alt, x)
    return torch.where(((u >= 0.35) & (u < 0.50)).view(n, 1, 1, 1), g.expand_as(x), x)   # p = 0.15 grayscale

rng = np.random.default_rng(SEED); t0 = time.time()''')
s = rep(s, 'del Xtr, Ytr; Xtr, Ytr = crop_buffer(ep % 2, len(EPOCH_IDS[ep]), "r")   # [E1v2-mem]\n',
'del Xtr, Ytr; drop_cache((ep + 1) % 2); Xtr, Ytr = crop_buffer(ep % 2, len(EPOCH_IDS[ep]), "r")   # [E1v2-mem] [E4] old slot out of the page cache\n')
s = rep(s, "    ep_time = time.time() - t_ep                                # [E1v2-budget] wall time of this epoch (incl. waiting for crops)\n",
"    ep_time = time.time() - t_ep                                # [E1v2-budget] wall time of this epoch (incl. waiting for crops)\n    print(f\"  [E4] epoch {ep + 1} time {ep_time:.0f} s | cgroup RAM {cgroup_mem():.2f} GB\", flush=True)\n")
s = rep(s, "net.eval(); del Xtr, Ytr;", "net.eval(); del Xtr, Ytr; drop_cache(0); drop_cache(1);   # [E4]\n")
s = s.replace("(~6 MB each)", "([E4] ~80 MB each)")
cells[10]["source"] = s

# ---- cell 12: flip TTA
s = src(12)
s = rep(s, "            p = (torch.sigmoid(m(t).float()) * 255).round().byte().cpu().numpy()[:, 0]",
"            t = t.contiguous()\n            pr =(torch.sigmoid(m(t).float()) + torch.sigmoid(m(t.flip(3)).float()).flip(3)) / 2   # [E4] flip TTA: mean of original + h-flip\n            p = (pr * 255).round().byte().cpu().numpy()[:, 0]")
cells[12]["source"] = s
s = src(14)
s = rep(s, 'print(f"{len(val)} validation wells traced in {time.time() - t0:.0f} s")', 'print(f"{len(val)} validation wells traced in {time.time() - t0:.0f} s ([E4] {(time.time() - t0) / max(1, len(val)):.1f} s/well)")')
cells[14]["source"] = s
s = src(16)
s = rep(s, 'print(f"{len(paths)} test wells traced in {time.time() - t0:.0f} s")', 'print(f"{len(paths)} test wells traced in {time.time() - t0:.0f} s ([E4] {(time.time() - t0) / max(1, len(paths)):.1f} s/well with flip TTA)")\nprint(f"[E4] cgroup RAM {cgroup_mem():.2f} GB", flush=True)')
cells[16]["source"] = s

# ================= [E4b] E3 decoder for the submission, host linking logged on validation, val prob maps saved =================
E3_SRC = open(R + "Experiment 3 - Viterbi curve decoder/Experiment Notebooks/Claude Notebooks/e3_decoder.py", encoding="utf8").read()
E3_SRC = rep(E3_SRC, "from numba import njit\n",
"""try:
    from numba import njit
except ImportError:                                   # [E4b] fallback: pure Python (slow, but the run does not die)
    print("[E4b] numba not available: E3 decoder runs in pure Python", flush=True)
    def njit(*a, **k): return a[0] if (len(a) == 1 and callable(a[0])) else (lambda f: f)
""")
ast.parse(E3_SRC)
s = src(6)
s = rep(s, "def post(args):", '''# [E4b] Experiment 3 decoder (e3_decoder.py, defaults = E3 best combo: ACCEPT 8, DX_BASE 15, MIN_TRACK 400, threshold 0.35).
# Written to a module file and imported here, before the worker pool forks (numba compiled once in the main process).
try:
    import numba
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numba"], check=False)
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
E3_SRC = ''' + repr(E3_SRC) + '''
os.makedirs("/tmp/e3mod", exist_ok=True)
open("/tmp/e3mod/e3_decoder.py", "w").write(E3_SRC)
sys.path.insert(0, "/tmp/e3mod")
import e3_decoder as E3
_t = time.time(); _c = E3.curves_from_prob(np.zeros((50, 50), np.uint8) + 200, np.zeros((50, 50, 3), np.uint8))
print(f"[E4b] E3 decoder ready (compile {time.time() - _t:.1f} s), defaults:", {k: E3.DEFAULTS[k] for k in ("THRESHOLD", "ACCEPT", "DX_BASE", "MIN_TRACK")}, flush=True)
VAL_PROB_DIR = "/kaggle/working/val_prob"; VAL_PROB_MAX_TOTAL = 15e9   # [E4b]

def save_val_prob(prob, wid, bbox, n_wells):
    """[E4b] uint8 prob map -> VAL_PROB_DIR/<id>.npz (savez_compressed). Full map, unless the projected total for all
    validation wells (this map's size x n_wells) is above ~15 GB: then only the zone bbox, with its offset (x0, y0)."""
    import io
    os.makedirs(VAL_PROB_DIR, exist_ok=True); H, W = prob.shape
    b = io.BytesIO(); np.savez_compressed(b, prob=prob, offset=np.array([0, 0]), shape=np.array([H, W])); mode = "full"
    if b.tell() * n_wells > VAL_PROB_MAX_TOTAL and bbox is not None:
        x0, y0, x1, y1 = bbox; x0, y0 = max(0, int(x0)), max(0, int(y0)); x1, y1 = min(W, int(np.ceil(x1)) + 1), min(H, int(np.ceil(y1)) + 1)
        b = io.BytesIO(); np.savez_compressed(b, prob=prob[y0:y1, x0:x1], offset=np.array([x0, y0]), shape=np.array([H, W])); mode = "zone"
    open(f"{VAL_PROB_DIR}/{wid}.npz", "wb").write(b.getvalue())
    return b.tell(), mode

def post(args):''')
s = rep(s, '''    path, prob_path = args
    image = np.asarray(Image.open(path).convert("RGB")); prob = np.load(prob_path); os.remove(prob_path)
    return json.dumps(curves_from_mask(prob >= int(THRESHOLD * 255), image), separators=(",", ":"))''',
'''    path, prob_path, ex = args if len(args) == 3 else (*args, None)
    image = np.asarray(Image.open(path).convert("RGB")); prob = np.load(prob_path); os.remove(prob_path)
    t = time.time(); e3 = json.dumps(E3.curves_from_prob(prob, image), separators=(",", ":")); t_e3 = time.time() - t   # [E4b] E3 decoder (submission)
    if ex is None: return e3
    t = time.time(); host = json.dumps(curves_from_mask(prob >= int(THRESHOLD * 255), image), separators=(",", ":")); t_host = time.time() - t   # [E4b] host linking (validation only, for comparison)
    nbytes, mode = save_val_prob(prob, ex["id"], ex["bbox"], ex["n"])   # [E4b] validation prob maps for CPU re-tuning
    return dict(e3=e3, host=host, t_e3=t_e3, t_host=t_host, nbytes=nbytes, mode=mode, rows=prob.shape[0])''')
cells[6]["source"] = s

s = src(12)
s = rep(s, "def trace_many(paths):", "def trace_many(paths, extra=None):   # [E4b] extra: {path: dict} for validation wells (host score + saved prob map)")
s = rep(s, "waiting.append((p, POOL.apply_async(post, ((p, f.result()),))))", "waiting.append((p, POOL.apply_async(post, ((p, f.result(), (extra or {}).get(p)),))))")
cells[12]["source"] = s

s = src(14)
s = rep(s, '''    sub_val = pd.DataFrame({"id": val["id"], "curves": trace_many([f"{find('train_images_b12')}/{i}.tif" for i in val["id"]])})''',
'''    # [E4b] validation wells: E3 decoder (as the submission) and host linking (THRESHOLD 0.35, dx base 60) on the same prob maps;
    # every map is saved to /kaggle/working/val_prob/<id>.npz (zone bbox + offset only if the projected total is above ~15 GB)
    def _bbox(z):
        z = np.asarray(json.loads(z), float).reshape(-1, 4)
        return (z[:, 0].min(), z[:, 1].min(), z[:, 2].max(), z[:, 3].max()) if len(z) else None
    vpaths = [f"{find('train_images_b12')}/{i}.tif" for i in val["id"]]
    res = trace_many(vpaths, {p: dict(id=i, bbox=_bbox(z), n=len(val)) for p, i, z in zip(vpaths, val["id"], val["zone"])})
    res = [r if isinstance(r, dict) else dict(e3=r, host="[]", t_e3=0.0, t_host=0.0, nbytes=0, mode="failed", rows=0) for r in res]
    sub_val = pd.DataFrame({"id": val["id"], "curves": [r["e3"] for r in res]})
    sub_host = pd.DataFrame({"id": val["id"], "curves": [r["host"] for r in res]})''')
s = rep(s, '''    try: print("validation score (Curve-PQ, windows of 1600 rows): %.4f" % metric.score(val, sub_val, "id"))
    except Exception as e: print("[E1v3-fix] validation scoring failed, going on to the test set:", repr(e)[:300], flush=True)''',
'''    for name, sub in (("E3 decoder (submission)", sub_val), ("host linking (THR 0.35, dx 60)", sub_host)):   # [E4b] both scores
        try: print(f"[E4b] validation score {name}: %.4f (Curve-PQ, windows of 1600 rows, {len(val)} b12 wells)" % metric.score(val, sub, "id"), flush=True)
        except Exception as e: print(f"[E1v3-fix] validation scoring ({name}) failed, going on:", repr(e)[:300], flush=True)
    if hasattr(metric, "score_per_well"):                                                       # [E4b] per-well detail if the metric has it
        try:
            for name, sub in (("e3", sub_val), ("host", sub_host)):
                det = metric.score_per_well(val[["id", "curves", "zone", "Usage"]], sub, "id", details=True)
                d = pd.DataFrame([(w,) + tuple(det[w]) for w in val["id"] if det.get(w) is not None], columns=["id", "score", "pairs", "missed", "spurious"])
                d.to_csv(f"val_per_well_{name}.csv", index=False)
                print(f"[E4b] b12 {name}: score {d.score.mean():.4f} | pairs {d.pairs.mean():.2f} missed {d.missed.mean():.2f} spurious {d.spurious.mean():.2f}", flush=True)
        except Exception as e: print("[E4b] per-well scoring skipped:", repr(e)[:200], flush=True)
    _ok = [r for r in res if r["mode"] != "failed"]
    print(f"[E4b] decode CPU s/well: E3 {np.mean([r['t_e3'] for r in _ok] or [0]):.1f} (max {max([r['t_e3'] for r in _ok] or [0]):.1f}), "
          f"host {np.mean([r['t_host'] for r in _ok] or [0]):.1f} (max {max([r['t_host'] for r in _ok] or [0]):.1f})", flush=True)
    print(f"[E4b] val prob maps: {len(_ok)} saved in {VAL_PROB_DIR}, total {sum(r['nbytes'] for r in res) / 1e6:.1f} MB "
          f"(modes {pd.Series([r['mode'] for r in res]).value_counts().to_dict()}), mean {np.mean([r['nbytes'] for r in _ok] or [0]) / 1e6:.1f} MB/well", flush=True)''')
cells[14]["source"] = s
s = src(16)
s = rep(s, "with flip TTA)\")", "with flip TTA, [E4b] E3 decoder)\")")
cells[16]["source"] = s

cells[0]["source"] = ("# Experiment 4: pretrained-encoder U-Net (smp, imagenet)\nBase: E1 full_11h50. `[E4]` changes: smp Unet (tu-tf_efficientnetv2_s, imagenet mean/std, AdamW+OneCycle LR 7e-4, BS 48), "
  "binary/palette/grayscale augmentation (test has 37% binary/palette scans), RAM fix (maxtasksperchild=50, cgroup RAM per epoch, fadvise DONTNEED on old crop files), "
  "EPOCHS sized for ~9 h, flip TTA at inference, THRESHOLD 0.35 and linking dx base 60 (Experiment 2).\n\n"
  "`[E4b]`: the submission uses the Experiment 3 decoder (`curves_from_prob`, E3 defaults); validation also logs the host linking score "
  "on the same maps and saves the validation prob maps to `/kaggle/working/val_prob/<id>.npz`.\n\n" + src(0))
for c in cells:
    if c["cell_type"] == "code": c["outputs"] = []; c["execution_count"] = None

def write(nb, d, name, kid, title):
    for c in nb["cells"]:
        if c["cell_type"] == "code": ast.parse("".join(c["source"]))
    txt = json.dumps(nb, indent=1, ensure_ascii=False); json.loads(txt)
    open(d + name, "w", encoding="utf8").write(txt)
    md = {"id": kid, "title": title, "code_file": name, "language": "python", "kernel_type": "notebook", "is_private": True,
          "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
          "dataset_sources": ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"], "competition_sources": [], "kernel_sources": []}
    open(d + "kernel-metadata.json", "w").write(json.dumps(md, indent=1))
EP = sys.argv[1]
full = copy.deepcopy(base); full["cells"] = copy.deepcopy(cells)
full["cells"][2]["source"] = full["cells"][2]["source"].replace("__EPOCHS__", EP)
write(full, OUT, "e4-pretrained-encoder.ipynb", "foysalemonshanto/rogii2-e4-pretrained-encoder", "rogii2-e4-pretrained-encoder")
sm = copy.deepcopy(full)
sm["cells"][2]["source"] = '# [E4-smoke] small settings override the env defaults\nimport os\nos.environ.update(TRAIN_WELLS="100", EPOCHS="3", VAL_WELLS="5", TEST_LIMIT="5")\n' + sm["cells"][2]["source"]
write(sm, OUT + "smoke_gpu/", "e4-smoke.ipynb", "foysalemonshanto/rogii2-e4-smoke", "rogii2-e4-smoke")
print("ok: JSON valid, all code cells parse")
