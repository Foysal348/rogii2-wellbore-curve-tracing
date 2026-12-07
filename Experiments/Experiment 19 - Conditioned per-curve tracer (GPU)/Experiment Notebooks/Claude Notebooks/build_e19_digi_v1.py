# E19 conditioned per-curve tracer = ECG 7th place (Bartley, PhysioNet-Competition) digi model + digi_5ch input, on the E16 notebook.
# Rule: donor code verbatim (written into donor/src/ inside the kernel); only forced changes, marked [E19-ADAPT n]:
#  1. input: donor 5 ch = RGB + target-lead proba + max(other leads proba) -> RGB + target-curve guide + max(other curves) (1-px GT
#     lines in training; our decoder chains at inference). Guide corrupted (chunks dropped / truncated) because decoder chains are broken.
#  2. axes: donor time = image width, amplitude = height -> crop transposed: our rows = width (time), x = height (amplitude).
#  3. target: donor signal resampled to 2 x width -> x of the target curve per row, (x + 0.5) / C, each row repeated 2x; rows without
#     the curve = -100 (donor L1Loss ignore_index). Loss: donor src.losses.L1Loss instead of SNRLossV2 (SNR removes the offset; the
#     metric needs absolute x). vflip: donor sig * -1 -> x -> 1 - x.
#  4. crops: E16 sampler (E13 test-like renders, b12, decoy, zone), 512 x 512, every crop positive (needs a target curve).
#     Donor random centre-crop (needs the donor resize) not used.
#  5. loop: E11/E16 harness (memmap epochs, 2 x T4 DataParallel, time guard); donor optimizer timm Muon lr 1e-4 ns 3, ConstantDecayLR
#     warmup 100, grad clip 1.0, AMP, EMA (lucidrains, donor ema_cfg), best by val L1 of the EMA weights.
# Usage: python build_e19.py [smoke]
import os, sys, json, importlib.util, glob
ARGS = sys.argv[1:]; SMOKE = "smoke" in ARGS
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
EX = os.path.normpath(os.path.join(HERE, "..", "..", "..")) + "/"
DON = os.path.normpath(EX + "../Resources/ECG_digitization_code/PhysioNet-Competition") + "/"
E16 = EX + "Experiment 16 - E11 + test-like data + EMA (GPU)/Experiment Notebooks/Claude Notebooks/"

# E16 cells (build_e16 builds them; it also rewrites its own kernel folder with identical content)
_argv = sys.argv; sys.argv = [E16 + "build_e16.py"] + (["smoke"] if SMOKE else [])
spec = importlib.util.spec_from_file_location("b16", E16 + "build_e16.py"); b16 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b16)
sys.argv = _argv; bd = b16.bd; c = b16.c

def S(i): return c[i]["source"] if isinstance(c[i]["source"], str) else "".join(c[i]["source"])
def R(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90]); return s.replace(a, b)

# ---- cell 2: every crop positive
s = S(2)
s = R(s, 'int(os.environ.get("TRAIN_WELLS", 250)), 32, 23', 'int(os.environ.get("TRAIN_WELLS", 250)), 32, 32   # [E19-ADAPT 4] every crop positive')
s = R(s, 'E6_RUN, E6_SEED = "E11", 0', 'E6_RUN, E6_SEED = "E19", 0')
if SMOKE: s = R(s, 'GUARD_H="0.6"', 'GUARD_H="1.5"')   # [E19-fix2] smoke: room for setup + 3 epochs (timing is the point of the smoke)
if not SMOKE: s = R(s, 'EPOCHS = int(os.environ.get("EPOCHS", 95))', 'EPOCHS = int(os.environ.get("EPOCHS", 75))   # [E19] smoke 520 s/epoch -> 75 x 520 s = 10.8 h + setup < 11.6 h guard')
c[2]["source"] = s

# ---- cell 6: tracer label (bits: 1 target line, 2 guide, 4 others) instead of the thin-GT label
TRACER = '''
# [E19-ADAPT 1] tracer label of one crop, uint8 bits: 1 = target curve (1-px GT line, gives x per row), 2 = guide (target, corrupted
# like a broken decoder chain), 4 = all other GT curves (donor: max of the other leads). No usable curve -> 0 (all rows ignored).
E19_MIN_ROWS = C // 4
def tracer_label(G, y0, x0, h, w, rng):
    cand = []
    for k, r in enumerate(G):
        ly, lx = _vis_rows(r, y0, h); ok = (lx - x0 >= 0) & (lx - x0 <= w - 1)
        if ok.sum() >= E19_MIN_ROWS: cand.append(k)
    out = np.zeros((h, w), np.uint8)
    if not cand: return out
    k = cand[int(rng.integers(len(cand)))]
    tgt = thin_mask([G[k]], y0, x0, h, w)
    oth = thin_mask([r for j, r in enumerate(G) if j != k], y0, x0, h, w)
    gd = tgt.copy(); rows = np.flatnonzero(tgt.any(1))
    if len(rows):
        a, b = int(rows[0]), int(rows[-1]) + 1
        if rng.random() < 0.5:                                          # truncated chain: only a part of the visible span
            L = b - a; s_ = int(rng.integers(0, max(1, L // 2))); e_ = int(rng.integers(min(L, s_ + max(16, L // 4)), L + 1))
            gd[:a + s_] = 0; gd[a + e_:] = 0
        p_drop = rng.uniform(0.0, 0.5); y = a                           # broken chain: chunks of 16..160 rows dropped
        while y < b:
            n = int(rng.integers(16, 161))
            if rng.random() < p_drop: gd[y:y + n] = 0
            y += n
        if not gd.any(): gd[a:b] = tgt[a:b]
    out |= tgt; out |= gd * 2; out |= oth * 4
    return out
def crops_of(wid, ep=0):
'''
s = S(6)
s = R(s, "def crops_of(wid, ep=0):\n", TRACER.lstrip("\n"))
s = R(s, "        ys_[t, :h, :w_] = thin_mask(G, y0, x0, h, w_)", "        ys_[t, :h, :w_] = tracer_label(G, y0, x0, h, w_, drng)   # [E19-ADAPT 1]")
c[6]["source"] = s

# ---- cell 10: donor model / loss / optimizer / EMA on the E11 loop
FILES = sorted(set(glob.glob(DON + "src/models/layers/*.py") + glob.glob(DON + "src/losses/*.py") + glob.glob(DON + "src/optim/*.py")
                   + [DON + p for p in ("src/__init__.py", "src/models/__init__.py", "src/models/_base.py", "src/models/digi.py",
                                        "src/models/ema.py", "src/utils/__init__.py", "src/utils/torch.py", "src/augs/albu.py",
                                        "src/configs/__init__.py", "src/configs/_base.py", "src/configs/digi_5nano.py")]))
FILES = [(os.path.relpath(f, DON).replace("\\\\", "/").replace("\\", "/"), open(f, encoding="utf8").read()) for f in FILES if os.path.exists(f)]
if not any(r == "src/augs/__init__.py" for r, _ in FILES): FILES.append(("src/augs/__init__.py", ""))

CELL10 = bd.writer(FILES) + '''
# ECG 7th place (PhysioNet-Competition, Bartley): digi Net (maxxvitv2_nano 5 ch -> mean over height -> UnetDecoder1d -> head x2)
from types import SimpleNamespace
for _m in ("monai", "albumentations"):
    try: __import__(_m)
    except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", _m], check=False)
import importlib.util as _iu                                  # [E19-fix1] check for timm Muon BEFORE timm is imported (an upgrade after import has no effect)
_ts = _iu.find_spec("timm")
if _ts is None or not os.path.exists(os.path.join(os.path.dirname(_ts.origin), "optim", "muon.py")):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=False)
assert "timm" not in sys.modules or hasattr(sys.modules["timm"], "__version__")
import timm, timm.optim; assert hasattr(timm.optim, "Muon"), f"timm {timm.__version__} has no Muon"
print("[E19] timm", timm.__version__, flush=True)
from src.configs.digi_5nano import cfg
from src.models.digi import Net
from src.models.ema import EMA
from src.optim.utils import get_optimizer, get_scheduler
from src.augs.albu import color_transforms
cfg.albu_cfg.resize = (C, C)                                  # [E19-ADAPT 4] 512 x 512 crops (donor staged resize of ECG pages)
cfg.loss_type = "src.losses.L1Loss"; cfg.loss_cfg = SimpleNamespace(ignore_index=-100.0)   # [E19-ADAPT 3]
cfg.compile = False                                           # DataParallel harness (no compile)
print(f"[DONOR] encoder {cfg.encoder_cfg.name} ch {cfg.encoder_cfg.n_channels} pool {cfg.pool_type} | opt {cfg.optimizer} {vars(cfg.optimizer_cfg)} | "
      f"sched {cfg.scheduler} {vars(cfg.scheduler_cfg)} | ema {vars(cfg.ema_cfg)} | clip {cfg.grad_clip} | flips h {cfg.hflip_p} v {cfg.vflip_p}", flush=True)
from torch.utils.data import Dataset, DataLoader
_ct = color_transforms(p=0.5)
def tracer_item(img, msk, train):
    """[E19-ADAPT 1-3] crop (C, C, 3) uint8 + label bits -> donor input (5, x, rows) uint8 and target (2 * rows) float"""
    if train: img = _ct(image=np.ascontiguousarray(img))["image"]            # donor: colour transforms on the 3 RGB channels
    t = (msk & 1) > 0; cnt = t.sum(1)
    xr = np.where(cnt > 0, (t * (np.arange(C) + 0.5)[None]).sum(1) / np.maximum(cnt, 1) / C, -100.0).astype(np.float32)
    x5 = np.concatenate([img, ((msk & 2) > 0)[..., None] * np.uint8(255), ((msk & 4) > 0)[..., None] * np.uint8(255)], 2)
    x5 = x5.transpose(2, 1, 0)                                   # [E19-ADAPT 2] (ch, x, rows): rows = donor time axis (width)
    y = np.repeat(xr, 2)                                         # donor target length = 2 x width
    if train and np.random.random() < cfg.hflip_p: x5, y = x5[:, :, ::-1], y[::-1]                   # donor hflip (time)
    if train and np.random.random() < cfg.vflip_p: x5 = x5[:, ::-1]; y = np.where(y > -50, 1 - y, y)   # donor vflip: sig * -1 -> 1 - x
    return torch.from_numpy(np.ascontiguousarray(x5)), torch.from_numpy(np.ascontiguousarray(y))
class CropDS(Dataset):
    def __init__(s, X, Y, train): s.X, s.Y, s.train = X, Y, train
    def __len__(s): return len(s.X)
    def __getitem__(s, i):
        a, b = tracer_item(np.array(s.X[i]), np.array(s.Y[i]), s.train); return {"input": a, "target": b}
''' + bd.COMMON_LOOP_HEAD.split("# [DONOR-ADAPT 5]")[1].split("class LossWrap")[0].replace(
    " 2 x T4: DataParallel over a wrapper that returns the donor loss per replica (E7 DPPool = persistent threads)\n", "# [DONOR-ADAPT 5] 2 x T4: DataParallel (E7 DPPool)\n", 1) + '''
class LossWrap(nn.Module):
    """donor loss per replica (train: Net computes it; eval: same loss_fn on the logits) + share of rows within 4 px"""
    def __init__(s, m): super().__init__(); s.m = m; s.lf = m.loss_fn
    def forward(s, inp, tgt):
        with torch.autocast("cuda", dtype=torch.float16):
            x = inp.float() / 255.0                                  # donor: crop / 255
            if s.m.training: out = s.m({"input": x, "target": tgt}); p, l = out["logits"], out["loss"]
            else: p = s.m(x); l = s.lf(p.float(), tgt)
        m = tgt > -50; hit = ((p.float() - tgt).abs() * C <= 4) & m
        return torch.stack([torch.nan_to_num(l.float(), 0.0), hit.sum().float(), m.sum().float()]).reshape(1, 3)
dev = "cuda:0"; GPUS = list(range(torch.cuda.device_count())); amp = torch.float16
net = Net(cfg).to(dev)
print(f"[DONOR] digi Net: {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters", flush=True)
class InferWrap(nn.Module):                                      # stub for COMMON_TAIL (tracer inference is a separate kernel)
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return s.m(x)
model = DPPool(LossWrap(net), device_ids=GPUS) if len(GPUS) > 1 else LossWrap(net)
def pick_bs(cands):
    if os.environ.get("BS"): return int(os.environ["BS"])
    for b in cands:
        try:
            net.train(); l = model(torch.full((b, 5, C, C), 255, device=dev, dtype=torch.uint8), torch.rand(b, 2 * C, device=dev))[:, 0].mean(); l.backward()
            net.zero_grad(set_to_none=True); del l; torch.cuda.synchronize()
            print(f"[DONOR] batch {b}: fits, GPU peak {max(torch.cuda.max_memory_allocated(g) for g in GPUS) / 1e9:.1f} GB", flush=True)
            for g in GPUS: torch.cuda.reset_peak_memory_stats(g)
            torch.cuda.empty_cache(); return b
        except torch.cuda.OutOfMemoryError:
            net.zero_grad(set_to_none=True); torch.cuda.empty_cache(); print(f"[DONOR] batch {b}: out of GPU memory", flush=True)
    raise RuntimeError("no batch size fits")
BS = pick_bs([48, 32, 24, 16])                                    # donor 16 x (320 x 1248) = 6.4 Mpx; 24 crops of 512^2 = 6.3 Mpx
NUM_WORKERS = 4
steps_per_epoch = (TRAIN_WELLS * CROPS) // BS
optimizer = opt = get_optimizer(net, cfg)                         # donor: timm Muon
scheduler = get_scheduler(optimizer, cfg, n_steps=steps_per_epoch * EPOCHS)
scaler = torch.amp.GradScaler('cuda')
ema = EMA(net, **vars(cfg.ema_cfg)) if cfg.ema else None          # donor ema_cfg
''' + bd.GUARD_VARS + '''
_vx, _vy = [], []; _vsel = E6_VAL.iloc[:int(os.environ.get("E7_VAL_N", 0)) or None]
for _p in sorted(set(_vsel["part"])): _gt_cache((_p, list(_vsel["id"][_vsel["part"] == _p])))
for _w, _p in zip(_vsel["id"], _vsel["part"]):
    PART_OF[_w] = _p; _a, _b = crops_of(_w, 999); _vx.append(_a[:8]); _vy.append(_b[:8]); del PART_OF[_w]
VX, VY = np.concatenate(_vx), np.concatenate(_vy); del _vx, _vy
val_loader = DataLoader(CropDS(VX, VY, False), batch_size=BS, shuffle=False, num_workers=2, pin_memory=True)
print(f"[DONOR] val crops {len(VX)} ({int(((VY & 1) > 0).any((1, 2)).sum())} with a target) from {len(VX) // 8} validation wells", flush=True)
def evaluate(mdl):
    mdl.eval(); r = torch.zeros(3)
    with torch.no_grad():
        for batch in val_loader: r += mdl(batch["input"].to(dev), batch["target"].to(dev)).sum(0).cpu()
    n = max(1, len(val_loader)); return r[0].item() / (n * max(1, len(GPUS))), r[1].item() / max(1, r[2].item())
best_loss = float('inf'); os.makedirs("checkpoints", exist_ok=True); START_EP = 0
ema_model = (DPPool(LossWrap(ema.ema_model), device_ids=GPUS) if len(GPUS) > 1 else LossWrap(ema.ema_model)) if ema is not None else None
nxt = POOL.map_async(crops_into, fill_jobs((START_EP + 1) % 2, EPOCH_IDS[START_EP + 1], START_EP + 1), chunksize=4) if START_EP + 1 < EPOCHS else None
for ep in range(START_EP, EPOCHS):
    t_ep = time.time()''' + bd.COMMON_EPOCH_SWAP.replace("CropDS(Xtr, Ytr, TRAIN_TF)", "CropDS(Xtr, Ytr, True)") + '''
    # ---- donor train loop (train_digi.py): AMP, unscale + clip 1.0, scaler step, scheduler step, EMA update
    model.train(); total_loss = 0; n_b = 0; hits = 0; rows_ = 0
    for batch_idx, batch in enumerate(train_loader):
        if batch_idx >= steps_per_epoch: break
        r = model(batch["input"].to(dev, non_blocking=True), batch["target"].to(dev, non_blocking=True)); loss = r[:, 0].mean()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); scheduler.step()
        if ema is not None: ema.update()
        total_loss += loss.item(); n_b += 1; hits += r[:, 1].sum().item(); rows_ += r[:, 2].sum().item()
        if batch_idx % 100 == 0: print(f"    step {batch_idx}/{steps_per_epoch} L1 {total_loss / n_b:.4f} within4px {hits / max(1, rows_):.3f} ({time.time() - t_ep:.0f} s)", flush=True)
    tr_loss = total_loss / max(1, n_b); del train_loader
    val_loss, val_hit = evaluate(model); VAL_MSG = f" | val L1 {val_loss:.4f} within4px {val_hit:.3f}"
    if ema_model is not None:
        ve, vh = evaluate(ema_model); VAL_MSG += f" | ema L1 {ve:.4f} within4px {vh:.3f}"
    else: ve = val_loss
    if ve < best_loss:
        best_loss = ve; torch.save({'epoch': ep, 'state_dict': (ema.ema_model if ema is not None else net).state_dict(), 'best_loss': best_loss}, "checkpoints/best.pth"); VAL_MSG += " (best)"
    VAL_MSG += f" | rendered bin {E16_RENDERED[0].value} pal {E16_RENDERED[1].value} | decoys {E6_DECOY[1].value}/{E6_DECOY[0].value}"
    if (ep + 1) % 5 == 0: torch.save({'epoch': ep, 'state_dict': net.state_dict(), 'ema': ema.ema_model.state_dict() if ema is not None else None}, f"checkpoints/epoch_{ep:04d}.pth")
''' + bd.COMMON_EPOCH_END + '''
torch.save({'epoch': ep, 'state_dict': net.state_dict()}, "checkpoints/last.pth")
if ema is not None: torch.save({'epoch': ep, 'state_dict': ema.ema_model.state_dict()}, "checkpoints/last_ema.pth")
net.eval()''' + bd.COMMON_TAIL
c[10]["source"] = CELL10
c[9]["source"] = "## 4. E19 tracer: ECG 7th place digi model (donor/src verbatim), forced changes marked [E19-ADAPT n]\n"
c[11]["source"] = '''SUMMARY = dict(run=E6_RUN, epochs=EPOCHS, done=len(E6_EPOCH_T), stopped=E7_STOPPED, bs=BS, steps_per_epoch=steps_per_epoch,
               epoch_s=[round(t, 1) for t in E6_EPOCH_T], loss=[round(l, 4) for l in E6_LOSS], train_h=E6_TRAIN_H, best_loss=best_loss)
json.dump(SUMMARY, open("train_summary.json", "w"), indent=1, default=float)
print(f"[E19] done: {SUMMARY['done']} epochs, mean epoch {np.mean(E6_EPOCH_T[1:] or E6_EPOCH_T):.0f} s, train {E6_TRAIN_H:.2f} h", flush=True)
'''
c[0]["source"] = "# E19 tracer train" + (" (SMOKE)" if SMOKE else "") + ": ECG 7th place digi (5 ch: RGB + guide + others) on the E16 data (test-like renders)\n"
slug = "rogii2-e19-train" + ("-smoke" if SMOKE else "")
bd.write(c, HERE, slug)
print("built", slug, "| donor files", len(FILES))
