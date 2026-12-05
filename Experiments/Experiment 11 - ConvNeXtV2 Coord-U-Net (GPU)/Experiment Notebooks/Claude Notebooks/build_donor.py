# E11 / E12 builder: donor training code (ECG 3rd place ConvNeXtV2 Coord-U-Net / ECG 14th place HRNet-W48 Coord-U-Net)
# on the E7 notebook. Rule: the donor source stays the same; only what this competition forces is changed.
#
# Kept from E7 (competition-specific, already proven on Kaggle): data reading, train/val split (90 val wells held out),
#   crop sampler + memmap epochs + RAM fixes, E3 final decoder, validation with the competition metric, test + submission.
# Taken from the donor, files written verbatim into donor/ inside the kernel: model, decoder, loss (BCE pos_weight 10
#   inside the model), optimizer, scheduler, AMP, augmentation, (E12) grad clip 1.0 + EMA 0.999, (E11) best-by-val-loss.
# Forced changes (each marked [DONOR-ADAPT] in the notebook):
#   1. dataset: our wells instead of ECG pages -> crops from E7's sampler; label = 1-px GT line (E7 thin GT, = donor
#      pixel_thickness 1). Crop 512 (wells are up to ~100k rows, a whole page does not fit), 16 crops/well.
#   2. output channels 4 (ECG leads) -> 1 (curve). E11: cfg.num_output_channels = 1; E12: pixel_out Conv2d(32, 4) -> (32, 1).
#   3. E12 only: segment-aware augmentation off (ECG segment ids do not exist here); the base ECGAugmentation runs with the
#      donor yaml values. E11: albumentations pipeline verbatim (incl. its flips).
#   4. epochs / batch: an "epoch" = 500 fresh wells x 16 crops (E7). Batch in pixels close to the donor (E11 2 pages,
#      E12 1 page of 1696x4352 = 7.4 Mpx): E11 BS 28, E12 BS 14 crops of 512^2; epochs set to fit 12 h (from the smoke run).
#   5. 2 x T4: nn.DataParallel (E7 DPPool) instead of the donor's single GPU / DDP; the loss of the replicas is averaged.
#   6. E11: E7 decoy (S1), photometric (S7), scan_aug removed (not donor). E12: same.
#   7. Per-step train metrics of the donor loop are not computed (logging only, 30 MB GPU->CPU per step).
#   8. inference: E7 predict() calls the model on 0..1 floats and wants logits -> a wrapper gives the donor model 0..255
#      ('image' as in the donor) and returns logits (E11: logit of the donor's sigmoid output; E12: donor 'pixel_logit').
import os, sys, json, copy, ast, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
R = "D:/Machine Learning 1 Year Challenge/Kaggle/ROGII Wellbore curves recognition/Experiments/"
E7_DIR = R + "Experiment 7 - Full run (S1+S5+S7, final decoder)/Experiment Notebooks/Claude Notebooks/"
sys.path.insert(0, E7_DIR)
_spec = importlib.util.spec_from_file_location("build_e7", E7_DIR + "build_e7.py"); B7 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B7)
B6 = B7.B6; src, setsrc, rep, edit = B6.src, B6.setsrc, B6.rep, B6.edit
E11_RES = R + "Experiment 11 - ConvNeXtV2 Coord-U-Net (GPU)/Resources/run1_convnextv2_ecg3rd/"
E12_RES = R + "Experiment 12 - HRNet-W48 Coord-U-Net (GPU)/Resources/run2_hrnet_coord_ecg14th/"
E12_HERE = R + "Experiment 12 - HRNet-W48 Coord-U-Net (GPU)/Experiment Notebooks/Claude Notebooks/"


def read(p): return open(p, encoding="utf8").read()


def writer(files):
    """code that writes the donor files verbatim into ./donor/ (json-escaped strings)"""
    out = "# [DONOR] donor source files, written verbatim (forced edits are applied below and printed)\nimport os\n"
    for rel, txt in files:
        out += f"os.makedirs(os.path.dirname('donor/{rel}') or 'donor', exist_ok=True); open('donor/{rel}', 'w').write({json.dumps(txt)})\n"
    return out + "sys.path.insert(0, os.path.abspath('donor'))\n"


COMMON_LOOP_HEAD = '''
# [DONOR-ADAPT 1] dataset: E7 crop memmaps (fresh wells every epoch) -> donor batch dict {'image': uint8 CHW, 'pixel': float 1HW}
from torch.utils.data import Dataset, DataLoader
class CropDS(Dataset):
    def __init__(s, X, Y, tf): s.X, s.Y, s.tf = X, Y, tf
    def __len__(s): return len(s.X)
    def __getitem__(s, i):
        img, msk = np.array(s.X[i]), np.array(s.Y[i])[..., None].astype(np.float32)
        img, msk = s.tf(img, msk)
        return {"image": torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).byte(),
                "pixel": torch.from_numpy(np.ascontiguousarray(msk.transpose(2, 0, 1))).float()}
# [DONOR-ADAPT 5] 2 x T4: DataParallel over a wrapper that returns the donor loss per replica (E7 DPPool = persistent threads)
from concurrent.futures import ThreadPoolExecutor
class DPPool(nn.DataParallel):
    def parallel_apply(self, replicas, inputs, kwargs):
        devs = self.device_ids[:len(replicas)]
        if "_ex" not in self.__dict__: self.__dict__["_ex"] = ThreadPoolExecutor(len(self.device_ids))
        streams = [torch.cuda.current_stream(d) for d in devs]; grad = torch.is_grad_enabled()
        def run(i):
            torch.set_grad_enabled(grad); x = inputs[i]; kw = kwargs[i] if kwargs else {}
            with torch.cuda.device(devs[i]), torch.cuda.stream(streams[i]):
                return replicas[i](*(x if isinstance(x, (list, tuple)) else (x,)), **kw)
        return list(self.__dict__["_ex"].map(run, range(len(replicas))))
class LossWrap(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, image, pixel):
        with torch.autocast("cuda", dtype=torch.float16):           # donor: AMP fp16 (autocast does not follow DataParallel threads)
            return s.m({"image": image, "pixel": pixel})["pixel_loss"].float().reshape(1)
dev = "cuda:0"; GPUS = list(range(torch.cuda.device_count())); amp = torch.float16
def pick_bs(cands):
    """largest batch (crops of 512^2, split over the GPUs) whose forward + backward fits; env BS overrides"""
    if os.environ.get("BS"): return int(os.environ["BS"])
    for b in cands:
        try:
            l = model(torch.full((b, 3, C, C), 255.0, device=dev), torch.zeros(b, 1, C, C, device=dev)).mean(); l.backward()
            net.zero_grad(set_to_none=True); del l; torch.cuda.synchronize()
            print(f"[DONOR] batch {b}: fits, GPU peak {max(torch.cuda.max_memory_allocated(g) for g in GPUS) / 1e9:.1f} GB", flush=True)
            for g in GPUS: torch.cuda.reset_peak_memory_stats(g)
            torch.cuda.empty_cache(); return b
        except torch.cuda.OutOfMemoryError:
            net.zero_grad(set_to_none=True); torch.cuda.empty_cache(); print(f"[DONOR] batch {b}: out of GPU memory", flush=True)
    raise RuntimeError("no batch size fits")
'''

COMMON_EPOCH_SWAP = '''
    if ep > START_EP:                                                  # [E7] this epoch's fresh crops (prefetched in the workers)
        tw = time.time(); nxt.get(); del Xtr, Ytr; drop_cache((ep + 1) % 2); Xtr, Ytr = crop_buffer(ep % 2, len(EPOCH_IDS[ep]), "r")
        nxt = POOL.map_async(crops_into, fill_jobs((ep + 1) % 2, EPOCH_IDS[ep + 1], ep + 1), chunksize=4) if ep + 1 < EPOCHS else None
        print(f"  epoch {ep + 1}: fresh crops from {len(EPOCH_IDS[ep])} wells (waited {time.time() - tw:.0f} s)", flush=True)
    train_loader = DataLoader(CropDS(Xtr, Ytr, TRAIN_TF), batch_size=BS, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True,
                              drop_last=True, persistent_workers=False, prefetch_factor=2)
'''

COMMON_EPOCH_END = '''
    ep_time = time.time() - t_ep
    trim(); _m = mem_report(); E7_MEM.append(_m); E6_RAM.append(cgroup_mem()); E6_EPOCH_T.append(ep_time); E6_LOSS.append(tr_loss)
    print(f"epoch {ep + 1}/{EPOCHS} train loss {tr_loss:.4f}{VAL_MSG} lr {opt.param_groups[0]['lr']:.2e} | {ep_time:.0f} s | "
          f"GPU peak {max(torch.cuda.max_memory_allocated(g) for g in GPUS) / 1e9:.1f} GB | cgroup {_m['cg']:.2f} GB (anon {_m['cg_anon']:.2f}) "
          f"main {_m['main_anon']:.2f} workers {_m['workers_anon']:.2f} GB", flush=True)
    _need_s = ep_time + E7_N_VAL * E7_VAL_S + E7_N_TEST * E7_TEST_S   # [E7-fix] time guard: next epoch + validation + test
    if ep + 1 < EPOCHS and time.time() + _need_s > E7_GUARD_T:
        E7_STOPPED = ep + 1; print(f"WARNING time guard: training stopped after epoch {ep + 1}/{EPOCHS}", flush=True); break
E6_TRAIN_H = (time.time() - T_START) / 3600
_sl = np.polyfit(np.arange(len(E6_RAM)), E6_RAM, 1)[0] if len(E6_RAM) > 1 else float("nan")
def _slope(k):
    v = [m[k] for m in E7_MEM[1:]]
    return float(np.polyfit(np.arange(len(v)), v, 1)[0]) if len(v) > 1 else float("nan")
E7_SLOPES = {k: _slope(k) for k in ("cg", "cg_anon", "main_anon", "workers_anon")}
print("[E7-mem] slopes GB/epoch (from epoch 2): " + ", ".join(f"{k} {v:+.3f}" for k, v in E7_SLOPES.items()), flush=True)
if nxt is not None: nxt.wait()
'''

COMMON_TAIL = '''
import copy
del Xtr, Ytr; drop_cache(0); drop_cache(1); trim()
[os.remove(f) for f in sum(map(list, CROP_FILES), []) if os.path.exists(f)]
devices = [f"cuda:{g}" for g in GPUS] or ["cpu"]
nets = [copy.deepcopy(InferWrap(net)).to(d).eval() for d in devices]       # one copy per GPU, E7 predict() calls nets[k](x 0..1) -> logits
print(f"[DONOR] training done at {(time.time() - T_START) / 3600:.2f} h", flush=True)
'''

GUARD_VARS = '''E7_VAL_S, E7_TEST_S = float(os.environ.get("E7_VAL_S", 15.0)), float(os.environ.get("E7_TEST_S", 12.0))
E7_N_VAL = int(os.environ.get("E7_VAL_N", 0)) or len(E6_VAL); E7_N_TEST = min(len(TEST_MODES), TEST_LIMIT) if TEST_LIMIT else len(TEST_MODES)
E7_GUARD_T = T_START + float(os.environ.get("GUARD_H", 11 + 1 / 3)) * 3600; E7_STOPPED = None
E6_RAM, E6_EPOCH_T, E6_LOSS = [], [], []; START_EP = 0
'''


def train_cell_e11():
    files = [(r, read(E11_RES + r)) for r in ("models/__init__.py", "models/backbones.py", "models/decoders.py", "models/stage2_net.py",
                                              "configs/__init__.py", "configs/base.py", "configs/stage2.py",
                                              "utils/__init__.py", "utils/augmentation.py", "utils/common.py")]
    return writer(files) + '''
# ECG 3rd place (physionet-ecg-image-digitization-3rd-place): Stage2ConvNeXtV2 + CoordUnetDecoder, train.py recipe
try:
    import albumentations
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "albumentations"], check=False)
from configs.stage2 import Stage2ConvNeXtV2Config_4352x1696
from models.stage2_net import Stage2ConvNeXtV2
from utils.augmentation import get_train_augmentation
from utils.common import set_seed
cfg = Stage2ConvNeXtV2Config_4352x1696()
cfg.num_output_channels = 1                        # [DONOR-ADAPT 2] 4 ECG leads -> 1 curve channel
set_seed(cfg.seed)
torch.use_deterministic_algorithms(False); torch.backends.cudnn.deterministic = False   # [OPT] donor set_seed's deterministic kernels off: speed only, same recipe
print(f"[DONOR] cfg: backbone {cfg.backbone} coord {cfg.use_coord_conv} lr {cfg.learning_rate} wd {cfg.weight_decay} "
      f"pos_weight {cfg.pixel_pos_weight} amp {cfg.use_amp} | donor epochs {cfg.num_epochs}, batch {cfg.batch_size} pages", flush=True)
''' + COMMON_LOOP_HEAD + '''
net = Stage2ConvNeXtV2(cfg).to(dev)
print(f"[DONOR] Stage2ConvNeXtV2: {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters", flush=True)
class InferWrap(nn.Module):                         # [DONOR-ADAPT 8] E7 predict(): x 0..1 -> logits
    def __init__(s, m): super().__init__(); s.m = m; s.m.output_type = ["infer"]
    def forward(s, x): return torch.logit(s.m({"image": x * 255})["pixel"].float(), eps=1e-6)
_alb = get_train_augmentation(cfg)                   # donor albumentations pipeline, verbatim (incl. its h/v flips)
def TRAIN_TF(img, msk):
    a = _alb(image=img, mask=msk); return a["image"], a["mask"]
NUM_WORKERS = cfg.num_workers
model = DPPool(LossWrap(net), device_ids=GPUS) if len(GPUS) > 1 else LossWrap(net)
BS = pick_bs([56, 40, 28, 20, 14])                   # [DONOR-ADAPT 4] donor: 2 pages x 7.4 Mpx = 56 crops of 512^2; largest that fits 2 x T4
steps_per_epoch = (TRAIN_WELLS * CROPS) // BS
optimizer = opt = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.learning_rate, epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
                                                pct_start=0.05, anneal_strategy='cos', div_factor=25.0, final_div_factor=1000.0)
scaler = torch.amp.GradScaler('cuda') if cfg.use_amp else None
''' + GUARD_VARS + '''
# donor validate(): loss on held-out crops each epoch, best.pth = lowest val loss. Val crops: 8 per validation well, cut once.
_vx, _vy = [], []; _vsel = E6_VAL.iloc[:int(os.environ.get("E7_VAL_N", 0)) or None]
for _p in sorted(set(_vsel["part"])): _gt_cache((_p, list(_vsel["id"][_vsel["part"] == _p])))   # thin GT of the val wells (main process only,
for _w, _p in zip(_vsel["id"], _vsel["part"]):                                                  #  after the training wells were drawn)
    PART_OF[_w] = _p; _a, _b = crops_of(_w, 999); _vx.append(_a[:8]); _vy.append(_b[:8]); del PART_OF[_w]
VX, VY = np.concatenate(_vx), np.concatenate(_vy); del _vx, _vy
val_loader = DataLoader(CropDS(VX, VY, lambda i, m: (i, m)), batch_size=BS, shuffle=False, num_workers=2, pin_memory=True)
print(f"[DONOR] val crops {len(VX)} from {len(VX) // 8} validation wells", flush=True)
best_loss = float('inf'); os.makedirs("checkpoints", exist_ok=True); START_EP = 0
def save_state(ep):                                  # [OPT] full state every epoch (atomic): a dead kernel can resume
    torch.save(dict(model=net.state_dict(), opt=optimizer.state_dict(), sched=scheduler.state_dict(), scaler=scaler.state_dict(),
                    epoch=ep, best_loss=best_loss, epochs=EPOCHS, bs=BS, steps_per_epoch=steps_per_epoch), "checkpoints/state.pth.tmp")
    os.replace("checkpoints/state.pth.tmp", "checkpoints/state.pth")
if os.environ.get("RESUME"):                         # [OPT] resume: RESUME=<path of a state.pth>; same EPOCHS / BS required
    _st = torch.load(os.environ["RESUME"], map_location=dev); assert _st["epochs"] == EPOCHS and _st["bs"] == BS, "resume needs the same EPOCHS and BS"
    net.load_state_dict(_st["model"]); optimizer.load_state_dict(_st["opt"]); scheduler.load_state_dict(_st["sched"]); scaler.load_state_dict(_st["scaler"])
    START_EP, best_loss = _st["epoch"] + 1, _st["best_loss"]; print(f"[OPT] resumed after epoch {START_EP}", flush=True)
    if START_EP > 0:                                  # crops of the resume epoch into slot START_EP % 2
        POOL.map(crops_into, fill_jobs(START_EP % 2, EPOCH_IDS[START_EP], START_EP), chunksize=4); del Xtr, Ytr; Xtr, Ytr = crop_buffer(START_EP % 2, len(EPOCH_IDS[START_EP]), "r")
nxt = POOL.map_async(crops_into, fill_jobs((START_EP + 1) % 2, EPOCH_IDS[START_EP + 1], START_EP + 1), chunksize=4) if START_EP + 1 < EPOCHS else None
for ep in range(START_EP, EPOCHS):
    t_ep = time.time()''' + COMMON_EPOCH_SWAP + '''
    # ---- donor train_one_epoch (accumulation_steps 1)
    model.train(); total_loss = 0; n_b = 0
    optimizer.zero_grad()
    for batch_idx, batch in enumerate(train_loader):
        if batch_idx >= steps_per_epoch: break
        loss = model(batch["image"].to(dev, non_blocking=True), batch["pixel"].to(dev, non_blocking=True)).mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(); scheduler.step()
        total_loss += loss.item(); n_b += 1
        if batch_idx % 100 == 0: print(f"    step {batch_idx}/{steps_per_epoch} loss {total_loss / n_b:.4f} ({time.time() - t_ep:.0f} s)", flush=True)
    tr_loss = total_loss / max(1, n_b); del train_loader
    # ---- donor validate (loss)
    model.eval(); vl = 0; nv = 0
    with torch.no_grad():
        for batch in val_loader:
            vl += model(batch["image"].to(dev), batch["pixel"].to(dev)).mean().item(); nv += 1
    val_loss = vl / max(1, nv); VAL_MSG = f" | val loss {val_loss:.4f}"
    if val_loss < best_loss:
        best_loss = val_loss; torch.save({'epoch': ep, 'state_dict': net.state_dict(), 'best_loss': best_loss}, "checkpoints/best.pth")
        VAL_MSG += " (best)"
    if (ep + 1) % 5 == 0: torch.save({'epoch': ep, 'state_dict': net.state_dict()}, f"checkpoints/epoch_{ep:04d}.pth")   # [OPT] every 5th (disk)
    save_state(ep)''' + COMMON_EPOCH_END + '''
torch.save({'epoch': ep, 'state_dict': net.state_dict()}, "checkpoints/last.pth")
_ck = torch.load("checkpoints/best.pth", map_location=dev); net.load_state_dict(_ck['state_dict'])   # donor: best.pth for inference
print(f"[DONOR] inference weights: best.pth (epoch {_ck['epoch'] + 1}, val loss {_ck['best_loss']:.4f})", flush=True)
net.eval()''' + COMMON_TAIL


def train_cell_e12():
    s2 = read(E12_RES + "stage2_model.py")
    n_old = "self.pixel_out = nn.Conv2d(32, 4, kernel_size=1)  # Final prediction"
    assert s2.count(n_old) == 1
    s2 = s2.replace(n_old, "self.pixel_out = nn.Conv2d(32, 1, kernel_size=1)  # Final prediction   # [DONOR-ADAPT 2] 4 ECG leads -> 1 curve")
    files = [("stage2_model.py", s2), ("augmentations.py", read(E12_RES + "augmentations.py")), ("augmentation_cache.py", read(E12_RES + "augmentation_cache.py")),
             ("config_predictor.yaml", read(E12_RES + "config_predictor.yaml"))]
    return writer(files) + '''
# ECG 14th place (PhysioNet_Digitization_of_ECG_Images): stage2_model.Net (HRNet-W48 + MyCoordUnetDecoder + PixelShuffle + RGB-skip head),
# predictor_trainer.Stage2Trainer recipe with config_predictor.yaml (pixel BCE only, AdamW 1e-4 / wd 0.05, cosine per epoch,
# grad clip 1.0, EMA 0.999, GroupNorm, decoder dropout 0.1, AMP)
import yaml, random as _random
from stage2_model import Net
from augmentations import ECGAugmentation
C14 = yaml.safe_load(open("donor/config_predictor.yaml"))
print("[DONOR] yaml:", {k: C14[k] for k in ("lr", "weight_decay", "max_grad_norm", "use_ema", "ema_decay", "pixel_pos_weight", "norm_type",
                                            "gn_groups", "decoder_dropout", "checkpoint_mode", "epochs", "batch_size")}, flush=True)
''' + COMMON_LOOP_HEAD + '''
net = Net(pretrained=bool(C14["pretrained"]), norm_type=C14["norm_type"], gn_groups=int(C14["gn_groups"]),
          use_checkpointing=bool(C14["use_checkpointing"]), checkpoint_mode=os.environ.get("CKPT_MODE", C14["checkpoint_mode"]),
          checkpoint_ratio=float(C14["checkpoint_ratio"]), decoder_dropout=float(C14["decoder_dropout"])).to(dev)
print(f"[DONOR] Net (hrnet_w48): {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters, checkpoint_mode {net.checkpoint_mode}", flush=True)
class InferWrap(nn.Module):                         # [DONOR-ADAPT 8] E7 predict(): x 0..1 -> logits (donor 'pixel_logit')
    def __init__(s, m): super().__init__(); s.m = m; s.m.output_type = ["infer"]
    def forward(s, x): return s.m({"image": x * 255})["pixel_logit"]
from augmentation_cache import set_cache_dir         # donor cache (~1.8 GB of masks) -> /kaggle/temp, not into the kernel output
set_cache_dir("/kaggle/temp/augmentation_cache" if os.path.isdir("/kaggle") else "augmentation_cache")
_a = C14["augmentation"]                             # [DONOR-ADAPT 3] base ECGAugmentation with the yaml values; segment-aware off
AUG = ECGAugmentation(**{k: _a[k] for k in (
    "perlin_prob", "perlin_intensity", "perlin_min_intensity", "perlin_octaves", "perlin_cache_size", "texture_prob", "texture_intensity",
    "texture_min_intensity", "perspective_prob", "perspective_max_warp", "color_prob", "brightness", "contrast", "saturation", "hue",
    "rotation_prob", "max_rotation", "blur_prob", "blur_sigma_max", "blur_sigma_min", "jpeg_prob", "jpeg_quality_min", "jpeg_quality_max",
    "shadow_prob", "shadow_intensity", "shadow_min_intensity", "gaussian_noise_prob", "gaussian_noise_std", "gaussian_noise_min_std",
    "paper_texture_prob", "paper_texture_intensity", "paper_texture_min_intensity", "grayscale_prob", "grayscale_add_tint",
    "vignetting_prob", "vignetting_intensity", "vignetting_radius", "moire_prob", "moire_intensity", "moire_frequency",
    "screen_glare_prob", "screen_glare_intensity", "water_stain_prob", "water_stain_intensity", "water_stain_num",
    "fold_crease_prob", "fold_crease_intensity", "fold_crease_num", "mold_prob", "mold_intensity", "mold_num_patches",
    "color_bleeding_prob", "color_bleeding_intensity", "color_bleeding_blur")})
_t = time.time(); AUG(np.full((C, C, 3), 255, np.uint8)); print(f"[DONOR] augmentation caches built in {time.time() - _t:.0f} s (main process, before the loader workers)", flush=True)
def TRAIN_TF(img, msk):
    img = AUG(img)
    if _random.random() < 0.5: img, msk = img[:, ::-1], msk[:, ::-1]   # donor predictor_dataset: horizontal flip p 0.5 with the label
    return img, msk
NUM_WORKERS = int(C14["num_workers"]) if os.cpu_count() >= 8 else 4
model = DPPool(LossWrap(net), device_ids=GPUS) if len(GPUS) > 1 else LossWrap(net)
BS = pick_bs([28, 20, 14, 8])                        # [DONOR-ADAPT 4] donor: 1 page x 7.4 Mpx = 28 crops of 512^2; largest that fits 2 x T4
steps_per_epoch = (TRAIN_WELLS * CROPS) // BS
optimizer = opt = torch.optim.AdamW(net.parameters(), lr=float(C14["lr"]), weight_decay=float(C14["weight_decay"]), betas=(0.9, 0.999))
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=float(C14["lr"]) * 0.01)
scaler = torch.amp.GradScaler('cuda', enabled=bool(C14["use_amp"]))
# donor EMA (predictor_trainer.EMA, verbatim)
class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model; self.decay = decay; self.shadow = {}; self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad: self.shadow[name] = param.data.clone()
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow: self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow: self.backup[name] = param.data.clone(); param.data.copy_(self.shadow[name])
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup: param.data.copy_(self.backup[name])
        self.backup = {}
ema = EMA(net, decay=float(C14["ema_decay"])) if C14["use_ema"] else None
''' + GUARD_VARS + '''
VAL_MSG = ""; os.makedirs("checkpoints", exist_ok=True)   # donor yaml: train_split 1.0 (no val set during training), metric at the end
nxt = POOL.map_async(crops_into, fill_jobs(1, EPOCH_IDS[1], 1), chunksize=4) if EPOCHS > 1 else None
for ep in range(EPOCHS):
    t_ep = time.time()''' + COMMON_EPOCH_SWAP + '''
    # ---- donor Stage2Trainer.train_epoch / train_step
    model.train(); losses = []
    for batch_idx, batch in enumerate(train_loader):
        if batch_idx >= steps_per_epoch: break
        optimizer.zero_grad(set_to_none=True)
        loss = model(batch["image"].to(dev, non_blocking=True), batch["pixel"].to(dev, non_blocking=True)).mean() * float(C14["pixel_weight"])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(), float(C14["max_grad_norm"]))
        scaler.step(optimizer); scaler.update()
        if ema is not None: ema.update()
        losses.append(loss.item())
        if batch_idx % 100 == 0: print(f"    step {batch_idx}/{steps_per_epoch} loss {np.mean(losses):.4f} ({time.time() - t_ep:.0f} s)", flush=True)
    tr_loss = float(np.mean(losses)) if losses else float("nan"); del train_loader
    scheduler.step()                                   # donor step_schedulers(): cosine, once per epoch
    _ck = {"epoch": ep, "state_dict": net.state_dict()}
    if ema is not None: _ck["ema_model_state_dict"] = {k: v.clone() for k, v in ema.shadow.items()}
    torch.save(_ck, "checkpoints/checkpoint_latest.pth")
    if ep % int(C14["save_interval"]) == 0: torch.save(_ck, f"checkpoints/checkpoint_epoch_{ep}.pth")''' + COMMON_EPOCH_END + '''
if ema is not None: ema.apply_shadow()                 # donor: EMA weights for inference
print(f"[DONOR] inference weights: {'EMA' if ema is not None else 'last'}", flush=True)
net.eval()''' + COMMON_TAIL


def make(kind, smoke):
    c = B7.make_e7(smoke)
    tag = {"e11": "E11 ConvNeXtV2-Tiny Coord-U-Net (ECG 3rd place code)", "e12": "E12 HRNet-W48 Coord-U-Net (ECG 14th place code)"}[kind]
    s = src(c, 2)
    s = rep(s, 'E6_RUN, E6_SEED = "E7", 0   # [E7] full run\n', f'E6_RUN, E6_SEED = "{kind.upper()}", 0   # [DONOR] {tag}\n')
    s = rep(s, 'int(os.environ.get("TRAIN_WELLS", 500)), 64, 46', 'int(os.environ.get("TRAIN_WELLS", 500)), 16, 12   # [DONOR-ADAPT 1] 16 crops of 512 (= the pixels of 64 x 256)')
    s = rep(s, 'EPOCHS = int(os.environ.get("EPOCHS", 26))', f'EPOCHS = int(os.environ.get("EPOCHS", {EPOCHS[kind]}))   # [DONOR-ADAPT 4] fits 12 h (smoke-run timing)')
    if smoke:
        s = rep(s, 'os.environ.update(TRAIN_WELLS="40", EPOCHS="3", E7_VAL_N="10", TEST_LIMIT="10")',
                'os.environ.update(TRAIN_WELLS="150", EPOCHS="4", E7_VAL_N="10", TEST_LIMIT="10", GUARD_H="0.75")   # ~1 h smoke')
    setsrc(c, 2, s)
    s = src(c, 6)
    assert s.count("C = 256") == 1; s = s.replace("C = 256", "C = 512   # [DONOR-ADAPT 1] crop 512 (E7 256): more context, closer to the donor's full pages")
    s = rep(s, "        if drng.random() < 0.25:   # p = 0.25", "        if drng.random() < 0.0:   # [DONOR-ADAPT 6] E7 decoy off (not in the donor)   # p = 0.25")
    setsrc(c, 6, s)
    c[10]["source"] = (train_cell_e11() if kind == "e11" else train_cell_e12())
    c[9]["source"] = f"## 4. {tag}\nDonor source written verbatim to `donor/`; forced changes are marked `[DONOR-ADAPT n]` (see build_donor.py).\n"
    c[0]["source"] = (f"# {tag}" + (" (SMOKE)" if smoke else "") + "\nE7 notebook (data, crops, RAM fixes, final decoder, validation, test) with the donor's model and "
                      "training recipe in place of E7 training. Only forced changes, marked `[DONOR-ADAPT n]`.\n")
    return c


EPOCHS = {"e11": 20, "e12": 20}   # placeholder until the smoke runs give s/step
TRAIN_EPOCHS = {"e11": 100, "e12": 34}   # e11 train smoke 372 s/epoch; e12 smoke 340 s / 2400 crops -> ~1130 s / 8000 crops, 34 ep = 10.7 h + setup

TRAIN_SUMMARY = '''# [OPT] training summary (+ resume self-check: the saved state loads into fresh objects)
_st = torch.load("checkpoints/state.pth", map_location="cpu")
print("[OPT] state.pth keys", sorted(_st), "epoch", _st["epoch"] + 1, "of", _st["epochs"], flush=True)
_o = torch.optim.AdamW(net.parameters(), lr=1e-4); _o.load_state_dict(_st["opt"]); print("[OPT] optimizer state loads", flush=True)
SUMMARY = dict(run=E6_RUN, epochs=EPOCHS, done=len(E6_EPOCH_T) + START_EP, stopped=E7_STOPPED, bs=BS, steps_per_epoch=steps_per_epoch,
               train_wells=TRAIN_WELLS, crops=CROPS, epoch_s=[round(t, 1) for t in E6_EPOCH_T], loss=[round(l, 4) for l in E6_LOSS],
               train_h=E6_TRAIN_H, best_loss=best_loss, mem=[{k: round(v, 3) for k, v in m.items()} for m in E7_MEM], mem_slopes=E7_SLOPES)
json.dump(SUMMARY, open("train_summary.json", "w"), indent=1, default=float)
print(f"[OPT] done: {SUMMARY['done']} epochs, mean epoch {np.mean(E6_EPOCH_T[1:] or E6_EPOCH_T):.0f} s, train {E6_TRAIN_H:.2f} h", flush=True)
'''


TRAIN_SUMMARY_E12 = '''# [OPT] training summary (E12: raw + EMA weights saved each epoch in checkpoint_latest.pth)
_ck = torch.load("checkpoints/checkpoint_latest.pth", map_location="cpu"); print("[OPT] checkpoint_latest keys", sorted(_ck), "epoch", _ck["epoch"] + 1, flush=True)
SUMMARY = dict(run=E6_RUN, epochs=EPOCHS, done=len(E6_EPOCH_T), stopped=E7_STOPPED, bs=BS, steps_per_epoch=steps_per_epoch,
               train_wells=TRAIN_WELLS, crops=CROPS, epoch_s=[round(t, 1) for t in E6_EPOCH_T], loss=[round(l, 4) for l in E6_LOSS],
               train_h=E6_TRAIN_H, mem=[{k: round(v, 3) for k, v in m.items()} for m in E7_MEM], mem_slopes=E7_SLOPES)
json.dump(SUMMARY, open("train_summary.json", "w"), indent=1, default=float)
print(f"[OPT] done: {SUMMARY['done']} epochs, mean epoch {np.mean(E6_EPOCH_T[1:] or E6_EPOCH_T):.0f} s, train {E6_TRAIN_H:.2f} h", flush=True)
'''


def make_train(kind, smoke, epochs):
    """[OPT] training-only kernel: 250 wells x 32 crops per epoch (half the TIFF decodes for the same crops), no validation /
    test inference (a separate inference kernel loads the checkpoints), time guard 11 h 36 for training alone"""
    c = make(kind, smoke)
    s = src(c, 2)
    s = rep(s, 'int(os.environ.get("TRAIN_WELLS", 500)), 16, 12', 'int(os.environ.get("TRAIN_WELLS", 250)), 32, 23   # [OPT] 250 wells x 32 crops (was 500 x 16)')
    s = rep(s, f'EPOCHS = int(os.environ.get("EPOCHS", {EPOCHS[kind]}))', f'EPOCHS = int(os.environ.get("EPOCHS", {epochs}))')
    s += '\nos.environ.setdefault("E7_VAL_S", "0"); os.environ.setdefault("E7_TEST_S", "0"); os.environ.setdefault("GUARD_H", "11.6")   # [OPT] train-only kernel\n'
    if smoke:
        s = rep(s, 'os.environ.update(TRAIN_WELLS="150", EPOCHS="4", E7_VAL_N="10", TEST_LIMIT="10", GUARD_H="0.75")   # ~1 h smoke',
                'os.environ.update(EPOCHS="3", GUARD_H="0.6")   # [OPT] train smoke: full-size epochs (250 x 32), 90 val wells for the val crops')
    setsrc(c, 2, s)
    if kind == "e12":
        t = c[10]["source"]
        t = rep(t, '_t = time.time(); AUG(np.full((C, C, 3), 255, np.uint8)); print(f"[DONOR] augmentation caches built in {time.time() - _t:.0f} s (main process, before the loader workers)", flush=True)',
                'from augmentation_cache import prewarm_all_augmentation_caches   # [OPT] donor train_predictor_ddp: prewarm ALL caches before the workers\n'
                '_t = time.time(); prewarm_all_augmentation_caches(shape=(C, C), config=_a); AUG(np.full((C, C, 3), 255, np.uint8))\n'
                'print(f"[DONOR] augmentation caches built in {time.time() - _t:.0f} s (main process, before the loader workers)", flush=True)')
        t = rep(t, '    if ep % int(C14["save_interval"]) == 0: torch.save(_ck, f"checkpoints/checkpoint_epoch_{ep}.pth")',
                '    if (ep + 1) % int(C14["save_interval"]) == 0: torch.save(_ck, f"checkpoints/checkpoint_epoch_{ep}.pth")   # [OPT] raw + EMA every 5th')
        t = rep(t, 'if ema is not None: ema.apply_shadow()                 # donor: EMA weights for inference',
                'torch.save({"epoch": ep, "state_dict": net.state_dict()}, "checkpoints/last_raw.pth")   # [OPT] raw weights too (smoke: EMA 0.102)\n'
                'if ema is not None: ema.apply_shadow()                 # donor: EMA weights for inference\n'
                'torch.save({"epoch": ep, "state_dict": net.state_dict()}, "checkpoints/last_ema.pth")')
        c[10]["source"] = t
    c = c[:11]
    c.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=TRAIN_SUMMARY if kind == "e11" else TRAIN_SUMMARY_E12))
    return c


def write(cells, d, slug):
    nb = copy.deepcopy(B6.base); nb["cells"] = cells
    for x in cells:
        if x["cell_type"] == "code":
            x["outputs"] = []; x["execution_count"] = None; ast.parse("".join(x["source"]) if isinstance(x["source"], list) else x["source"])
    os.makedirs(d + slug, exist_ok=True)
    open(d + f"{slug}/{slug}.ipynb", "w", encoding="utf8").write(json.dumps(nb, indent=1, ensure_ascii=False))
    md = {"id": f"foysalemonshanto/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
          "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
          "dataset_sources": ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"], "competition_sources": [], "kernel_sources": []}
    open(d + f"{slug}/kernel-metadata.json", "w").write(json.dumps(md, indent=1))


if __name__ == "__main__":
    os.makedirs(E12_HERE, exist_ok=True)
    for kind, d in (("e11", HERE), ("e12", E12_HERE)):
        write(make(kind, True), d, f"rogii2-{kind}-smoke"); write(make(kind, False), d, f"rogii2-{kind}-full")
    write(make_train("e11", True, 3), HERE, "rogii2-e11-train-smoke"); write(make_train("e11", False, TRAIN_EPOCHS["e11"]), HERE, "rogii2-e11-train")
    write(make_train("e12", False, TRAIN_EPOCHS["e12"]), E12_HERE, "rogii2-e12-train")
    print("ok: e11/e12 smoke + full written; all code cells parse")


# ---------------------------------------------------------------- inference kernels (no training) ----------------------------
# One kernel per model: the E7 notebook up to the predictor (cells 0-7, 11-13), the training cells replaced by "load weights";
# then one validation pass (cell 14) per weight set, outputs renamed per set; the test pass (cell 16) uses the set with the
# best e3final score on the validation wells (or the forced one). Val + test prob maps are saved for CPU filter / ensemble work.
def load_cell(kind, wset):
    if kind == "e11":
        files = [(r, read(E11_RES + r)) for r in ("models/__init__.py", "models/backbones.py", "models/decoders.py", "models/stage2_net.py",
                                                  "configs/__init__.py", "configs/base.py", "configs/stage2.py")]
        head = writer(files) + '''
from configs.stage2 import Stage2ConvNeXtV2Config_4352x1696
from models.stage2_net import Stage2ConvNeXtV2
cfg = Stage2ConvNeXtV2Config_4352x1696(); cfg.num_output_channels = 1; cfg.pretrained = False   # weights come from the checkpoint
net = Stage2ConvNeXtV2(cfg)
class InferWrap(nn.Module):                         # [DONOR-ADAPT 8] as in the train kernel
    def __init__(s, m): super().__init__(); s.m = m; s.m.output_type = ["infer"]
    def forward(s, x): return torch.logit(s.m({"image": x * 255})["pixel"].float(), eps=1e-6)
'''
    else:
        s2 = read(E12_RES + "stage2_model.py")
        s2 = s2.replace("self.pixel_out = nn.Conv2d(32, 4, kernel_size=1)  # Final prediction", "self.pixel_out = nn.Conv2d(32, 1, kernel_size=1)  # Final prediction   # [DONOR-ADAPT 2]")
        head = writer([("stage2_model.py", s2), ("config_predictor.yaml", read(E12_RES + "config_predictor.yaml"))]) + '''
import yaml
from stage2_model import Net
C14 = yaml.safe_load(open("donor/config_predictor.yaml"))
net = Net(pretrained=False, norm_type=C14["norm_type"], gn_groups=int(C14["gn_groups"]), use_checkpointing=False, checkpoint_mode="off",
          checkpoint_ratio=float(C14["checkpoint_ratio"]), decoder_dropout=float(C14["decoder_dropout"]))
class InferWrap(nn.Module):                         # [DONOR-ADAPT 8] as in the train kernel
    def __init__(s, m): super().__init__(); s.m = m; s.m.output_type = ["infer"]
    def forward(s, x): return s.m({"image": x * 255})["pixel_logit"]
'''
    return head + f'''
import glob, copy
_ck = sorted(glob.glob(f"{{os.environ.get('ROGII_INPUT', '/kaggle/input')}}/**/checkpoints/{wset}", recursive=True))
assert _ck, "checkpoint {wset} not found"; _st = torch.load(_ck[0], map_location="cpu")
_miss = net.load_state_dict(_st["state_dict"], strict=True); print("[INFER] weights", _ck[0], "epoch", _st.get("epoch", -1) + 1, flush=True)
devices = [f"cuda:{{g}}" for g in range(torch.cuda.device_count())] or ["cpu"]; amp = torch.float16
nets = [copy.deepcopy(InferWrap(net)).to(d).eval().to(memory_format=torch.channels_last) for d in devices]   # [OPT] channels_last
IBS = {{"e11": 8, "e12": 4}}["{kind}"]
WSET = "{wset}"
# stubs for the E7 summary fields of the (absent) training
BS, _sl, E6_TRAIN_H, E7_SLOPES, E7_STOPPED = 0, float("nan"), 0.0, {{}}, None
'''

RENAME = '''# [INFER] keep this weight set's validation outputs
import shutil
_tag = WSET.replace(".pth", "")
if os.path.isdir(VAL_PROB_DIR): shutil.move(VAL_PROB_DIR, f"{VAL_PROB_DIR}_{_tag}")
for _n in ("e3", "e3final"):
    if os.path.exists(f"val_per_well_{_n}.csv"): os.replace(f"val_per_well_{_n}.csv", f"val_per_well_{_n}_{_tag}.csv")
json.dump(SUMMARY, open(f"val_summary_{_tag}.json", "w"), indent=1, default=float)
VAL_RESULTS[WSET] = SUMMARY.get("e3final", {}).get("all", {}).get("score", -1)
print("[INFER] val e3final", {k: round(v, 4) for k, v in VAL_RESULTS.items()}, flush=True)
'''


def make_infer(kind, wsets, test=True, force_test=None, val_n=0):
    c = make(kind, False); base = c
    cells = base[:8] + [dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source="VAL_RESULTS = {}\n")]
    cells[0] = dict(cell_type="markdown", metadata={}, source=f"# {kind.upper()} inference: weights {wsets}, validation per set" + (", test with the best set" if test else "") + "\n")
    s = src(base, 2) + (f'\nos.environ["E7_VAL_N"] = "{val_n}"\n' if val_n else "")
    cells[2] = copy.deepcopy(base[2]); setsrc(cells, 2, s)
    for w in wsets:
        cells += [dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=load_cell(kind, w))]
        if w == wsets[0]:
            pc = copy.deepcopy(base[12]); t = src([pc], 0)
            t = rep(t, "    for b in range(0, len(tiles), 4):\n        sel = tiles[b:b + 4];",
                    "    for b in range(0, len(tiles), INFER_BS):   # [OPT] tile batch 4 -> INFER_BS\n        sel = tiles[b:b + INFER_BS];")
            t = rep(t, "            t = t.contiguous()", "            t = t.contiguous(memory_format=torch.channels_last)   # [OPT] channels_last (fp16 tensor cores)")
            setsrc([pc], 0, "INFER_BS = int(os.environ.get('INFER_BS', IBS))\n" + t); cells += [base[11], pc, base[13]]
        cells += [copy.deepcopy(base[14]), dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=RENAME)]
    if test:
        pick = (f'WBEST = "{force_test}"\n' if force_test else 'WBEST = max(VAL_RESULTS, key=VAL_RESULTS.get)\n')
        cells += [dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=pick + 'print("[INFER] test with", WBEST, flush=True)\n'
                       + 'if WBEST != WSET:\n    _st = torch.load(sorted(glob.glob(f"{os.environ.get(\'ROGII_INPUT\', \'/kaggle/input\')}/**/checkpoints/{WBEST}", recursive=True))[0], map_location="cpu")\n'
                       + '    net.load_state_dict(_st["state_dict"]); nets = [copy.deepcopy(InferWrap(net)).to(d).eval().to(memory_format=torch.channels_last) for d in devices]\n')]
        cells += base[15:17]
    else:
        cells += [dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source='json.dump(VAL_RESULTS, open("val_results.json", "w"), indent=1)\nprint("[INFER] done", VAL_RESULTS, f"{(time.time() - T_START) / 3600:.2f} h", flush=True)\n')]
    return cells


def write_infer(cells, d, slug, train_slug):
    write(cells, d, slug)
    p = d + f"{slug}/kernel-metadata.json"; md = json.load(open(p)); md["kernel_sources"] = [f"foysalemonshanto/{train_slug}"]; json.dump(md, open(p, "w"), indent=1)


if __name__ == "__main__" and "infer" in sys.argv:
    write_infer(make_infer("e11", ["best.pth"]), HERE, "rogii2-e11-infer", "rogii2-e11-train")
    write_infer(make_infer("e12", ["last_raw.pth", "last_ema.pth"], test=False, val_n=30), E12_HERE, "rogii2-e12-val", "rogii2-e12-train")
    print("ok: infer kernels written")
