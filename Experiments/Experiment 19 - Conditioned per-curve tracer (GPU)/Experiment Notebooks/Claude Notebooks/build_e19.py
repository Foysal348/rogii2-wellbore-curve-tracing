# E19 v2 conditioned per-curve tracer (heatmap). Proven pieces, each kept as in its source; forced changes marked [E19-ADAPT n]:
#  - model + loop: E16 notebook = E11 (ECG 3rd place ConvNeXtV2 Coord-U-Net, stride-1 pixel head) + test-like renders + EMA 0.999.
#  - input (ECG 7th place, digi_5ch): 5 ch = RGB + guide of the target curve + max of the other curves.
#  - output / loss (ECG 5th place, ColumnGaussianHeatmapCodec + MaskedColumnCCELoss): per-row Gaussian over x (sigma 2 px),
#    softmax over x, soft cross-entropy; decode = argmax (5th: "JSD > CE >> BCE", codec "nearly lossless", stride 1).
#  - auxiliary (ECG 9th place, 3-class target / non-target): 2nd output channel = all GT curves, E11 BCE pos_weight 10.
# Forced changes:
#  1. guide / others = 1-px GT lines (training); guide corrupted (chunks dropped, truncated) like broken decoder chains.
#  2. 5th place columns = our rows (one x per row): softmax over the x axis, image NOT transposed (E11 orientation kept).
#  3. rows without the target are masked (5th masks whole channels only; our crops have rows without the curve).
#  4. stem conv 3 -> 5 ch (ECG 7th _update_num_channels: RGB weights copied; new channels zero), pixel conv 1 -> 2 ch;
#     weights start from ImageNet (as E11 did). Not E11 best.pth: E11 trained on most split_v1 DEV/CONFIRM wells (leakage).
#  5. every crop positive (needs a target curve).
# v1 (ECG 7th 1-D regression head, L1) is kept in build_e19_digi_v1.py: smoke 3 epochs, rows within 4 px only 0.185.
# Usage: python build_e19.py [smoke]
import os, sys, json, importlib.util, glob
import pandas as pd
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
if not SMOKE: s = R(s, 'EPOCHS = int(os.environ.get("EPOCHS", 95))', 'EPOCHS = int(os.environ.get("EPOCHS", 200))   # [E19-time] cap only: training runs until the time guard (user 2026-12-07: use the whole 11 h 50 min); the LR schedule is time-based (cell 10)')
if not SMOKE: s = R(s, 'os.environ.setdefault("GUARD_H", "11.6")', 'os.environ.setdefault("GUARD_H", "11.7")   # [E19-time] last epoch ends by 11 h 42 min; 8 min before the 11 h 50 min DEADLINE for save + summary')
c[2]["source"] = s

# ---- cell 6: tracer label (bits: 1 target line, 2 guide, 4 others, 8 aux-only all curves on blank crops) instead of the thin-GT label
TRACER = '''
# [E19-ADAPT 1] tracer label of one crop, uint8 bits: 1 = target curve (1-px GT line, gives x per row), 2 = guide (target, corrupted
# like a broken decoder chain), 4 = all other GT curves (donor: max of the other leads). No usable curve -> 0 (all rows ignored).
E19_MIN_ROWS = C // 4
E19_BLANK = 0.10                                                        # [E19-blank] share of crops with empty guide / others
E19_Q = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 1.0]                # [E19-guide] rogii2-e19-guide-stats v1
E19_GP = np.array([0.458, 0.133, 0.049, 0.360]); E19_GP = E19_GP / E19_GP.sum()   # on / swap / off / gap row shares (state of a random row)
E19_GN = np.array([251332, 115227, 225801, 2710.0]); E19_GN = E19_GN / E19_GN.sum()   # run counts (state of the next segment)
E19_RL = [[1, 1, 2, 7, 26, 77, 640, 1000], [1, 1, 2, 8, 26, 70, 390, 600], [1, 1, 1, 2, 5, 11, 46, 80], [16, 27, 35, 141, 1066, 9858, 53785, 60000]]
E19_DX = np.array([0.0171, 0.0373, 0.0805, 0.1811, 0.3706, 0.2005, 0.0662, 0.0318, 0.0148]); E19_DX = E19_DX / E19_DX.sum()   # dx -4..4
E19_OH = [1, 1, 1, 3, 8, 17, 62, 100]                                   # others-channel hole lengths
def _shift(a, d):                                                       # [E19-rev] x shift with zero fill (np.roll wrapped across the crop edge, GPT review H6)
    o = np.zeros_like(a)
    if d > 0: o[:, d:] = a[:, :-d]
    elif d < 0: o[:, :d] = a[:, -d:]
    else: o[:] = a
    return o
def tracer_label(G, y0, x0, h, w, rng):
    cand = []
    for k, r in enumerate(G):
        ly, lx = _vis_rows(r, y0, h); ok = (lx - x0 >= 0) & (lx - x0 <= w - 1)
        if ok.sum() >= E19_MIN_ROWS: cand.append(k)
    out = np.zeros((h, w), np.uint8)
    if not cand or rng.random() < E19_BLANK:                            # [E19-blank] guide + others empty, aux learns all curves (bit 8):
        out |= thin_mask(G, y0, x0, h, w) * 8; return out               # inference step 1 = E19 itself gives the ink map (no old model)
        # [E19-rev] no candidate: aux still gets all curves (was an all-zero label; GPT review H2)
    k = cand[int(rng.integers(len(cand)))]
    tgt = thin_mask([G[k]], y0, x0, h, w)
    oth = thin_mask([r for j, r in enumerate(G) if j != k], y0, x0, h, w)
    near = [j for j in cand if j != k]                                  # [E19-guide] a curve that lends swapped segments
    sw = thin_mask([G[near[int(rng.integers(len(near)))]]], y0, x0, h, w) if near else None
    gd = np.zeros_like(tgt); rows = np.flatnonzero(tgt.any(1))
    if len(rows):
        # [E19-guide] measured on real E11 chains (rogii2-e19-guide-stats v1): rows of a GT curve under its best chain are
        # on 45.8 % (dx -4..4 below), swap 13.3 %, off 4.9 %, gap 36.0 %; run-length quantiles (10/25/50/75/90/99 %) per state.
        a, b = int(rows[0]), int(rows[-1]) + 1; y = a; first = True
        while y < b:                                                    # crop = random cut of a whole-well sequence of runs:
            if first:                                                   # first run: state of a random row, its remaining length
                st = int(rng.choice(4, p=E19_GP)); _L = np.maximum(1, np.interp(rng.random(256), E19_Q, E19_RL[st])).astype(int)
                n = int(rng.random() * rng.choice(_L, p=_L / _L.sum())) + 1; first = False   # [E19-rev] length-biased run under a random row (was u**0.5: gap rows 24 % vs measured 36 %; now 36.6 %, GPT review H3)
            else:
                st = int(rng.choice(4, p=E19_GN)); n = max(1, int(np.interp(rng.random(), E19_Q, E19_RL[st])))
            seg = slice(y, min(b, y + n))
            if st == 0:   gd[seg] = _shift(tgt[seg], int(rng.choice(9, p=E19_DX)) - 4)
            elif st == 1: gd[seg] = sw[seg] if sw is not None else 0
            elif st == 2: gd[seg] = _shift(tgt[seg], int(rng.choice([-1, 1]) * rng.integers(5, 21)))
            y += n
        if not (gd & tgt).any():                                        # a guide must touch its curve somewhere (seed)
            s0 = int(rng.integers(a, max(a + 1, b - 32))); gd[s0:s0 + 32] = tgt[s0:s0 + 32]
        out |= (tgt | oth) * 8                                          # [E19-rev] aux label = ALL curves, before the others-channel holes (GPT review H1)
        y = 0                                                           # others: 80 % of their rows covered, holes short
        while y < h:
            n = max(1, int(np.interp(rng.random(), E19_Q, E19_OH)))
            if rng.random() < 0.2 * 5.0 / 5.3: oth[y:y + n] = 0         # hole share 20 % (mean hole ~5.3 rows vs mean kept run 5)
            y += n
    out |= tgt; out |= gd * 2; out |= oth * 4
    return out
def crops_of(wid, ep=0):
'''
s = S(6)
s = R(s, "def crops_of(wid, ep=0):\n", TRACER.lstrip("\n"))
s = R(s, "        ys_[t, :h, :w_] = thin_mask(G, y0, x0, h, w_)", "        ys_[t, :h, :w_] = tracer_label(G, y0, x0, h, w_, drng)   # [E19-ADAPT 1]")
# [E19-val] test-like validation: val colour wells rendered too (deterministic per well), so val has ~37 % binary/palette like test
# (real '1'/'P' ~10 % of val + 0.9 x 0.30 rendered = 0.37); the kind of every val well is recorded for per-mode scores
s = R(s, '    if ep != 999 and MODE_OF.get(wid) in ("RGB", "RGBA") and _u < P_BIN + P_PAL:',
      '    _pb, _pp = (E19_VBIN, E19_VPAL) if ep == 999 else (P_BIN, P_PAL)   # [E19-val]\n'
      '    if MODE_OF.get(wid) in ("RGB", "RGBA") and _u < _pb + _pp:')
s = R(s, "        if _u < P_BIN:\n", "        if _u < _pb:\n")
s = R(s, "_bin16 = MODE_OF.get(wid) == '1' or (ep != 999 and MODE_OF.get(wid) in ('RGB', 'RGBA') and _u < P_BIN)",
      "_bin16 = MODE_OF.get(wid) == '1' or (MODE_OF.get(wid) in ('RGB', 'RGBA') and _u < _pb)\n"
      "    if ep == 999: E19_KIND[wid] = 'bin' if _bin16 else ('pal' if (_s16 is not None or MODE_OF.get(wid) == 'P') else 'colour')   # [E19-val]")
s = R(s, "E13_PALS = test_palettes(", "E19_VBIN, E19_VPAL = 0.0, 0.0; E19_KIND = {}   # [E19-val] val = real test-like wells of split_v1 (no renders)\nE13_PALS = test_palettes(")
s = R(s, "P_BIN, P_PAL, S_LO, S_HI = 0.19, 0.19 if E13_PALS else 0.0, 0.47, 0.58",
      "P_BIN, P_PAL, S_LO, S_HI = 0.19, 0.19 if E13_PALS else 0.0, 0.47, 0.58\nif not E13_PALS: E19_VPAL = 0.0   # [E19-val]")
# [E19-split] fixed test-like split v1 (Data split/split_v1.csv): DEV 151 + CONFIRM 151 = validation, SEL 200 = filter/selector wells,
# TRAIN = every other well. Mode mix of DEV / CONFIRM / SEL = test (colour 62.4 / '1' 19.2 / 'P' 18.4 %), all 12 batches, density-stratified.
_sp = pd.read_csv(os.path.normpath(EX + "../Data split/split_v1.csv"), dtype={"id": str})
_sp = _sp[_sp.split != "TRAIN"][["id", "part", "split"]]
SPLIT_CSV = _sp.to_csv(index=False)
s = R(s, "_n0 = len(PART_OF); PART_OF = {i: p for i, p in PART_OF.items() if i not in set(E6_VAL[\"id\"])}",
      "_PART_ALL = dict(PART_OF)   # [E19-split]\n_n0 = len(PART_OF); PART_OF = {i: p for i, p in PART_OF.items() if i not in set(E6_VAL[\"id\"])}")
s = R(s, "PART_OF = {i: p for i, p in PART_OF.items() if i not in E16_HOLD}; print(f'[E16-fix3] {len(E16_HOLD)} b12 wells held out for filter/selector', flush=True)",
      "PART_OF = {i: p for i, p in PART_OF.items() if i not in E16_HOLD}; print(f'[E16-fix3] {len(E16_HOLD)} b12 wells held out for filter/selector', flush=True)\n"
      "import io as _io   # [E19-split] the fixed split replaces E6_VAL and E16_HOLD\n"
      "E19_SPLIT = pd.read_csv(_io.StringIO(" + repr(SPLIT_CSV) + "), dtype={'id': str})\n"
      "E6_VAL = E19_SPLIT[E19_SPLIT.split.isin(['DEV', 'CONFIRM'])].reset_index(drop=True); E6_VAL['rank'] = np.arange(len(E6_VAL))\n"
      "E16_HOLD = set(E19_SPLIT.id[E19_SPLIT.split == 'SEL'])\n"
      "PART_OF = {i: p for i, p in _PART_ALL.items() if i not in set(E19_SPLIT.id)}\n"
      "print(f'[E19-split] split_v1: train {len(PART_OF)} | DEV {(E6_VAL.split == \"DEV\").sum()} CONFIRM {(E6_VAL.split == \"CONFIRM\").sum()} | SEL {len(E16_HOLD)}', flush=True)")
# [E19-bw] ECG 8th B/W scanner sim (random channel weights + brightness + gamma), uint8 only, no whole-well noise
s = R(s, "    t = rng.uniform(160, 200); g = cv2.cvtColor(X, cv2.COLOR_RGB2GRAY)\n",
      "    t = rng.uniform(160, 200); _w = (rng.dirichlet([2.99, 5.87, 1.14]) * rng.uniform(0.9, 1.1)).astype(np.float32)   # [E19-bw]\n"
      "    g = cv2.transform(X, _w.reshape(1, 3)); _gm = rng.uniform(0.7, 1.4)\n"
      "    g = cv2.LUT(g, np.clip(255 * (np.arange(256) / 255) ** _gm, 0, 255).astype(np.uint8))\n")
s = R(s, "    X = np.asarray(Image.open(f\"{find('train_images_' + part)}/{wid}.tif\").convert(\"RGB\"))", "    _f16 = f\"{find('train_images_' + part)}/{wid}.tif\"; X = cv2.imread(_f16, cv2.IMREAD_COLOR)   # [E19-io] cv2 1.8x faster than PIL, pixel-identical on RGB/RGBA/P/1 (live test, 18 wells)\n    X = cv2.cvtColor(X, cv2.COLOR_BGR2RGB) if X is not None else np.asarray(Image.open(_f16).convert(\"RGB\"))")
c[6]["source"] = s

# ---- cell 10: E16 training cell (E11 model + loop + EMA) with the tracer input / output / loss
s = S(10)
E19_BLOCK = """# [E19] begin: tracer = E11 net, 5-ch input (ECG 7th), per-row Gaussian heatmap + masked soft CE (ECG 5th), aux all-curves BCE (ECG 9th)
import torch.nn.functional as F                                # [E19-fix] F is not imported elsewhere in the notebook
class CropDS(Dataset):                                         # [E19-ADAPT 1] label bits -> 5-ch input; label kept as uint8 bits
    def __init__(s, X, Y, tf): s.X, s.Y, s.tf = X, Y, tf
    def __len__(s): return len(s.X)
    def __getitem__(s, i):
        img, lab = np.array(s.X[i]), np.array(s.Y[i])[..., None]
        img, lab = s.tf(img, lab); lab = np.ascontiguousarray(lab).reshape(img.shape[0], img.shape[1])
        x5 = np.concatenate([img, ((lab & 2) > 0)[..., None] * np.uint8(255), ((lab & 4) > 0)[..., None] * np.uint8(255)], 2)
        return {"image": torch.from_numpy(np.ascontiguousarray(x5.transpose(2, 0, 1))).byte(),
                "pixel": torch.from_numpy(np.ascontiguousarray(lab[None])).byte()}
E19_SIGMA = 2.0                                                # ECG 5th: Gaussian sigma 2 px
E19_ASIG = 0.4                                                 # [E19-asig] ECG 5th adaptive sigma scale (final config 0.4; ABLATION_STUDY.md:95-106 +0.07)
class LossWrap(nn.Module):
    \"\"\"E11 forward (verbatim lines) on 5 ch -> logits (B, 2, H, W); loss = masked per-row soft CE of ch 0 (ECG 5th) + BCE of ch 1 (E11);
    also returns rows within 4 px (argmax) and rows with a target\"\"\"
    def __init__(s, m):
        super().__init__(); s.m = m; _d = next(m.parameters()).device   # [E19-fix2] buffers on the net's device (DataParallel needs cuda:0)
        s.register_buffer("mean5", torch.tensor([0.485, 0.456, 0.406, 0.0, 0.0], device=_d).reshape(1, 5, 1, 1))
        s.register_buffer("std5", torch.tensor([0.229, 0.224, 0.225, 1.0, 1.0], device=_d).reshape(1, 5, 1, 1))
    def forward(s, image, pixel):
        m = s.m; device = image.device
        with torch.autocast("cuda", dtype=torch.float16):
            x = image.float() / 255; x = (x - s.mean5) / s.std5
            encode = m.encoder(x)
            last, decode = m.decoder(feature=encode[-1], skip=encode[:-1][::-1] + [None, None])
            B, _, H_out, W_out = last.shape
            coordy = torch.arange(H_out, device=device).reshape(1, 1, H_out, 1).repeat(B, 1, 1, W_out)
            coordy = coordy / (H_out - 1) * 2 - 1
            logit = m.pixel(torch.cat([last, coordy], dim=1))
        logit = logit.float(); lab = pixel[:, 0].long()
        t = ((lab & 1) > 0).float(); cnt = t.sum(2); valid = cnt > 0                       # (B, H): rows with the target
        ar = torch.arange(W_out, device=device, dtype=torch.float32)
        xt = (t * ar).sum(2) / cnt.clamp(min=1)                                              # target x per row
        _xp = torch.where(torch.cat([valid[:, :1], valid[:, :-1]], 1), torch.cat([xt[:, :1], xt[:, :-1]], 1), xt)   # [E19-asig] previous row's x (self if absent, = 5th edge rule)
        _xn = torch.where(torch.cat([valid[:, 1:], valid[:, -1:]], 1), torch.cat([xt[:, 1:], xt[:, -1:]], 1), xt)   # next row's x
        _sg = E19_SIGMA + E19_ASIG * ((xt - _xp).abs() + (xt - _xn).abs()).div(2).sub(3 * E19_SIGMA).clamp(min=0) / 3   # 5th codecs.py:64-79
        g = torch.exp(-0.5 * (ar - xt[..., None]) ** 2 / _sg[..., None] ** 2)                # ECG 5th codec: Gaussian per column (= row), adaptive sigma
        g = g / g.sum(-1, keepdim=True)                                                      # MaskedColumnCCELoss: normalise to a distribution
        ce = -(g * F.log_softmax(logit[:, 0], dim=-1)).sum(-1)                               # soft CE over x (5th: over the column)
        l_t = (ce * valid).sum() / valid.sum().clamp(min=1)                                  # [E19-ADAPT 3] masked rows
        l_a = F.binary_cross_entropy_with_logits(logit[:, 1], ((lab & 8) > 0).float(), pos_weight=torch.tensor([10.0], device=device))
        hit = ((logit[:, 0].argmax(-1).float() - xt).abs() <= 4) & valid
        gr = image[:, 3].amax(-1) > 0                                   # [E19-metric] rows that carry a guide pixel
        un = valid & ~gr; gv = valid & gr                               # key number = unguided rows
        _err = (logit[:, 0].argmax(-1).float() - xt).abs(); hit2 = (_err <= 2) & valid; hit1 = (_err <= 1) & valid   # [E19-w2] score cliff is 2-5 px (E17 err2 0.967 / err4 0.852; EDA shift 4 px 0.96, 5 px 0.58)
        return torch.stack([l_t + l_a, (hit & un).sum().float(), un.sum().float(), (hit & gv).sum().float(), gv.sum().float(),
                            (hit2 & un).sum().float(), (hit1 & un).sum().float(), (hit2 & gv).sum().float()]).reshape(1, 8)
net = Stage2ConvNeXtV2(cfg)
print("[E19] ImageNet start (convnextv2_tiny.fcmae_ft_in1k): E11 weights not used, E11 saw most DEV/CONFIRM wells", flush=True)   # [E19-ADAPT 4]
_c = net.encoder.stem_0; _n = nn.Conv2d(5, _c.out_channels, kernel_size=_c.kernel_size, stride=_c.stride, padding=_c.padding)
with torch.no_grad():
    _n.weight.zero_(); _n.weight[:, :3] = _c.weight; _n.bias.copy_(_c.bias)
net.encoder.stem_0 = _n
_p = net.pixel; _q = nn.Conv2d(_p.in_channels, 2, 1)
with torch.no_grad(): _q.weight.copy_(_p.weight.repeat(2, 1, 1, 1)); _q.bias.copy_(_p.bias.repeat(2))
net.pixel = _q; net = net.to(dev)
# [E19] end
"""
s = R(s, "net = Stage2ConvNeXtV2(cfg).to(dev)\n", E19_BLOCK)
s = R(s, "    a = _alb(image=img, mask=msk); return a[\"image\"], a[\"mask\"]", "    a = _alb(image=img, mask=msk); return a[\"image\"], a[\"mask\"]   # mask = uint8 label bits (flips / elastic nearest)")
s = R(s, "l = model(torch.full((b, 3, C, C), 255.0, device=dev), torch.zeros(b, 1, C, C, device=dev)).mean()",
      "l = model(torch.full((b, 5, C, C), 255, device=dev, dtype=torch.uint8), torch.ones(b, 1, C, C, device=dev, dtype=torch.uint8))[:, 0].mean()")
s = R(s, 'loss = model(batch["image"].to(dev, non_blocking=True), batch["pixel"].to(dev, non_blocking=True)).mean()',
      '_r = model(batch["image"].to(dev, non_blocking=True), batch["pixel"].to(dev, non_blocking=True)); loss = _r[:, 0].mean(); E19_TR[0] += _r[:, 1].sum().item(); E19_TR[1] += _r[:, 2].sum().item(); E19_TR[2] += _r[:, 5].sum().item()')
s = R(s, "    model.train(); total_loss = 0; n_b = 0\n", "    model.train(); total_loss = 0; n_b = 0; E19_TR = [0.0, 0.0, 0.0]\n")
s = R(s, 'vl += model(batch["image"].to(dev), batch["pixel"].to(dev)).mean().item(); nv += 1',
      '_r = model(batch["image"].to(dev), batch["pixel"].to(dev)); vl += _r[:, 0].mean().item(); nv += 1; E19_V[0] += _r[:, 1].sum().item(); E19_V[1] += _r[:, 2].sum().item(); E19_V[2] += _r[:, 5].sum().item(); E19_V[3] += _r[:, 6].sum().item()')
s = R(s, "    model.eval(); vl = 0; nv = 0\n", "    model.eval(); vl = 0; nv = 0; E19_V = [0.0, 0.0, 0.0, 0.0]\n")
s = R(s, '    val_loss = vl / max(1, nv); VAL_MSG = f" | val loss {val_loss:.4f}"\n',
      '    val_loss = vl / max(1, nv); VAL_MSG = f" | train unguided w2 {E19_TR[2] / max(1, E19_TR[1]):.3f} w4 {E19_TR[0] / max(1, E19_TR[1]):.3f} | val loss {val_loss:.4f} unguided w1 {E19_V[3] / max(1, E19_V[1]):.3f} w2 {E19_V[2] / max(1, E19_V[1]):.3f} w4 {E19_V[0] / max(1, E19_V[1]):.3f}"\n')   # [E19-w2]
s = R(s, 'vle += ema_model(batch["image"].to(dev), batch["pixel"].to(dev)).mean().item(); nve += 1',
      '_r = ema_model(batch["image"].to(dev), batch["pixel"].to(dev)); vle += _r[:, 0].mean().item(); nve += 1; E19_E[0] += _r[:, 1].sum().item(); E19_E[1] += _r[:, 2].sum().item(); E19_E[2] += _r[:, 5].sum().item(); E19_E[3] += _r[:, 6].sum().item()')
s = R(s, "    vle = 0; nve = 0", "    vle = 0; nve = 0; E19_E = [0.0, 0.0, 0.0, 0.0]")
s = R(s, 'VAL_MSG += f" | ema {val_ema:.4f}"', 'VAL_MSG += f" | ema {val_ema:.4f} unguided w1 {E19_E[3] / max(1, E19_E[1]):.3f} w2 {E19_E[2] / max(1, E19_E[1]):.3f} w4 {E19_E[0] / max(1, E19_E[1]):.3f}"\n'
      '    _w2e = E19_E[2] / max(1, E19_E[1])   # [E19-w2] extra checkpoint: EMA with the best unguided within-2px (final pick = Curve-PQ in PLAN step 1)\n'
      '    if _w2e > E19_BEST_W2: E19_BEST_W2 = _w2e; torch.save({"epoch": ep, "state_dict": ema.state_dict(), "w2": _w2e}, "checkpoints/best_w2_ema.pth"); VAL_MSG += " (best w2 ema)"')
s = R(s, "ema = copy.deepcopy(net).eval(); EMA_D = 0.999; best_ema = float('inf')",
      "ema = copy.deepcopy(net).eval(); EMA_D = 0.999; best_ema = float('inf'); E19_BEST_W2 = torch.load('checkpoints/best_w2_ema.pth', map_location='cpu')['w2'] if os.path.exists('checkpoints/best_w2_ema.pth') else -1.0")   # [E19-w2] survives resume
s = R(s, "_vx, _vy = [], []", "_vx, _vy, _vg = [], [], []")
s = R(s, "    PART_OF[_w] = _p; _a, _b = crops_of(_w, 999)", "    PART_OF[_w] = _p; MODE_OF[_w] = _mode_of(f\"{find('train_images_' + _p)}/{_w}.tif\"); _a, _b = crops_of(_w, 999)")   # [E19-val] MODE_OF had training wells only (comment kept out of the cell line: it swallowed the appends)
s = R(s, "_vx.append(_a[:8]); _vy.append(_b[:8])", "_vx.append(_a[:8]); _vy.append(_b[:8]); _vg += [E19_KIND.get(_w, 'colour')] * len(_a[:8])")
s = R(s, "VX, VY = np.concatenate(_vx), np.concatenate(_vy); del _vx, _vy",
      "VX, VY = np.concatenate(_vx), np.concatenate(_vy); VG = np.array(_vg); del _vx, _vy, _vg\n"
      "E19_VL = {k: DataLoader(CropDS(VX[VG == k], VY[VG == k], lambda i, m: (i, m)), batch_size=BS, shuffle=False, num_workers=2) for k in ('colour', 'bin', 'pal') if (VG == k).any()}\n"
      "print('[E19-val] val crops per kind', {k: int((VG == k).sum()) for k in ('colour', 'bin', 'pal')}, '| test share bin+pal 0.37', flush=True)\n"
      "E19_W = {'colour': 0.624, 'bin': 0.192, 'pal': 0.184}   # test mode shares\n"
      "def e19_kinds(mdl):\n"
      "    out = {}\n"
      "    with torch.no_grad():\n"
      "        for k, dl in E19_VL.items():\n"
      "            h = n = hg = ng = h2 = hg2 = 0\n"
      "            for b in dl: r = mdl(b['image'].to(dev), b['pixel'].to(dev)); h += r[:, 1].sum().item(); n += r[:, 2].sum().item(); hg += r[:, 3].sum().item(); ng += r[:, 4].sum().item(); h2 += r[:, 5].sum().item(); hg2 += r[:, 7].sum().item()\n"
      "            out[k] = h2 / max(1, n); out[k + '_g'] = hg2 / max(1, ng); out[k + '_w4'] = h / max(1, n)   # [E19-w2] main = within 2 px\n"
      "    w = sum(E19_W[k] for k in out if k in E19_W); out['test_w'] = sum(E19_W[k] * v for k, v in out.items() if k in E19_W) / max(w, 1e-9)\n"
      "    return out")
s = R(s, '    VAL_MSG += f" | rendered bin', '    model.eval(); _kk = e19_kinds(model); VAL_MSG += " | RAW unguided within2px by kind (_g = guided rows w2, _w4 = within4px) " + " ".join(f"{k} {v:.3f}" for k, v in _kk.items())   # [E19-val]\n    VAL_MSG += f" | rendered bin')
s = s.replace("_a[:8]", "_a[:4]").replace("_b[:8]", "_b[:4]").replace("len(VX) // 8", "len(VX) // 4")   # [E19-split] 302 val wells x 4 crops
s = R(s, "scaler.step(optimizer); scaler.update();", "scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(optimizer); scaler.update();")   # [E19-clip] grad norm 1.0: ECG 5th final_*.yaml:144, 14th config_predictor.yaml:42, 6th engine.py:69 (no ablation number)
s = R(s, "pick_bs([56, 40, 28, 20, 14])", "pick_bs([28, 20, 14])")   # [E19-fix3] live dry-run: 28 fits (peak 11.0 GB of 15); 56/40 OOM and leaked ~10 GB, so 28 then failed
s = R(s, "        except torch.cuda.OutOfMemoryError:\n            net.zero_grad(set_to_none=True); torch.cuda.empty_cache()", "        except (torch.cuda.OutOfMemoryError, RuntimeError) as _e:\n            if not isinstance(_e, torch.cuda.OutOfMemoryError) and 'CUDNN_STATUS' not in str(_e) and 'out of memory' not in str(_e): raise\n            del _e; net.zero_grad(set_to_none=True); import gc; gc.collect(); torch.cuda.empty_cache()")   # [E19-fix3] cuDNN OOM shows as CUDNN_STATUS_INTERNAL_ERROR
if not SMOKE:   # [E19-time] OneCycle shape (pct_start 0.05, cos, div 25, final_div 1000) over TIME, ending one epoch before the guard
    s = R(s, "scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,", """class E19TimeLR:
    \"\"\"[E19-time] OneCycleLR shape driven by wall time: progress = elapsed / budget, budget = until (guard - one epoch)\"\"\"
    def __init__(self, opt, max_lr, end_t, p0=0.0):
        self.opt, self.max, self.end_t, self.p0, self.t0 = opt, max_lr, end_t, p0, time.time(); self.step()
    def prog(self): return min(1.0, self.p0 + (1 - self.p0) * (time.time() - self.t0) / max(1.0, self.end_t - self.t0))
    def lr(self, p):
        lo, hi, fin = self.max / 25.0, self.max, self.max / 25.0 / 1000.0
        if p < 0.05: return hi + (lo - hi) * (1 + math.cos(math.pi * p / 0.05)) / 2
        return fin + (hi - fin) * (1 + math.cos(math.pi * (p - 0.05) / 0.95)) / 2
    def step(self):
        for g in self.opt.param_groups: g["lr"] = self.lr(self.prog())
    def state_dict(self): return {"prog": self.prog()}
    def load_state_dict(self, d): self.p0, self.t0 = float(d["prog"]), time.time(); self.step()
import math
E19_LR_END = T_START + float(os.environ.get("GUARD_H", 11.7)) * 3600 - float(os.environ.get("E19_EPOCH_S", 480))   # measured 426 s/epoch (timing-live-v2) + margin
scheduler = E19TimeLR(optimizer, cfg.learning_rate, E19_LR_END) if True else torch.optim.lr_scheduler.OneCycleLR(optimizer,""")
s = R(s, "epoch=ep, best_loss=best_loss, epochs=EPOCHS,", "epoch=ep, best_loss=best_loss, ema=ema.state_dict(), best_ema=best_ema, epochs=EPOCHS,")   # [E19-rev] EMA in the resume state (GPT review H13)
s = R(s, "scaler.load_state_dict(_st[\"scaler\"])", "scaler.load_state_dict(_st[\"scaler\"]); ema.load_state_dict(_st[\"ema\"]) if \"ema\" in _st else ema.load_state_dict(net.state_dict()); best_ema = _st.get(\"best_ema\", best_ema)   # [E19-rev] EMA restored with the model")
s = R(s, "coordxy = torch.stack([coordx, coordy], dim=1).reshape(1, 2, h, w)", "coordxy = torch.stack([coordx, coordy], dim=0).reshape(1, 2, h, w)")   # [E19-rev] donor CoordConv bug: dim=1 + reshape interleaved the x / y planes (GPT review H5, user OK 2026-12-07)
c[10]["source"] = s
c[9]["source"] = "## 4. E19 tracer: E11 net + 5-ch input (ECG 7th) + per-row heatmap soft CE (ECG 5th) + aux all-curves BCE (ECG 9th)\n"
# [E19-hard] hard stop INSIDE an epoch (user 2026-12-08): at 11 h 45 min the batch loop breaks, the epoch is validated + saved, training ends
# (Kaggle kills at 12 h; validation + save + summary fit in the 15 min left). The per-epoch guard (GUARD_H 11.7) stays as is.
_hits = 0
for _i in range(len(c)):
    _s = S(_i)
    if "        if batch_idx >= steps_per_epoch: break\n" in _s:
        _s = R(_s, "        if batch_idx >= steps_per_epoch: break\n",
               "        if batch_idx >= steps_per_epoch: break\n"
               "        if time.time() > E19_HARD_T: E19_HARD = True; print(f\"WARNING hard stop at {(time.time() - T_START) / 3600:.2f} h inside epoch {ep + 1} (step {batch_idx})\", flush=True); break   # [E19-hard]\n")
        _s = R(_s, "for ep in range(START_EP, EPOCHS):\n",
               "E19_HARD_T = T_START + float(os.environ.get(\"E19_HARD_H\", 11.75)) * 3600; E19_HARD = False   # [E19-hard]\nfor ep in range(START_EP, EPOCHS):\n")
        _s = R(_s, "    _need_s = ep_time + ",
               "    if E19_HARD: E7_STOPPED = ep + 1; break   # [E19-hard] epoch cut by the hard stop: already validated + saved\n    _need_s = ep_time + ")
        c[_i]["source"] = _s; _hits += 1
assert _hits == 1, _hits
c[0]["source"] = "# E19 tracer train" + (" (SMOKE)" if SMOKE else "") + ": E11 ConvNeXtV2 Coord-U-Net, 5 ch (RGB + guide + others), per-row heatmap CE, from E11 weights\n"
slug = "rogii2-e19-train" + ("-smoke" if SMOKE else "")
bd.write(c, HERE, slug)
p = HERE + f"{slug}/kernel-metadata.json"; md = json.load(open(p)); md["kernel_sources"] = []; json.dump(md, open(p, "w"), indent=1)
print("built", slug)
