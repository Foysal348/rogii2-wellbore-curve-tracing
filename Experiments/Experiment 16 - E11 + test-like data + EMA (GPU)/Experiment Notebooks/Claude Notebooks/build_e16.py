# E16 training kernel = E11 (ConvNeXtV2-T Coord-U-Net, build_donor.make_train) + four changes, everything else unchanged:
#  [E16-render] C5: colour wells rendered like test scans (render_mode.py, checked in rogii2-e13-check: every binary stat and
#               5/8 palette stats inside the real test IQR, the other 3 just outside). Binary: gray < U(160, 200). Palette: whole
#               well resized by s ~ U(0.47, 0.58) on both axes (test 'P' vs colour: x 0.535, y 0.51), mapped to one of 60 real test
#               palettes, Floyd-Steinberg p 0.7; GT polylines + zones scaled by s. Epoch mix: real '1' 10 %, real 'P' 10 %,
#               colour 80 % of which 19 % -> binary, 19 % -> palette (=> ~25 % binary, ~25 % palette, ~50 % colour, vs 38 % before
#               drawn from only the few real '1' / 'P' wells).
#  [E16-b12]    C7: b12 wells that are not validation wells join the training pool.
#  [E16-decoy]  C6: S1 parallel decoy back on (p 0.25; E6-S1 was positive on both seeds).
#  [E16-ema]    D2: EMA 0.999 of the weights; best_ema.pth by val loss of the EMA weights, last_ema.pth, epoch_ema_XXXX.pth.
# Usage: python build_e16.py [smoke]
import os, sys, importlib.util, copy
sys.argv, ARGS = [sys.argv[0]], sys.argv[1:]
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
EX = os.path.normpath(os.path.join(HERE, "..", "..", "..")) + "/"
E11 = EX + "Experiment 11 - ConvNeXtV2 Coord-U-Net (GPU)/Experiment Notebooks/Claude Notebooks/"
spec = importlib.util.spec_from_file_location("bd", E11 + "build_donor.py"); bd = importlib.util.module_from_spec(spec); spec.loader.exec_module(bd)
RENDER = open(EX + "Experiment 13 - Test-like rendering (CPU)/Experiment Notebooks/Claude Notebooks/render_mode.py", encoding="utf-8").read()
SMOKE = "smoke" in ARGS; EPOCHS = 3 if SMOKE else 95

def S(c, i): return c[i]["source"] if isinstance(c[i]["source"], str) else "".join(c[i]["source"])
def R(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:80]); return s.replace(a, b)

c = bd.make_train("e11", SMOKE, EPOCHS)

# ---- cell 6: b12 pool, render module + test palettes, crops_of
s = S(c, 6)
s = R(s, "for p in [f'b{k:02d}' for k in range(1, 12)] for i in", "for p in [f'b{k:02d}' for k in range(1, 13)] for i in")
s = R(s, "def crops_of(wid, ep=0):\n", "# [E16-render] begin (render_mode.py of E13, verbatim)\n" + RENDER.replace('"""', "'''") + '''
E13_PALS = test_palettes([p for p, m in zip(_te, TEST_MODES) if m == "P"])
P_BIN, P_PAL, S_LO, S_HI = 0.19, 0.19 if E13_PALS else 0.0, 0.47, 0.58   # no palettes found -> no palette renders
E16_RENDERED = (Value('i', 0), Value('i', 0))   # (binary, palette) wells rendered
print(f"[E16-render] test palettes {len(E13_PALS)} | colour wells -> binary {P_BIN}, palette {P_PAL} (scale U({S_LO}, {S_HI}))", flush=True)
def _scaled_rows(rows, s):
    cur = []
    for r in rows:
        cc = []
        for P in r["pieces"]: cc += [[float(x) * s, float(y) * s] for x, y in P] + [None]
        cur.append(cc[:-1])
    return gt_rows(cur)
# [E16-render] end
def crops_of(wid, ep=0):
''')
s = R(s, """    M = np.asarray(Image.open(f"{find('train_masks_' + part)}/{wid}.png")) > 0\n""",
      """    M = np.asarray(Image.open(f"{find('train_masks_' + part)}/{wid}.png")) > 0
    _r16 = np.random.default_rng(zlib.crc32(f"{wid}-{ep}-s{SEED}-e16".encode())); _u = _r16.random(); _s16 = None   # [E16-render]
    if ep != 999 and MODE_OF.get(wid) in ("RGB", "RGBA") and _u < P_BIN + P_PAL:
        if _u < P_BIN:
            X = to_binary(X, _r16)
            with E16_RENDERED[0].get_lock(): E16_RENDERED[0].value += 1
        else:
            _s16 = float(_r16.uniform(S_LO, S_HI)); X = to_palette(X, _r16, E13_PALS, _s16, _s16)
            M = cv2.resize(M.astype(np.uint8), (X.shape[1], X.shape[0]), interpolation=cv2.INTER_AREA) > 0
            with E16_RENDERED[1].get_lock(): E16_RENDERED[1].value += 1
""")
s = R(s, "    Z = ZONE_OF.get(wid, np.zeros((0, 4)))\n",
      "    Z = ZONE_OF.get(wid, np.zeros((0, 4)))\n    if _s16 is not None and len(Z): Z = np.asarray(Z, np.float64) * _s16   # [E16-render] zones scaled with the image\n")
s = R(s, """    G = _gt_load(wid)["rows"]; drng""", """    G = _gt_load(wid)["rows"]
    if _s16 is not None: G = _scaled_rows(G, _s16)   # [E16-render] GT polylines scaled with the image
    drng""")
s = R(s, "        if drng.random() < 0.0:   # [DONOR-ADAPT 6] E7 decoy off (not in the donor)", "        if drng.random() < 0.25:   # [E16-decoy] S1 decoy back on")
# [E16-fix2] binary wells (real '1' or rendered binary): the decoy may paint a grey stroke -> re-threshold the crop so it stays bilevel
s = R(s, "        ys_[t, :h, :w_] = thin_mask(G, y0, x0, h, w_)", "        if _bin16: _g = xs_[t].mean(2) < 128; xs_[t] = np.where(_g[..., None], 0, 255).astype(np.uint8)   # [E16-fix2]\n"
      "        ys_[t, :h, :w_] = thin_mask(G, y0, x0, h, w_)")
s = R(s, "    H, W = M.shape\n    xs_, ys_", "    _bin16 = MODE_OF.get(wid) == '1' or (ep != 999 and MODE_OF.get(wid) in ('RGB', 'RGBA') and _u < P_BIN)   # [E16-fix2]\n    H, W = M.shape\n    xs_, ys_")
# [E16-fix3] keep 100 non-validation b12 wells out of training: unbiased wells for the filter / selector on E16 maps
s = R(s, "_n0 = len(PART_OF); PART_OF = {i: p for i, p in PART_OF.items() if i not in set(E6_VAL[\"id\"])}",
      "_n0 = len(PART_OF); PART_OF = {i: p for i, p in PART_OF.items() if i not in set(E6_VAL[\"id\"])}\n"
      "E16_HOLD = sorted(i for i, p in PART_OF.items() if p == 'b12'); E16_HOLD = set(pd.Series(E16_HOLD).sample(min(100, len(E16_HOLD)), random_state=1))   # [E16-fix3]\n"
      "PART_OF = {i: p for i, p in PART_OF.items() if i not in E16_HOLD}; print(f'[E16-fix3] {len(E16_HOLD)} b12 wells held out for filter/selector', flush=True)")
c[6]["source"] = s

# ---- cell 8: epoch mix with the rendered share
s = S(c, 8)
s = R(s, "_w = np.array([_tes.get(_grp(MODE_OF[i]), 0) / _trs[_grp(MODE_OF[i])] for i in _all]); _w = _w / _w.sum()",
      "_tgt = {'1': 0.10, 'P': 0.10, 'colour': 0.80}   # [E16-render] real '1' / 'P' 10 % each; colour 80 % (38 % of it rendered as binary / palette)\n"
      "_w = np.array([_tgt[_grp(MODE_OF[i])] / _trs[_grp(MODE_OF[i])] for i in _all]); _w = _w / _w.sum()")
c[8]["source"] = s

# ---- cell 10: EMA
s = S(c, 10)
s = R(s, "scaler = torch.amp.GradScaler('cuda') if cfg.use_amp else None\n", """scaler = torch.amp.GradScaler('cuda') if cfg.use_amp else None
import copy
ema = copy.deepcopy(net).eval(); EMA_D = 0.999; best_ema = float('inf')   # [E16-ema] (ECG 13th / 14th, R1 2nd / 26th)
for _p in ema.parameters(): _p.requires_grad_(False)
@torch.no_grad()
def ema_update():
    for e, p in zip(ema.parameters(), net.parameters()): e.mul_(EMA_D).add_(p.detach(), alpha=1 - EMA_D)
    for e, b in zip(ema.buffers(), net.buffers()): e.copy_(b)
ema_model = LossWrap(ema)
""")
s = R(s, "        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(); scheduler.step()\n",
      "        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(); scheduler.step(); ema_update()   # [E16-ema]\n")
s = R(s, "    val_loss = vl / max(1, nv); VAL_MSG = f\" | val loss {val_loss:.4f}\"\n", """    val_loss = vl / max(1, nv); VAL_MSG = f" | val loss {val_loss:.4f}"
    vle = 0; nve = 0                                   # [E16-ema] val loss of the EMA weights
    with torch.no_grad():
        for batch in val_loader:
            vle += ema_model(batch["image"].to(dev), batch["pixel"].to(dev)).mean().item(); nve += 1
    val_ema = vle / max(1, nve); VAL_MSG += f" | ema {val_ema:.4f}"
    if val_ema < best_ema:
        best_ema = val_ema; torch.save({'epoch': ep, 'state_dict': ema.state_dict(), 'best_loss': best_ema}, "checkpoints/best_ema.pth"); VAL_MSG += " (best ema)"
    VAL_MSG += f" | rendered bin {E16_RENDERED[0].value} pal {E16_RENDERED[1].value} | decoys {E6_DECOY[1].value}/{E6_DECOY[0].value}"
""")
s = R(s, "    if (ep + 1) % 5 == 0: torch.save({'epoch': ep, 'state_dict': net.state_dict()}, f\"checkpoints/epoch_{ep:04d}.pth\")   # [OPT] every 5th (disk)\n",
      "    if (ep + 1) % 5 == 0: torch.save({'epoch': ep, 'state_dict': net.state_dict()}, f\"checkpoints/epoch_{ep:04d}.pth\")   # [OPT] every 5th (disk)\n"
      "    if (ep + 1) % 5 == 0: torch.save({'epoch': ep, 'state_dict': ema.state_dict()}, f\"checkpoints/epoch_ema_{ep:04d}.pth\")   # [E16-ema]\n")
s = R(s, "torch.save({'epoch': ep, 'state_dict': net.state_dict()}, \"checkpoints/last.pth\")\n",
      "torch.save({'epoch': ep, 'state_dict': net.state_dict()}, \"checkpoints/last.pth\")\ntorch.save({'epoch': ep, 'state_dict': ema.state_dict()}, \"checkpoints/last_ema.pth\")   # [E16-ema]\n")
c[10]["source"] = s
c[0]["source"] = ("# E16 train" + (" (SMOKE)" if SMOKE else "") + ": E11 ConvNeXtV2-T Coord-U-Net + test-like binary/palette renders (C5) + b12 wells (C7) + "
                  "decoy (C6) + EMA (D2)\n")
slug = "rogii2-e16-train" + ("-smoke" if SMOKE else "")
bd.write(c, HERE, slug)
print("built", slug)
