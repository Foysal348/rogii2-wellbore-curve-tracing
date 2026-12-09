"""Build Experiment 12 notebooks from the E7 notebooks: E7 recipe (EfficientNetV2-S U-Net, S1 decoy + S5 thin GT + S7
photometric, 500 wells x 26 epochs, [E7-mem] fixes) plus an INSTANCE EMBEDDING head trained on the GT curve ids.

Changes (tag [E12]):
- crops: label memmap gets a 2nd channel = instance ids (GT polylines drawn 3 px wide with value index+1; pixels where two
  curves overlap are set to 0 = ignored). Channel 0 stays the 1-px thin GT used by the semantic loss.
- model: smp Unet with 1 + EMB_DIM output channels (channel 0 = curve logits, 1.. = embedding).
- loss: E7 loss on channel 0 + EMB_W * discriminative loss (De Brabandere 2017: pull margin 0.5, push margin 1.5,
  reg 0.001, per-instance averaged, fp32) on channels 1.. over the instance pixels of each crop.
- inference: prob (flip TTA, unchanged) + embedding of the un-flipped pass at the skeleton pixels of prob >= 0.4, saved
  per well as emb/<split>/<id>.npz (y, x int32; e int8 = clip(round(16 e))). Val and test.
- disk: test prob cap 7 GB, embeddings cap 4 GB, only the last 2 epoch checkpoints kept.
- ids/metadata: hosen42/rogii2-e12-full and hosen42/rogii2-e12-smoke.

Usage: python build_e12.py   (writes ./rogii2-e12-full/ and ./rogii2-e12-smoke/)
"""
import json, os, copy

HERE = os.path.dirname(os.path.abspath(__file__))
E7 = os.path.join(HERE, "..", "..", "..", "Experiment 7 - Full run (S1+S5+S7, final decoder)", "Experiment Notebooks",
                  "Claude Notebooks")


def rep(s, old, new, count=1):
    n = s.count(old)
    assert n == count, f"expected {count} x {old[:80]!r}, found {n}"
    return s.replace(old, new)


EMB_CODE = r'''
# [E12] begin
# instance embedding head: discriminative loss (De Brabandere et al. 2017, arXiv 1708.02551) on the GT curve ids
EMB_DIM, EMB_W = int(os.environ.get("EMB_DIM", 8)), float(os.environ.get("EMB_W", 0.5))
EMB_DV, EMB_DD, EMB_REG, EMB_MAXPIX = 0.5, 1.5, 0.001, 6000
def disc_loss(e, inst):
    """e (N, D, H, W) float32 embeddings, inst (N, H, W) int64 ids (0 = ignore). Mean over crops with >= 1 instance."""
    tot, n_ok = e.new_zeros(()), 0
    for n in range(e.shape[0]):
        lab = inst[n].reshape(-1); sel = torch.nonzero(lab > 0).squeeze(1)
        if sel.numel() < 8: continue
        if sel.numel() > EMB_MAXPIX: sel = sel[torch.randperm(sel.numel(), device=sel.device)[:EMB_MAXPIX]]
        ev = e[n].reshape(e.shape[1], -1)[:, sel].t(); l = lab[sel]
        u, inv = torch.unique(l, return_inverse=True); K = len(u)
        cnt = torch.bincount(inv, minlength=K).float().unsqueeze(1)
        mu = torch.zeros(K, ev.shape[1], device=e.device).index_add_(0, inv, ev) / cnt
        d = (ev - mu[inv]).norm(dim=1)
        pull = (torch.zeros(K, device=e.device).index_add_(0, inv, F.relu(d - EMB_DV) ** 2) / cnt.squeeze(1)).mean()
        push = e.new_zeros(())
        if K > 1:
            dm = torch.cdist(mu, mu); off = ~torch.eye(K, dtype=torch.bool, device=e.device)
            push = (F.relu(2 * EMB_DD - dm[off]) ** 2).mean()
        tot = tot + pull + push + EMB_REG * mu.norm(dim=1).mean(); n_ok += 1
    return tot / max(1, n_ok)
E12_EMB_DIR = os.path.abspath("emb"); E12_EMB_MAX = float(os.environ.get("EMB_MAX", 4e9))
E12_EMB_BYTES = Value('d', 0.0)
def save_emb(prob, emb_path, wid, split):
    """[E12] embeddings at the skeleton pixels of prob >= 0.4 -> emb/<split>/<id>.npz (y, x int32, e int8 = 16 x emb)"""
    import io
    from skimage.morphology import skeletonize
    try:
        z = np.load(emb_path); os.remove(emb_path); ys, xs, ev = z["y"], z["x"], z["e"]
        sk = skeletonize(prob >= 102); keep = sk[ys, xs]
        q = np.clip(np.rint(ev[keep].astype(np.float32) * 16), -127, 127).astype(np.int8)
        b = io.BytesIO(); np.savez_compressed(b, y=ys[keep].astype(np.int32), x=xs[keep].astype(np.int32), e=q); nb = b.tell()
        with E12_EMB_BYTES.get_lock():
            if E12_EMB_BYTES.value + nb > E12_EMB_MAX:
                print(f"WARNING [E12] embedding of {wid} not saved: cap reached", flush=True); return 0
            E12_EMB_BYTES.value += nb
        os.makedirs(f"{E12_EMB_DIR}/{split}", exist_ok=True); open(f"{E12_EMB_DIR}/{split}/{wid}.npz", "wb").write(b.getvalue())
        return nb
    except Exception as e:
        print(f"WARNING [E12] embedding of {wid} not saved: {e!r:.120}", flush=True); return 0
# [E12] end
'''


def patch(src_nb, run, smoke):
    nb = json.load(open(src_nb))
    cells = nb["cells"]
    get = lambda i: "".join(cells[i]["source"]) if isinstance(cells[i]["source"], list) else cells[i]["source"]
    def put(i, s): cells[i]["source"] = s
    found = {}
    for i, c in enumerate(cells):
        if c["cell_type"] != "code": continue
        s = get(i)
        if 'E6_RUN, E6_SEED = "E7", 0' in s:
            s = rep(s, 'E6_RUN, E6_SEED = "E7", 0', 'E6_RUN, E6_SEED = "E12", 0   # [E12] instance embedding head'); found["c2"] = 1
        if "def crop_buffer(slot, n, mode):" in s:
            s = rep(s, 'np.memmap(fy, np.uint8, mode, shape=(n * CROPS, C, C))', 'np.memmap(fy, np.uint8, mode, shape=(n * CROPS, C, C, 2))   # [E12] ch0 thin GT, ch1 instance ids')
            s = rep(s, 'xs_, ys_ = np.full((CROPS, C, C, 3), 255, np.uint8), np.zeros((CROPS, C, C), np.uint8)', 'xs_, ys_ = np.full((CROPS, C, C, 3), 255, np.uint8), np.zeros((CROPS, C, C, 2), np.uint8)   # [E12]')
            s = rep(s, "need = 2.2 * TRAIN_WELLS * CROPS * C * C * 4", "need = 2.2 * TRAIN_WELLS * CROPS * C * C * 5   # [E12] 2 label channels")
            found["buf"] = 1
        if "def crops_of(wid, ep=0):" in s:
            s = rep(s, "xs_, ys_ = np.zeros((CROPS, C, C, 3), np.uint8) + 255, np.zeros((CROPS, C, C), np.uint8)",
                    "xs_, ys_ = np.zeros((CROPS, C, C, 3), np.uint8) + 255, np.zeros((CROPS, C, C, 2), np.uint8)   # [E12] ch1 = instance ids")
            s = rep(s, "ys_[t, :h, :w_] = M[y0:y0 + h, x0:x0 + w_]", "ys_[t, :h, :w_, 0] = M[y0:y0 + h, x0:x0 + w_]   # [E12]")
            s = rep(s, "add_decoy(xs_[t, :h, :w_], ys_[t, :h, :w_], y0, x0, G, drng)", "add_decoy(xs_[t, :h, :w_], ys_[t, :h, :w_, 0], y0, x0, G, drng)")
            s = rep(s, "ys_[t, :h, :w_] = thin_mask(G, y0, x0, h, w_)", "ys_[t, :h, :w_, 0] = thin_mask(G, y0, x0, h, w_)   # [E12]\n        ys_[t, :h, :w_, 1] = inst_mask(G, y0, x0, h, w_)   # [E12] instance ids for the embedding loss")
            s = rep(s, "def crops_of(wid, ep=0):", '''def inst_mask(rows, y0, x0, h, w, thickness=3):
    """[E12] instance ids of the GT polylines in the crop (index+1, drawn 3 px wide); overlaps of 2 curves -> 0 (ignored)"""
    import cv2
    out = np.zeros((h, w), np.uint8); hits = np.zeros((h, w), np.uint8)
    for k, r in enumerate(rows):
        if r["ymin"] > y0 + h + 2 or r["ymin"] + len(r["x"]) < y0 - 2: continue
        one = np.zeros((h, w), np.uint8)
        for P in r["pieces"]:
            m = (P[:, 1] >= y0 - 3) & (P[:, 1] <= y0 + h + 2)
            if not m.any(): continue
            m = m | np.r_[m[1:], False] | np.r_[False, m[:-1]]
            idx = np.flatnonzero(m)
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                q = np.rint(P[run] - np.array([x0, y0], np.float32)).astype(np.int32).reshape(-1, 1, 2)
                if len(q) == 1: q = np.concatenate([q, q])
                cv2.polylines(one, [q], False, 1, thickness=thickness, lineType=cv2.LINE_8)
        if one.any():
            hits += one; out[one > 0] = (k % 254) + 1
    out[hits > 1] = 0
    return out
def crops_of(wid, ep=0):''')
            found["crops"] = 1
        if "def save_test_prob(prob, wid):" in s:
            s = rep(s, 'TEST_PROB_MAX = float(os.environ.get("TEST_PROB_MAX", 9e9))', 'TEST_PROB_MAX = float(os.environ.get("TEST_PROB_MAX", 7e9))   # [E12] room for the embeddings')
            s = rep(s, "def post(args):", EMB_CODE + "\ndef post(args):")
            s = rep(s, '''    image = np.asarray(Image.open(path).convert("RGB")); prob = np.load(prob_path); os.remove(prob_path)
    if ex is None:''', '''    image = np.asarray(Image.open(path).convert("RGB")); prob = np.load(prob_path); os.remove(prob_path)
    _wid = os.path.basename(path)[:-4]; _eb = save_emb(prob, prob_path[:-4] + "_emb.npz", _wid, "test" if ex is None else "val")   # [E12]
    if ex is None:''')
            found["post"] = 1
        if "class SegNet(nn.Module):" in s:
            s = rep(s, 'in_channels=3, classes=1); s.encoder = enc; break', 'in_channels=3, classes=1 + EMB_DIM); s.encoder = enc; break   # [E12] + embedding channels')
            s = rep(s, "E6_THIN = float(np.mean(Ytr));", "E6_THIN = float(np.mean(Ytr[..., 0]));")
            s = rep(s, '''def loss_fn(logits, y):
    logits = logits.float(); p = torch.sigmoid(logits)''', '''def loss_fn(out, y, inst=None):
    logits = out[:, :1].float(); p = torch.sigmoid(logits)   # [E12] channel 0 = curve logits''')
            s = rep(s, '''    return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + dice.mean()''',
                    '''    base = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + dice.mean()
    if inst is None or EMB_W <= 0: return base
    return base + EMB_W * disc_loss(out[:, 1:].float(), inst)   # [E12] discriminative embedding loss''')
            s = rep(s, '''        y = torch.from_numpy(Ytr[idx]).to(dev).float().unsqueeze(1)
        if rng.random() < .5: x, y = x.flip(3), y.flip(3)                       # augmentation: flips and brightness
        if rng.random() < .5: x, y = x.flip(2), y.flip(2)''', '''        _yy = torch.from_numpy(Ytr[idx]).to(dev); y = _yy[..., 0].float().unsqueeze(1); inst = _yy[..., 1].long()   # [E12]
        if rng.random() < .5: x, y, inst = x.flip(3), y.flip(3), inst.flip(2)                       # augmentation: flips and brightness
        if rng.random() < .5: x, y, inst = x.flip(2), y.flip(2), inst.flip(1)''')
            s = rep(s, "        loss = loss_fn(logits, y)\n", "        loss = loss_fn(logits, y, inst)   # [E12]\n")
            s = rep(s, 'torch.save(net.state_dict(), f"checkpoints/unet_ep{ep + 1:02d}.pt")',
                    'torch.save(net.state_dict(), f"checkpoints/unet_ep{ep + 1:02d}.pt"); [os.remove(f"checkpoints/unet_ep{e:02d}.pt") for e in range(1, ep) if os.path.exists(f"checkpoints/unet_ep{e:02d}.pt")]   # [E12] keep the last 2')
            s = s.replace("print(f\"epoch {ep + 1}/{EPOCHS} loss~", "print(f\"[E12] epoch {ep + 1}/{EPOCHS} loss~", 1)
            found["model"] = 1
        if "def predict(image, k=0):" in s:
            s = rep(s, '''            pr =(torch.sigmoid(m(t).float()) + torch.sigmoid(m(t.flip(3)).float()).flip(3)) / 2   # [E4] flip TTA: mean of original + h-flip
            p = (pr * 255).round().byte().cpu().numpy()[:, 0]''', '''            o1 = m(t).float(); o2 = m(t.flip(3)).float()                  # [E12] channel 0 = curve, 1.. = embedding
            pr = (torch.sigmoid(o1[:, :1]) + torch.sigmoid(o2[:, :1]).flip(3)) / 2   # [E4] flip TTA: mean of original + h-flip
            p = (pr * 255).round().byte().cpu().numpy()[:, 0]
            em = o1[:, 1:].half().cpu().numpy()                             # [E12] embedding of the un-flipped pass''')
            s = rep(s, '''    H, W, _ = image.shape; out = np.zeros((H, W), np.uint8); side = TILE + 2 * OVERLAP''',
                    '''    H, W, _ = image.shape; out = np.zeros((H, W), np.uint8); side = TILE + 2 * OVERLAP; EY, EX, EE = [], [], []   # [E12]''')
            s = rep(s, '''            out[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]
    return out''', '''            out[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]
            ty, tx = np.nonzero(p[j, oy:oy + hh, ox:ox + ww] >= 77)        # [E12] embeddings kept where prob >= 0.3
            EY.append(ty + y); EX.append(tx + x); EE.append(em[j][:, oy + ty, ox + tx].T)
    if EMB_OUT is not None:
        np.savez(EMB_OUT, y=np.concatenate(EY or [np.zeros(0, np.int64)]).astype(np.int32), x=np.concatenate(EX or [np.zeros(0, np.int64)]).astype(np.int32),
                 e=np.concatenate(EE) if EE else np.zeros((0, EMB_DIM), np.float16))
    return out''')
            s = rep(s, "@torch.no_grad()\ndef predict(image, k=0):", "EMB_OUT = None   # [E12] per-call path of the sparse embedding file (set inside predict)\n@torch.no_grad()\ndef predict(image, k=0, emb_out=None):")
            s = rep(s, '    d, m = devices[k], nets[k]\n', '    d, m = devices[k], nets[k]; EMB_OUT = emb_out   # [E12]\n')
            s = rep(s, '''    image = np.asarray(Image.open(path).convert("RGB")); prob_path = f"/tmp/prob/{os.path.basename(path)[:-4]}.npy"
    np.save(prob_path, predict(image, k)); return prob_path''', '''    image = np.asarray(Image.open(path).convert("RGB")); prob_path = f"/tmp/prob/{os.path.basename(path)[:-4]}.npy"
    np.save(prob_path, predict(image, k, prob_path[:-4] + "_emb.npz")); return prob_path   # [E12] + sparse embeddings''')
            found["predict"] = 1
        if 'json.dump(SUMMARY, open("e7_summary.json", "w")' in s:
            s = rep(s, 'json.dump(SUMMARY, open("e7_summary.json", "w")', 'SUMMARY["emb_gb"] = E12_EMB_BYTES.value / 1e9; json.dump(SUMMARY, open("e12_summary.json", "w")')
            found["end"] = 1
        put(i, s)
    assert set(found) == {"c2", "buf", "crops", "post", "model", "predict", "end"}, found
    md = get(0)
    cells[0]["source"] = ("# Experiment 12: E7 recipe + instance embedding head (discriminative loss on GT curve ids)\n"
                          "Built by `build_e12.py` from the E7 notebook; changes are tagged `[E12]`.\n\n" + md)
    out_dir = os.path.join(HERE, run); os.makedirs(out_dir, exist_ok=True)
    json.dump(nb, open(os.path.join(out_dir, f"{run}.ipynb"), "w"), indent=1)
    meta = json.load(open(os.path.join(os.path.dirname(src_nb), "kernel-metadata.json")))
    meta.update(id=f"hosen42/{run}", title=run, code_file=f"{run}.ipynb", is_private=True)
    json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=1)
    print("built", out_dir)


patch(os.path.join(E7, "rogii2-e7-full", "rogii2-e7-full.ipynb"), "rogii2-e12-full", False)
patch(os.path.join(E7, "rogii2-e7-smoke", "rogii2-e7-smoke.ipynb"), "rogii2-e12-smoke", True)
