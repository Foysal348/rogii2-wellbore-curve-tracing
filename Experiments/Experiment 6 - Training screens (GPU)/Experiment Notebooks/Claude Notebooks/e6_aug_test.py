# Local check of the Experiment 6 augmentations on a synthetic crop: writes before/after PNGs to
# "Experiment Results/aug_checks/" and asserts the basic properties (labels unchanged, shapes, value ranges).
import os, sys
import numpy as np, torch, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e6_aug as A

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Experiment Results", "aug_checks")
os.makedirs(OUT, exist_ok=True)
H = W = 256


def synth(seed=0, h=H, w=W):
    """white page, light grid every 32 px, dark 'text' blobs, 3 curves (A, B crosses A, C runs 10 px right of A)"""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 250, np.uint8)
    for g in range(0, w, 32): img[:, g] = (205, 205, 225)
    for g in range(0, h, 32): img[g, :] = (205, 205, 225)
    for _ in range(4):
        y, x = rng.integers(10, h - 20), rng.integers(150, w - 40)
        cv2.putText(img, "12.5", (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 60, 60), 1)
    ys = np.arange(0, h, 4, dtype=np.float32)
    A_ = 70 + 25 * np.sin(ys / 45); B_ = 40 + 0.6 * ys; C_ = A_ + 10
    curves, msk = [], np.zeros((h, w), np.uint8)
    for xs, col in ((A_, (200, 30, 30)), (B_, (30, 30, 200)), (C_, (30, 140, 30))):
        pts = np.stack([xs, ys], 1)
        q = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [q], False, col, thickness=3, lineType=cv2.LINE_AA)
        cv2.polylines(msk, [q], False, 1, thickness=3)
        curves.append([[float(a), float(b)] for a, b in pts])
    curves[1] = curves[1][:30] + [None] + curves[1][36:]          # a null gap in curve B
    return img, msk, curves


def side(*ims):
    ims = [np.repeat(i[..., None] * 255, 3, 2).astype(np.uint8) if i.ndim == 2 else i for i in ims]
    sep = np.full((ims[0].shape[0], 4, 3), 128, np.uint8)
    out = [ims[0]]
    for i in ims[1:]: out += [sep, i]
    return np.concatenate(out, 1)


img, msk, curves = synth()
rows = A.gt_rows(curves)
assert len(rows) == 3 and all(np.isfinite(r["x"]).sum() > 50 for r in rows)
assert np.isnan(rows[1]["x"]).sum() > 0, "null gap of curve B must stay NaN"

# ---- S2 / S6: crossings + near-parallel
nc, npar, pts = A.pair_stats(rows, want_pts=True)
print(f"pair_stats: crossings {nc}, near-parallel pairs {npar}, hard points {len(pts)}")
assert nc >= 2 and npar >= 1, (nc, npar)          # B crosses A and C; A-C are 10 px apart over all 256 rows
nc2, npar2, _ = A.pair_stats(rows, stride=2)
assert (nc2, npar2) == (nc, npar), ((nc2, npar2), (nc, npar))
hm = A.hard_mask(pts, 0, 0, H, W)
ov = img.copy(); ov[hm > 0] = (0.5 * ov[hm > 0] + [0, 127, 127]).astype(np.uint8)
Image.fromarray(side(img, ov)).save(f"{OUT}/S6_hard_mask.png")

# ---- S1 decoy: both modes, label unchanged, label pixels never overwritten
done = {"copy": 0, "redraw": 0}; seed = 0
while min(done.values()) < 2 and seed < 500:
    x = img.copy(); m0 = msk.copy()
    info = A.add_decoy(x, msk, 0, 0, rows, np.random.default_rng(seed)); seed += 1
    if info is None: continue
    assert (msk == m0).all(); assert (x[msk > 0] == img[msk > 0]).all(), "decoy overwrote a label pixel"
    assert (x != img).any()
    mode = info.split()[-1]
    if done[mode] < 2:
        Image.fromarray(side(img, x, msk)).save(f"{OUT}/S1_decoy_{mode}_{done[mode]}.png"); print("decoy:", info)
    done[mode] += 1
assert min(done.values()) >= 2, done
n_ok = sum(A.add_decoy(img.copy(), msk, 0, 0, rows, np.random.default_rng(s)) is not None for s in range(200))
print(f"decoy applied in {n_ok}/200 attempts on this crop")

# ---- S5 thin GT vs the thick mask
tm = A.thin_mask(rows, 0, 0, H, W)
print(f"S5 positives: thick mask {msk.mean():.4f}, thin {tm.mean():.4f} (ratio {msk.mean() / tm.mean():.2f})")
assert tm.sum() > 0 and (tm[msk == 0].sum() / tm.sum()) < 0.02, "thin line must lie inside the thick mask"
assert tm[100:150].sum() > 0
ov = img.copy(); ov[tm > 0] = (0, 0, 0)
Image.fromarray(side(img, msk, tm, ov)).save(f"{OUT}/S5_thin_mask.png")
tm2 = A.thin_mask(rows, 100, 30, H, W)                                   # offset crop
assert tm2.sum() > 0

# ---- S3 row blanking (labels kept), S7 photometric + robust normalisation, on a batch of 8 crops
xb = torch.from_numpy(np.stack([synth(s)[0] for s in range(8)])).permute(0, 3, 1, 2).float() / 255
xr = A.row_blank(xb.clone(), np.random.default_rng(3))
rb = (xr != xb).any(1).any(2).sum(1)                                   # changed rows per crop
print("S3 rows blanked per crop:", rb.tolist())
assert 0 < (rb > 0).sum() < 8 and int(rb.max()) <= 3 * 21
grid = [side((xb[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8), (xr[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)) for i in range(4)]
Image.fromarray(np.concatenate(grid, 0)).save(f"{OUT}/S3_row_blank.png")
g = torch.Generator(); g.manual_seed(0)
xp = A.photometric(xb.clone(), g, p=1.0)
assert xp.shape == xb.shape and float(xp.min()) >= 0 and float(xp.max()) <= 1
xn = A.robust_norm(xb.clone()); xpn = A.robust_norm(xp)
print(f"S7 photometric mean abs change {float((xp - xb).abs().mean()):.4f}; robust_norm range [{float(xn.min()):.2f}, {float(xn.max()):.2f}],"
      f" background {float(xn.median()):.2f}")
grid = [side(*[(t[i].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8) for t in (xb, xp, xn, xpn)]) for i in range(4)]
Image.fromarray(np.concatenate(grid, 0)).save(f"{OUT}/S7_photometric_and_norm.png")

# ---- S4 tall crop shape (512 x 256)
img4, msk4, curves4 = synth(0, 512, 256)
assert A.thin_mask(A.gt_rows(curves4), 0, 0, 512, 256).shape == (512, 256)
print("all augmentation checks passed; PNGs in", os.path.abspath(OUT))
