"""[E13] test-like renderings of a colour well (whole image), used by the training crop sampler and checked in rogii2-e13-check.
Measured on test (E13 render-v1): binary '1' = plain threshold (no dither), ink matches gray < 160..200; palette 'P' = smaller
scan (median W 909 vs 1700), ~23 palette entries, 1-px lines, light dithering (isolated-pixel share 0.028)."""
import numpy as np, cv2
from PIL import Image

def to_binary(X, rng):
    t = rng.uniform(160, 200); g = cv2.cvtColor(X, cv2.COLOR_RGB2GRAY)
    return np.repeat(np.where(g < t, 0, 255).astype(np.uint8)[..., None], 3, 2)

def _pal_image(pal):
    pal = np.asarray(pal, np.uint8).reshape(-1, 3)
    flat = np.concatenate([pal, np.repeat(pal[:1], 256 - len(pal), 0)]).ravel().tolist()   # pad with a real entry, not black
    im = Image.new("P", (1, 1)); im.putpalette(flat); return im

def to_palette(X, rng, pals, sx, sy, p_dither=0.7):
    """resize by (sx, sy) with area averaging, then map to one real test palette (Floyd-Steinberg with p_dither)"""
    H, W = X.shape[:2]; Xs = cv2.resize(X, (max(1, int(round(W * sx))), max(1, int(round(H * sy)))), interpolation=cv2.INTER_AREA)
    d = Image.Dither.FLOYDSTEINBERG if rng.random() < p_dither else Image.Dither.NONE
    return np.asarray(Image.fromarray(Xs).quantize(palette=_pal_image(pals[int(rng.integers(len(pals)))]), dither=d).convert("RGB"))

def scale_rows(rows, sx, sy):
    """gt_rows-style curves (dict ymin, x, pieces) scaled by (sx, sy): pieces scaled, dense x rebuilt by the caller's gt_rows"""
    return [[(P * np.array([sx, sy], np.float32)) for P in r["pieces"]] for r in rows]

def test_palettes(paths, n_max=60):
    """palettes (used entries) of real test 'P' scans"""
    out = []
    for p in paths[:n_max]:
        with Image.open(p) as im:
            if im.mode != "P": continue
            pal = np.array(im.getpalette() or [], np.uint8).reshape(-1, 3)
            h = im.size[1]; idx = np.asarray(im.crop((0, h // 2 - 1024, im.size[0], h // 2 + 1024)))
            used = np.unique(idx); used = used[used < len(pal)]
            if 4 <= len(used) <= 64: out.append(pal[used])
    return out
