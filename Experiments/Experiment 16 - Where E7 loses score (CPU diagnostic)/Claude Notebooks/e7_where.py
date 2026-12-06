"""E16 step 1: where is the score lost on the E7 val maps? (val wells with a local b12 GT mask)

Per well:
  recall : share of GT pixels within 3 px of mask (prob >= 102) / skeleton / skeleton+ridge / CR points (all, and only
           curves with label y=1 = perfect filter) / CRR points (y=1) / FIN points
  miss   : per (GT label, 1600-row window) with >= 200 px, for CR(y=1) and FIN: none / merged / fragment / ok
           (same rules as work/miss_why.py)
  scores : moracle = E7 mask + perfect grouping (each mask pixel takes the nearest GT label <= 3 px, traced per label),
           gor = GT mask + perfect grouping. CR_oracle / FIN_raw come from the E14 fit kernel.
Usage: .venv/bin/python work/e7diag/e7_where.py <cand dir with <id>.pkl> <e7 val_prob dir>
"""
import os, sys, glob, json, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd, cv2
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "data"), os.path.join(ROOT, "src")]
Image.MAX_IMAGE_PIXELS = None
import colour_rows  # noqa: E402
import eval_maskoracle as EM  # noqa: E402

CAND, MAPS = sys.argv[1], sys.argv[2]
THR = 102


def load_prob(wid):
    """same as load_map in e14_cand_src.py"""
    z = np.load(os.path.join(MAPS, f"{wid}.npz")); p = z["prob"]
    x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
    if p.shape == (h, w):
        return p
    full = np.zeros((h, w), np.uint8); full[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p
    return full


def draw(curves, shape):
    """predicted curve id (+1) drawn 1 px wide"""
    own = np.zeros(shape, np.float32)
    for k, cv in enumerate(curves):
        part = []
        for q in list(cv) + [None]:
            if q is None:
                if len(part) > 1:
                    cv2.polylines(own, [np.array(part, np.int32)], False, float(k + 1), 1)
                elif len(part) == 1:
                    x, y = int(part[0][0]), int(part[0][1])
                    if 0 <= y < shape[0] and 0 <= x < shape[1]:
                        own[y, x] = k + 1
                part = []
            else:
                part.append((q[0], q[1]))
    return own.astype(np.int32)


def miss(L, own, wid, tag):
    dom = {}
    for k in np.unique(own[own > 0]):
        l = L[own == k]; dom[k] = np.bincount(l[l > 0]).argmax() if (l > 0).any() else 0
    d, (iy, ix) = ndi.distance_transform_edt(own == 0, return_indices=True)
    near = np.where(d <= 3, own[iy, ix], 0)
    out = []
    for y0 in range(0, L.shape[0], 1600):
        Lw, Nw = L[y0:y0 + 1600], near[y0:y0 + 1600]
        for lab in np.unique(Lw[Lw > 0]):
            sel = Lw == lab
            n = int(sel.sum())
            if n < 200:
                continue
            ids, cnt = np.unique(Nw[sel], return_counts=True)
            cnt, ids = cnt[ids > 0], ids[ids > 0]
            if len(ids) == 0 or cnt.max() < 0.3 * n:
                k = "none"
            elif dom.get(ids[cnt.argmax()]) != lab:
                k = "merged"
            elif cnt.max() / n < 0.7:
                k = "fragment"
            else:
                k = "ok"
            out.append((wid, tag, y0, int(lab), n, k))
    return out


def run(job):
    wid, gt_cell, zone_cell = job
    d = pickle.load(open(os.path.join(CAND, f"{wid}.pkl"), "rb"))
    L = np.asarray(Image.open(os.path.join(ROOT, "data", "train_masks_b12", f"{wid}.png"))).astype(np.int32)
    prob = load_prob(wid)
    if prob.shape != L.shape:
        return None
    m = prob >= THR
    sk = skeletonize(m)
    skr = sk | colour_rows.ridge(prob, THR)
    g = L > 0
    near = lambda b: float((ndi.distance_transform_edt(~b) <= 3)[g].mean()) if b.any() else 0.0
    S = d["sets"]
    own = {"CR_all": draw(S["CR"]["curves"], L.shape),
           "CR_y1": draw([c for c, y in zip(S["CR"]["curves"], S["CR"]["y"]) if y > 0.5], L.shape),
           "CRR_y1": draw([c for c, y in zip(S["CRR"]["curves"], S["CRR"]["y"]) if y > 0.5], L.shape),
           "FIN": draw(S["FIN"]["curves"], L.shape)}
    rec = {"mask": near(m), "skel": near(sk), "skel_ridge": near(skr)}
    rec.update({k: near(v > 0) for k, v in own.items()})
    ms = miss(L, own["CR_y1"], wid, "CR_y1") + miss(L, own["CRR_y1"], wid, "CRR_y1") + miss(L, own["FIN"], wid, "FIN")
    gt, zone = EM.metric._parse_curves(gt_cell, ValueError, wid), EM.metric._parse_zone(zone_cell)
    r_mor = EM.score(gt, EM.per_label(EM.nearest_label(m, L)), zone, wid)
    r_gor = EM.score(gt, EM.per_label(L), zone, wid)
    return dict(id=wid, split=d["split"], **{f"rec_{k}": v for k, v in rec.items()},
                mor_S=r_mor[0], gor_S=r_gor[0]), ms


if __name__ == "__main__":
    sol = pd.read_csv(os.path.join(ROOT, "data", "train_curves_b12.csv"), dtype={"id": str}).set_index("id")
    loc = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ROOT, "data", "train_masks_b12", "*.png"))}
    ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CAND, "*.pkl")))
    ids = [i for i in ids if i in loc and i in sol.index and os.path.exists(os.path.join(MAPS, f"{i}.npz"))]
    print("wells", len(ids), flush=True)
    with Pool(int(os.environ.get("PROCS", 6))) as pool:
        res = [r for r in pool.map(run, [(i, sol.at[i, "curves"], sol.at[i, "zone"]) for i in ids]) if r]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)))
    W = pd.DataFrame([r[0] for r in res]); M = pd.DataFrame(sum([r[1] for r in res], []),
                                                           columns=["id", "set", "y0", "label", "px", "kind"])
    W.to_csv(os.path.join(out, "e7_where_wells.csv"), index=False); M.to_csv(os.path.join(out, "e7_where_miss.csv"), index=False)
    print(W.drop(columns=["id"]).groupby("split").mean().round(4).T.to_string())
    print("all:", W.drop(columns=["id", "split"]).mean().round(4).to_dict())
    print((M.groupby("set").kind.value_counts(normalize=True).round(3)).unstack().to_string())
