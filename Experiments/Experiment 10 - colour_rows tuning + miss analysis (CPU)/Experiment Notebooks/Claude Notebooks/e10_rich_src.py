# %% [markdown]
# # Experiment 10 rich: filter B with richer curve features (METHODS_INVENTORY #53) + b12 well count for #52 (CPU)
# Candidates: E9 cand pickles (CR = colour_rows c5, the E9-B inputs: X = 26 teammate features, y, p_c5; FIN = our E5 decoder).
# New per-curve features (computed here on the E7 val map + image):
#   map along / around the curve: max-prob within 3 px (mean, p10, share >= 0.4), prob std, side-band prob at +-8 px, contrast;
#   colour: Lab std along the curve, distance of the ink to the page background;
#   neighbours / duplicates: curves within 15 px over >= 30 % of shared rows (any length), nearest-neighbour median distance,
#     same-ink neighbours (dE < 25);
#   our-decoder agreement: share of points within 4 px of any FIN point, share covered by the best single FIN curve, FIN count.
# B26 (the 26 features, = E9 B) vs B_rich (26 + new) vs B_new-groups, cross-fit DEV <-> CONFIRM (LightGBM in a child process), keep sweep.

# %%
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, cv2
from PIL import Image
from scipy.spatial import cKDTree
from skimage.color import rgb2lab
Image.MAX_IMAGE_PIXELS = None
from e10_common import *
import curve_feats
T0 = time.time()
C = load_pickles("e9-cand"); IDS = sorted(i for i in C if i in GT.index and i in MAPS)
print("wells", len(IDS), "| native", metric._NATIVE is not None, flush=True)
# #52: how many b12 wells exist and how many are unused (E7 trained on b01-b11 only; 60 b12 are our val wells)
n12 = len(pd.read_csv(find("train_curves_b12.csv"), usecols=["id"])); i12 = len([f for f in os.listdir(find("train_images_b12")) if f.endswith(".tif")])
n_val12 = sum(C[i]["part"] == "b12" for i in IDS)
print(f"[#52] b12 wells: {n12} in train_curves_b12.csv, {i12} images | used as val: {n_val12} | never seen by E7 training and not val: {n12 - 60}", flush=True)
json.dump(dict(b12_rows=n12, b12_images=i12, val_b12=60, unused_b12=n12 - 60), open(f"{OUT}/b12_count.json", "w"))
NEW = ["pm3_mean", "pm3_p10", "pm3_ge40", "p_std", "side_p", "contrast", "L_std", "ab_std", "de_bg",
       "nb15", "nb_dist", "nb_same_ink", "fin_share", "fin_best", "n_fin"]
GROUPS = {"map": NEW[:6], "colour": NEW[6:9], "nbr": NEW[9:12], "fin": NEW[12:]}

def _pts(c): return np.array([q for q in c if q is not None], float)
def _prof(P):
    r, i = np.unique(P[:, 1].astype(np.int64), return_index=True); return r, P[i, 0]

def job(wid):
    t0 = time.time()
    try:
        with cap(600):
            prob = load_map(wid); img = np.asarray(Image.open(img_path(wid, C[wid]["part"])).convert("RGB")); H, W = img.shape[:2]
            cr = C[wid]["sets"]["CR"]["curves"]; fin = C[wid]["sets"]["FIN"]["curves"]
            pm3 = cv2.dilate(prob, np.ones((7, 7), np.uint8))
            rng = np.random.default_rng(0); sy = rng.integers(0, H, 20000); sx = rng.integers(0, W, 20000)
            bg = rgb2lab(np.median(img[sy, sx], 0)[None, None].astype(np.float32) / 255.0)[0, 0]
            ftree = cKDTree(np.concatenate([_pts(c) for c in fin])) if fin else None
            fts = [cKDTree(_pts(c)) for c in fin]
            P_ = [_pts(c) for c in cr]; prof = [_prof(P) for P in P_]
            inks = []
            for P in P_:
                xi = np.clip(np.rint(P[:, 0]).astype(int), 0, W - 1); yi = np.clip(np.rint(P[:, 1]).astype(int), 0, H - 1)
                inks.append(rgb2lab(img[yi, xi][None].astype(np.float32) / 255.0)[0])
            out = []
            for k, P in enumerate(P_):
                xi = np.clip(np.rint(P[:, 0]).astype(int), 0, W - 1); yi = np.clip(np.rint(P[:, 1]).astype(int), 0, H - 1)
                pm = pm3[yi, xi] / 255.0; pv = prob[yi, xi] / 255.0
                side = np.r_[prob[yi, np.clip(xi - 8, 0, W - 1)], prob[yi, np.clip(xi + 8, 0, W - 1)]] / 255.0
                lab = inks[k]; med = np.median(lab, 0)
                r, x = prof[k]; nb, dists, same = 0, [], 0
                for j, (rj, xj) in enumerate(prof):
                    if j == k or rj[-1] < r[0] or rj[0] > r[-1]: continue
                    com, ia, ib = np.intersect1d(r, rj, assume_unique=True, return_indices=True)
                    if len(com) < 0.3 * len(r): continue
                    d = np.abs(x[ia] - xj[ib]); dists.append(np.median(d))
                    if (d <= 15).mean() >= 0.3:
                        nb += 1; same += int(np.linalg.norm(med - np.median(inks[j], 0)) < 25)
                if ftree is not None:
                    dd, _ = ftree.query(P, distance_upper_bound=4.0); fs = float(np.isfinite(dd).mean())
                    fb = max(float(np.isfinite(t.query(P, distance_upper_bound=4.0)[0]).mean()) for t in fts)
                else: fs = fb = 0.0
                out.append([pm.mean(), np.percentile(pm, 10), (pm >= 0.4).mean(), pv.std(), side.mean(), pm.mean() - side.mean(),
                            lab[:, 0].std(), np.hypot(lab[:, 1].std(), lab[:, 2].std()), float(np.linalg.norm(med - bg)),
                            nb, min(dists) if dists else 999.0, same, fs, fb, len(fin)])
        return wid, np.asarray(out, float).reshape(-1, len(NEW)), time.time() - t0, ""
    except Timeout:
        return wid, np.full((len(C[wid]["sets"]["CR"]["curves"]), len(NEW)), np.nan), time.time() - t0, "cap 600 s -> NaN features"
    except Exception as e:
        import traceback; return wid, np.full((len(C[wid]["sets"]["CR"]["curves"]), len(NEW)), np.nan), time.time() - t0, "FAILED " + repr(e)[:200] + traceback.format_exc()[-400:]

POOL = make_pool(4, 4)                                               # [r2 fix] forked after every worker function is defined
XN = {}
order = sorted(IDS, key=lambda w: -len(C[w]["sets"]["CR"]["curves"]))
for n_, (wid, Xn, sec, note) in enumerate(POOL.imap_unordered(job, order, chunksize=1)):
    XN[wid] = Xn; log_jsonl("rich_log.jsonl", dict(id=wid, sec=sec, note=note, n=len(Xn)))
    print(f"  {n_ + 1}/{len(order)} {wid} {len(Xn)} curves {sec:.0f}s {note} | {(time.time() - T0) / 60:.0f} min", flush=True)
np.save(f"{OUT}/rich_X.npy", {w: v.tolist() for w, v in XN.items()}, allow_pickle=True)

# %%
FEATS = curve_feats.FEATS + NEW
def Xof(w, cols):
    X = np.c_[C[w]["sets"]["CR"]["X"], XN[w]] if len(XN[w]) else np.zeros((0, len(FEATS)))
    return X[:, [FEATS.index(c) for c in cols]]
SETS = {"B26": curve_feats.FEATS, "B_rich": FEATS}
for g, cols in GROUPS.items(): SETS[f"B26+{g}"] = curve_feats.FEATS + cols
KEEPS = [0.1, 0.15, 0.2, 0.25, 0.3]; ROWS = []; IMP = []; PBS = {}
POOL.terminate()                                                    # [r2 fix] no Pool alive while the child trainings run
for name, cols in SETS.items():
    P = {}
    for tr, te in (("DEV", "CONFIRM"), ("CONFIRM", "DEV")):
        tri = [i for i in IDS if C[i]["split"] == tr and len(C[i]["sets"]["CR"]["y"])]; tei = [i for i in IDS if C[i]["split"] == te]
        pr, imp = train_predict_sub(np.concatenate([Xof(i, cols) for i in tri]), np.concatenate([C[i]["sets"]["CR"]["y"] for i in tri]), [Xof(i, cols) for i in tei])
        P.update(dict(zip(tei, pr))); IMP.append(dict(set=name, train=tr, top=", ".join(cols[j] for _, j in imp[:10])))
    PBS[name] = P
print("filters trained", flush=True)
POOL = make_pool(4)
for name, cols in SETS.items():
    t = time.time(); P = PBS[name]
    jobs, tags = [], []
    for k in KEEPS:
        for w in IDS: jobs.append((w, [q for q, m in zip(C[w]["sets"]["CR"]["curves"], P[w]) if m >= k])); tags.append((k, w))
    r = []
    for (k, w), (_, sw) in zip(tags, POOL.imap(score_one, jobs, chunksize=4)):
        if sw is None: continue
        s = sw.mean(0); nG = sw[:, 1] + sw[:, 2]
        r.append(dict(cfg=name, kind="B", keep=k, id=w, part=C[w]["part"], split=C[w]["split"], score=s[0], pairs=s[1], missed=s[2], spurious=s[3],
                      S_le2=sw[nG <= 2, 0].mean() if (nG <= 2).any() else np.nan, S_3_6=sw[(nG > 2) & (nG <= 6), 0].mean() if ((nG > 2) & (nG <= 6)).any() else np.nan,
                      S_7p=sw[nG >= 7, 0].mean() if (nG >= 7).any() else np.nan))
    ROWS += r; pd.DataFrame(r).to_csv(f"{OUT}/per_well.csv", mode="a", header=not os.path.exists(f"{OUT}/per_well.csv"), index=False)
    q = pd.DataFrame(r).groupby("keep").score.mean()
    print(f"[{(time.time() - T0) / 60:.1f} min] {name}: {time.time() - t:.0f}s | " + " ".join(f"{k}={v:.4f}" for k, v in q.items()), flush=True)
PW = pd.DataFrame(ROWS); RES = summarize(PW)
for c in ("S_le2", "S_3_6", "S_7p"): RES = RES.merge(PW.groupby(["cfg", "kind", "keep"])[c].mean().reset_index(), on=["cfg", "kind", "keep"])
RES.to_csv(f"{OUT}/results.csv", index=False); pd.DataFrame(IMP).to_csv(f"{OUT}/importance.csv", index=False)
pd.set_option("display.width", 250); print(RES.round(4).to_string(index=False)); print(pd.DataFrame(IMP).to_string(index=False))
print(f"total {(time.time() - T0) / 60:.1f} min", flush=True)
