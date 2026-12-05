# %% [markdown]
# # Experiment 10: filter B per colour_rows config + candidate ceilings + miss analysis (CPU)
# Inputs: cand/<id>.pkl of the rogii2-e10-sweep* kernels (several rounds are merged per well), E7 val maps, competition data.
# Per config: raw, label oracle (y = crows_filter labels), match oracle (keep exactly the raw curves the official matching
# pairs in some window = the true perfect-filter ceiling), A1 (teammate c5 filter, keep 0.15), B (LightGBM of
# work/crows_filter.py L81-84 retrained, cross-fit DEV <-> CONFIRM, keep sweep). Selection on DEV, confirmation on CONFIRM.
# Miss analysis (adapted from teammate work/miss_why.py, but on the official per-window matching): every GT curve the
# final output misses in a window gets one cause, and the score each cause costs is measured by a counterfactual
# (the missed curves of that cause counted as perfect pairs).
# The Pool is forked before LightGBM runs in this process (E9 v1 deadlock lesson); workers never touch LightGBM.

# %%
import os, sys, json, time, glob, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from PIL import Image
from scipy.spatial import cKDTree
Image.MAX_IMAGE_PIXELS = None
sys.path.insert(0, os.getcwd()); import curve_feats
OUT = os.environ.get("E10_OUT", "/kaggle/working"); ROOT = os.environ.get("ROGII_INPUT", "/kaggle/input"); os.makedirs(OUT, exist_ok=True)
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
GT = pd.concat([pd.read_csv(find(f"train_curves_{p}.csv"), dtype={"id": str}) for p in ("b11", "b12")]).set_index("id")
C = {}
for f in sorted(glob.glob(f"{ROOT}/**/cand/*.pkl", recursive=True)):
    d = pickle.load(open(f, "rb"))
    if d["id"] in C: C[d["id"]]["sets"].update(d["sets"])
    else: C[d["id"]] = d
IDS = sorted(C)
CFGS = sorted(set.intersection(*[set(C[i]["sets"]) for i in IDS]))
print("wells:", len(IDS), pd.Series([C[i]["split"] for i in IDS]).value_counts().to_dict(), "| configs:", CFGS, flush=True)
MAPS = {}
for dirpath, dirnames, filenames in os.walk(ROOT):
    if not dirpath.replace("\\", "/").endswith("val_prob"): continue
    for f in filenames:
        if f.endswith(".npz"): MAPS[f[:-4]] = os.path.join(dirpath, f)
PATH = {i: f"{find('train_images_' + C[i]['part'])}/{i}.tif" for i in IDS}
KEEPS = [0.1, 0.15, 0.2, 0.25, 0.3]
CFG_THR = json.loads('CFG_THR_VALUE')     # config name -> mask threshold (for the "below threshold" miss cause)
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=0, num_threads=os.cpu_count() or 1)
FI = {n: k for k, n in enumerate(curve_feats.FEATS)}

# %%
def windows(gt_cell, pred_cell, zone_cell):                         # unchanged from p2_eval_src.py / ceil_src.py / E9
    zone = metric._parse_zone(zone_cell)
    if metric._NATIVE is not None:
        r = metric._native_well(gt_cell, pred_cell, zone, metric.WINDOW)
        if r is not None: return r[0]
    gt = metric._parse_curves(gt_cell, ValueError, "solution"); pred = metric._parse_curves(pred_cell, metric.ParticipantVisibleError, "pred")
    zone = np.asarray(zone, float); G_all, P_all = metric._Parts(gt), metric._Parts(pred); res = []; ch = metric.WINDOW
    for ya in np.arange(np.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        res.append(metric._match(G, P_all.window(zc)))
    return res

def top300(curves):                                                 # the submission keeps the 300 longest (as E9 score_one)
    idx = sorted(range(len(curves)), key=lambda k: -sum(q is not None for q in curves[k]))[:metric.MAX_CURVES]
    return idx

def score_one(job):
    wid, curves = job
    curves = [curves[k] for k in top300(curves)]
    js = json.dumps(curves, separators=(",", ":")); metric._parse_curves(js, metric.ParticipantVisibleError, wid)
    w = windows(GT.at[wid, "curves"], js, GT.at[wid, "zone"])
    return wid, (np.array(w).mean(0) if len(w) else None)

# --- per-window detail: the official matching with curve indices kept (metric._Parts.window / _match, lines copied) ---
def _win(parts, zc):
    out, idx = [], []
    cand = np.flatnonzero((parts.ymax >= zc[:, 1].min()) & (parts.ymin <= zc[:, 3].max())) if len(parts.curves) else []
    for i in cand:
        c = metric._prepare_sampled([parts.curves[i]], zc)
        if c is not None: out.append(c); idx.append(int(i))
    return out, idx

def _pr(G, P):
    """precision and recall matrices (rows predicted, columns annotated), as in metric._match"""
    n_g, n_p = len(G), len(P)
    if not P: return np.zeros((0, n_g)), np.zeros((0, n_g))
    gl = np.array([len(c.pts) for c in G]); pl = np.array([len(c.pts) for c in P])
    tg = cKDTree(np.concatenate([c.pts for c in G]), balanced_tree=False, compact_nodes=False)
    tp = cKDTree(np.concatenate([c.pts for c in P]), balanced_tree=False, compact_nodes=False)
    reach = metric.TAU + 1e-9
    if tp.count_neighbors(tg, reach) > metric.MAX_NEIGHBOUR_PAIRS:
        prec, rec = np.zeros((n_p, n_g)), np.zeros((n_p, n_g))
        for i, p in enumerate(P):
            for j, g in enumerate(G):
                dp, _ = g.tree.query(p.pts, distance_upper_bound=reach); prec[i, j] = np.isfinite(dp).mean()
                dg, _ = p.tree.query(g.pts, distance_upper_bound=reach); rec[i, j] = np.isfinite(dg).mean()
        return prec, rec
    g_of = np.repeat(np.arange(n_g), gl); p_of = np.repeat(np.arange(n_p), pl)
    m = tp.sparse_distance_matrix(tg, reach, output_type="ndarray"); i, j = m["i"], m["j"]
    u = np.unique(i * n_g + g_of[j])
    prec = np.bincount(p_of[u // n_g] * n_g + u % n_g, minlength=n_p * n_g).reshape(n_p, n_g) / pl[:, None]
    u = np.unique(j * n_p + p_of[i])
    rec = np.bincount(g_of[u // n_p] * n_p + u % n_p, minlength=n_p * n_g).reshape(n_g, n_p).T / gl[None, :]
    return prec, rec

def details(wid, curves):
    """list of windows: ya, G (prepared GT), gi, P, pi (indices into curves), prec, rec, F, pairs [(p, g)], (S, pairs, missed, spurious)"""
    from scipy.optimize import linear_sum_assignment
    js = json.dumps(curves, separators=(",", ":"))
    gt = metric._parse_curves(GT.at[wid, "curves"], ValueError, "solution"); pred = metric._parse_curves(js, metric.ParticipantVisibleError, "pred")
    zone = np.asarray(metric._parse_zone(GT.at[wid, "zone"]), float); G_all, P_all = metric._Parts(gt), metric._Parts(pred); ch = metric.WINDOW
    res = []
    for ya in np.arange(np.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G, gi = _win(G_all, zc)
        if not G: continue
        P, pi = _win(P_all, zc)
        prec, rec = _pr(G, P)
        tot = prec + rec; F = np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1.0), 0.0); F[F < metric.PAIR_F_MIN] = 0.0
        pairs = []
        if len(P):
            r, c = linear_sum_assignment(-F); ok = F[r, c] >= metric.PAIR_F_MIN; pairs = list(zip(r[ok].tolist(), c[ok].tolist()))
        n = len(pairs); sF = float(sum(F[a, b] for a, b in pairs)); m_, s_ = len(G) - n, len(P) - n
        res.append(dict(ya=float(ya), G=G, gi=gi, P=P, pi=pi, prec=prec, rec=rec, F=F, pairs=pairs, sF=sF,
                        st=(sF / (n + 0.5 * m_ + 0.5 * s_), n, m_, s_)))
    return res

def raw_detail(job):
    """match oracle of a raw candidate set: indices of the curves the official matching pairs in at least one window"""
    wid, cfg, curves = job
    keep = top300(curves); cur = [curves[k] for k in keep]
    D = details(wid, cur)
    matched = sorted({keep[d["pi"][a]] for d in D for a, _ in d["pairs"]})
    nG = sum(len(d["G"]) for d in D); nP = sum(d["st"][1] for d in D)
    return wid, cfg, matched, (np.array([d["st"] for d in D]).mean(0) if D else None), (nP / nG if nG else np.nan)

# %%
def load_map(wid):                                                  # load_run_map of ceil_src.py (E8)
    z = np.load(MAPS[wid]); p = z["prob"]; x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
    if p.shape == (h, w): return p
    full = np.zeros((h, w), np.uint8); full[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; return full

def _ink(img, pts):
    from skimage.color import rgb2lab
    H, W = img.shape[:2]; xi = np.clip(np.rint(pts[:, 0]).astype(int), 0, W - 1); yi = np.clip(np.rint(pts[:, 1]).astype(int), 0, H - 1)
    return rgb2lab(np.median(img[yi, xi], 0)[None, None].astype(np.float32) / 255.0)[0, 0]

def _maxp(prob, pts, r=3):
    """max prob within r px (square) of every point"""
    H, W = prob.shape; xi = np.rint(pts[:, 0]).astype(int); yi = np.rint(pts[:, 1]).astype(int)
    x0, x1 = max(xi.min() - r, 0), min(xi.max() + r + 1, W); y0, y1 = max(yi.min() - r, 0), min(yi.max() + r + 1, H)
    crop = cv2.dilate(prob[y0:y1, x0:x1], np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    return crop[np.clip(yi - y0, 0, y1 - y0 - 1), np.clip(xi - x0, 0, x1 - x0 - 1)]

CAUSES = ["no_ink", "below_thr", "filtered_dup", "filtered_short", "filtered_other", "conflict",
          "merged_same_ink", "merged_other_ink", "merged_noise", "fragmented", "crossing", "not_extracted"]

def miss_job(job):
    """causes of every GT curve missed by the final (filtered) set; raw = the colour_rows candidates before the filter"""
    wid, cfg, thr, raw, kept = job
    import signal
    if hasattr(signal, "SIGALRM"):                                  # [E10 r2] per-well cap 300 s (lesson d)
        def _al(*a): raise TimeoutError("miss cap 300 s")
        signal.signal(signal.SIGALRM, _al); signal.alarm(300)
    try:
        prob = load_map(wid); img = np.asarray(Image.open(PATH[wid]).convert("RGB"))
        X = C[wid]["sets"][cfg]["X"]; y = C[wid]["sets"][cfg]["y"]
        rk = top300(raw); raw_t = [raw[k] for k in rk]
        fk = top300([raw[k] for k in kept]); fin = [raw[kept[k]] for k in fk]
        Dr = {d["ya"]: d for d in details(wid, raw_t)}; Df = details(wid, fin)
        kept_set = set(kept[k] for k in fk)
        inks, rows, wins = {}, [], []
        for d in Df:
            r_ = Dr[d["ya"]]
            assert r_["gi"] == d["gi"]
            G = d["G"]; nG = len(G); paired = {b for _, b in d["pairs"]}
            allg = [cKDTree(g.pts) for g in G]
            cnt = dict.fromkeys(CAUSES, 0)
            for j in range(nG):
                if j in paired: continue
                g = G[j]; pts = g.pts; short = len(pts) < 300
                if d["gi"][j] not in inks: inks[d["gi"][j]] = _ink(img, pts)
                Fr = r_["F"][:, j] if len(r_["P"]) else np.zeros(0)
                cause = None
                if len(Fr) and Fr.max() >= metric.PAIR_F_MIN:
                    ci = rk[r_["pi"][int(Fr.argmax())]]              # index in the raw candidate list
                    if ci in kept_set: cause = "conflict"
                    elif X[ci, FI["dup10"]] >= 0.5: cause = "filtered_dup"
                    elif X[ci, FI["rows"]] < 400: cause = "filtered_short"
                    else: cause = "filtered_other"
                if cause is None:
                    mp = _maxp(prob, pts)
                    if (mp >= 26).mean() < 0.5: cause = "no_ink"
                    elif (mp >= int(round(thr * 255))).mean() < 0.5: cause = "below_thr"
                if cause is None and len(r_["P"]):
                    rec = r_["rec"][:, j]; p = int(rec.argmax())
                    if rec[p] >= 0.5:
                        pr = r_["prec"][p].copy(); pr[j] = 0
                        j2 = int(pr.argmax()) if nG > 1 else -1
                        if j2 >= 0 and pr[j2] >= 0.2:
                            if d["gi"][j2] not in inks: inks[d["gi"][j2]] = _ink(img, G[j2].pts)
                            cause = "merged_same_ink" if np.linalg.norm(inks[d["gi"][j]] - inks[d["gi"][j2]]) < 25 else "merged_other_ink"
                        else: cause = "merged_noise"
                    else:
                        allp = cKDTree(np.concatenate([q.pts for q in r_["P"]]))
                        dd, _ = allp.query(pts, distance_upper_bound=metric.TAU + 1e-9)
                        if np.isfinite(dd).mean() >= 0.5: cause = "fragmented"
                if cause is None:
                    near = np.zeros(len(pts), bool)
                    for k2, t in enumerate(allg):
                        if k2 == j: continue
                        dd, _ = t.query(pts, distance_upper_bound=4.0); near |= np.isfinite(dd)
                    cause = "crossing" if near.mean() >= 0.1 else "not_extracted"
                cnt[cause] += 1
                rows.append(dict(id=wid, ya=d["ya"], nG=nG, gt=d["gi"][j], len_px=len(pts), short=short, cause=cause))
            S, n, m_, s_ = d["st"]
            wins.append(dict(id=wid, ya=d["ya"], nG=nG, sF=d["sF"], pairs=n, missed=m_, spurious=s_, S=S, **cnt))
        chroma = float(np.median([np.hypot(v[1], v[2]) for v in inks.values()])) if inks else np.nan
        if hasattr(signal, "SIGALRM"): signal.alarm(0)
        return wid, cfg, rows, wins, chroma, ""
    except Exception as e:
        if hasattr(signal, "SIGALRM"): signal.alarm(0)
        import traceback; return wid, cfg, [], [], np.nan, "FAILED " + repr(e)[:300] + traceback.format_exc()[-800:]

# %%
SUBSET = json.loads('SUBSET_VALUE'); MISS_TARGETS = [tuple(t) for t in json.loads('MISS_VALUE')]; ORACLE_MIN = float('ORACLE_MIN_VALUE')
if SUBSET: CFGS = [c for c in CFGS if c in SUBSET]
T0 = time.time(); print("this kernel: configs", CFGS, "| miss targets", MISS_TARGETS, "| oracle budget", ORACLE_MIN, "min", flush=True)
LOCAL = bool(os.environ.get("E10_LOCAL"))
class _Local:
    def map(self, f, it, chunksize=1): return list(map(f, it))
    def imap_unordered(self, f, it, chunksize=1): return map(f, it)
    def imap(self, f, it, chunksize=1): return map(f, it)
POOL = _Local() if LOCAL else Pool(os.cpu_count() or 1)            # forked now, before any LightGBM call in this process
import lightgbm as lgb
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)

def sel(cfg, mask_fn):
    return lambda wid: [c for c, m in zip(C[wid]["sets"][cfg]["curves"], mask_fn(wid)) if m]
def score_many(cfg, items):
    """items: [(kind, keep, picker)] -> per-well rows (native metric through the forked pool)"""
    jobs, tags = [], []
    for kind, keep, picker in items:
        for wid in IDS: jobs.append((wid, picker(wid))); tags.append((kind, keep, wid))
    rows = []
    for (kind, keep, wid), (_, s) in zip(tags, POOL.imap(score_one, jobs, chunksize=4)):
        if s is None: continue
        rows.append(dict(cfg=cfg, kind=kind, keep=keep, id=wid, part=C[wid]["part"], split=C[wid]["split"], mode=C[wid].get("mode"),
                         score=s[0], pairs=s[1], missed=s[2], spurious=s[3], recall=s[1] / max(s[1] + s[2], 1e-9)))
    return rows

PB, IMP, ROWS = {}, [], []
for cfg in CFGS:                                                    # LightGBM in the parent only; workers only score
    t = time.time(); P = {}
    for tr, te in (("DEV", "CONFIRM"), ("CONFIRM", "DEV")):
        tri = [i for i in IDS if C[i]["split"] == tr and len(C[i]["sets"][cfg]["y"])]
        X = np.concatenate([C[i]["sets"][cfg]["X"] for i in tri]); y = np.concatenate([C[i]["sets"][cfg]["y"] for i in tri])
        bst = lgb.train(PARAMS, lgb.Dataset(X, y), 300)
        IMP.append(dict(cfg=cfg, train=tr, n=len(y), pos=float(y.mean()),
                        top=", ".join(n for _, n in sorted(zip(bst.feature_importance("gain"), curve_feats.FEATS), reverse=True)[:6])))
        for i in IDS:
            if C[i]["split"] == te:
                X_ = C[i]["sets"][cfg]["X"]; P[i] = bst.predict(X_) if len(X_) else np.zeros(0)
    PB[cfg] = P
    if MISS_TARGETS and cfg not in {c for c, _ in MISS_TARGETS}: continue
    items = [("raw", None, lambda wid, c=cfg: C[wid]["sets"][c]["curves"]),
             ("oracle_label", None, sel(cfg, lambda wid, c=cfg: C[wid]["sets"][c]["y"] > 0)),
             ("A1", 0.15, sel(cfg, lambda wid, c=cfg: C[wid]["sets"][c]["p_c5"] >= 0.15))]
    items += [("B", k, sel(cfg, lambda wid, k=k, P=P: P[wid] >= k)) for k in KEEPS]
    r = score_many(cfg, items); ROWS += r
    pd.DataFrame(ROWS).to_csv(f"{OUT}/per_well.csv", index=False); pd.DataFrame(IMP).to_csv(f"{OUT}/importance.csv", index=False)
    q = pd.DataFrame(r).assign(keep=lambda d: d.keep.fillna(-1)).groupby(["kind", "keep"])
    print(f"[{(time.time() - T0) / 60:.1f} min] {cfg}: {time.time() - t:.0f}s |",
          " ".join(f"{k}{'' if kp < 0 else kp}={v:.4f}" for (k, kp), v in q.score.mean().items()), flush=True)

# match oracle (true perfect-filter ceiling), pure-Python matching: as many configs as the time budget allows, partial results kept
if not MISS_TARGETS:
    for cfg in CFGS:
        if (time.time() - T0) / 60 > ORACLE_MIN: print("oracle budget used up before", cfg, flush=True); break
        t = time.time(); M = {}
        for n_, (wid, _, matched, _, _) in enumerate(POOL.imap_unordered(raw_detail, [(w, cfg, C[w]["sets"][cfg]["curves"]) for w in IDS], chunksize=1)):
            M[wid] = matched
        r = score_many(cfg, [("oracle_match", None, lambda wid, c=cfg, M=M: [C[wid]["sets"][c]["curves"][k] for k in M[wid]])]); ROWS += r
        pd.DataFrame(ROWS).to_csv(f"{OUT}/per_well.csv", index=False)
        print(f"[{(time.time() - T0) / 60:.1f} min] {cfg} oracle_match {pd.DataFrame(r).score.mean():.4f} ({time.time() - t:.0f}s)", flush=True)

PW = pd.DataFrame(ROWS)
def summarize(PW):
    k_ = PW.keep.fillna(-1)
    RES = PW.assign(keep=k_).groupby(["cfg", "kind", "keep"]).agg(all=("score", "mean"), missed=("missed", "mean"), spurious=("spurious", "mean"),
                                                                  recall=("recall", "mean"), n=("score", "size"))
    for sp, nm in (("DEV", "dev"), ("CONFIRM", "conf")):
        RES = RES.join(PW[PW.split == sp].assign(keep=lambda d: d.keep.fillna(-1)).groupby(["cfg", "kind", "keep"]).score.mean().rename(nm))
    for pt in ("b11", "b12"):
        RES = RES.join(PW[PW.part == pt].assign(keep=lambda d: d.keep.fillna(-1)).groupby(["cfg", "kind", "keep"]).score.mean().rename(pt))
    return RES.reset_index()
RES = summarize(PW); RES.to_csv(f"{OUT}/results.csv", index=False); print(RES.round(4).to_string(index=False), flush=True)
print(pd.DataFrame(IMP).to_string(index=False), flush=True)

# %%
# miss analysis (only in the miss kernel): the targets are chosen on DEV from the fit kernels' results
MJ = []
for cfg, keep in MISS_TARGETS:
    for wid in IDS:
        if wid not in MAPS: continue
        raw = C[wid]["sets"][cfg]["curves"]; kept = [k for k in range(len(raw)) if PB[cfg][wid][k] >= keep]
        MJ.append((wid, cfg, CFG_THR[cfg], raw, kept))
TARGETS = MISS_TARGETS
if MJ:
    t0 = time.time(); MR = []
    for n_, r_ in enumerate(POOL.imap_unordered(miss_job, MJ, chunksize=1)):
        MR.append(r_)
        print(f"  miss {n_ + 1}/{len(MJ)} {r_[0]} {r_[5][:80]} | {(time.time() - t0) / 60:.1f} min", flush=True)
        with open(f"{OUT}/miss_progress.jsonl", "a") as fh: fh.write(json.dumps(dict(id=r_[0], n=len(r_[2]), note=r_[5][:200])) + chr(10))
    print(f"miss analysis {(time.time() - t0) / 60:.1f} min | failed:", [(w, n[:200]) for w, _, _, _, _, n in MR if n], flush=True)
    MISS, WIN, CHROMA = [], [], {}
    for wid, cfg, rows_, wins_, chroma, _ in MR:
        tag = f"{cfg}@{[k for c, k in TARGETS if c == cfg][0]}"
        for r in rows_: MISS.append(dict(r, target=tag))
        for w in wins_: WIN.append(dict(w, target=tag))
        CHROMA[wid] = chroma
    MISS = pd.DataFrame(MISS, columns=["id", "ya", "nG", "gt", "len_px", "short", "cause", "target"]); WIN = pd.DataFrame(WIN)
    for D_ in (MISS, WIN):
        D_["split"] = D_.id.map(lambda i: C[i]["split"]); D_["part"] = D_.id.map(lambda i: C[i]["part"]); D_["mode"] = D_.id.map(lambda i: C[i].get("mode"))
        D_["ink"] = D_.id.map(lambda i: "colour" if CHROMA.get(i, 0) >= 12 else "grey")
        D_["bucket"] = pd.cut(D_.nG, [0, 2, 4, 6, 99], labels=["1-2", "3-4", "5-6", "7+"])
    MISS.to_csv(f"{OUT}/miss_curves.csv", index=False); WIN.to_csv(f"{OUT}/miss_windows.csv", index=False)

    def gain(W, cause):
        """score gained if the missed curves of `cause` became perfect pairs (well = mean of its windows, then mean of wells)"""
        n = W[cause] if cause != "ALL" else W[CAUSES].sum(1)
        S2 = (W.sF + n) / (W.pairs + n + 0.5 * (W.missed - n) + 0.5 * W.spurious)
        return float((S2 - W.S).groupby(W.id).mean().mean())
    OUTT = []
    for tag, W in WIN.groupby("target"):
        nwin = len(W); M = MISS[MISS.target == tag]
        for cz in CAUSES + ["ALL"]:
            cnt = int(W[cz].sum()) if cz != "ALL" else int(W[CAUSES].values.sum())
            OUTT.append(dict(target=tag, cause=cz, n=cnt, per_window=cnt / nwin, score_gain=gain(W, cz),
                             gain_dev=gain(W[W.split == "DEV"], cz), gain_conf=gain(W[W.split == "CONFIRM"], cz),
                             short_share=float(M[M.cause == cz].short.mean()) if cz != "ALL" else float(M.short.mean())))
    CA = pd.DataFrame(OUTT); CA.to_csv(f"{OUT}/miss_causes.csv", index=False); print(CA.round(4).to_string(index=False))
    for tag, M in MISS.groupby("target"):
        W = WIN[WIN.target == tag]
        for by in ("bucket", "mode", "ink", "part"):
            t = pd.crosstab(M[by], M.cause).reindex(columns=CAUSES, fill_value=0)
            t.insert(0, "windows", W.groupby(by).size()); t.insert(1, "gt", W.groupby(by).nG.sum()); t.insert(2, "missed", W.groupby(by).missed.sum())
            t.insert(3, "S", W.groupby(by).S.mean())
            t.to_csv(f"{OUT}/miss_by_{by}_{tag.replace('@', '_')}.csv"); print(f"== {tag} by {by}"); print(t.round(3).to_string(), flush=True)
