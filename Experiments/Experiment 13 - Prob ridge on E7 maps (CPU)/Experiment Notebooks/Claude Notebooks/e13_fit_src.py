# %% [markdown]
# # Experiment 13: CR vs CRR (prob ridge) with cross-fitted filters on the E7 candidates (CPU)
# Built from e9_fit_src.py. Configs: FIN, CR/CRR raw + oracle, A1_* = c5 filter, B_* = filter retrained cross-fit DEV<->CONFIRM.
# Ends with the paired per-well gate B_CRR vs B_CR (rule of Tools/rogii_gate: gain >= 0.010, CI90 low > 0, P(gain) >= 0.95, no split drop).
#
# Inputs: cand/<id>.pkl from rogii2-e13-cand-k1..k3 (kernel sources). Official metric window by window (windows() of E8 ceil_src.py).
# Configs: FIN (baseline 0.646), A0 = CR unfiltered, A1 = CR + teammate c5 filter (unchanged), B = CR + retrained filter,
# C1 = FIN + retrained filter, C2 = LOOSE + retrained filter, D = UNI (FIN + CR) + retrained filter with a source feature,
# each with the oracle filter (y) as upper bound. Retrained = LightGBM of work/crows_filter.py L81-84 (same params, 300 rounds),
# cross-fit DEV -> CONFIRM and CONFIRM -> DEV (as their val40 <-> hold40).

# %%
import os, sys, json, time, glob, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from multiprocessing import Pool
import lightgbm as lgb
sys.path.insert(0, os.getcwd()); import curve_feats
OUT = os.environ.get("E13_OUT", "/kaggle/working"); ROOT = os.environ.get("ROGII_INPUT", "/kaggle/input")
def find(name):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len(ROOT):].count(os.sep) > 3: dirnames[:] = []
    raise FileNotFoundError(name)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
GT = pd.concat([pd.read_csv(find(f"train_curves_{p}.csv"), dtype={"id": str}) for p in ("b11", "b12")]).set_index("id")
C = {}
for f in glob.glob(f"{ROOT}/**/cand/*.pkl", recursive=True):
    d = pickle.load(open(f, "rb")); C[d["id"]] = d
IDS = sorted(C); print("wells:", len(IDS), pd.Series([C[i]["split"] for i in IDS]).value_counts().to_dict(), flush=True)
KEEPS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=0, num_threads=os.cpu_count() or 1)

# %%
def windows(gt_cell, pred_cell, zone_cell):                         # unchanged from p2_eval_src.py / ceil_src.py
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

def score_one(job):
    wid, curves = job
    curves = sorted(curves, key=lambda c: -sum(q is not None for q in c))[:metric.MAX_CURVES]
    js = json.dumps(curves, separators=(",", ":")); metric._parse_curves(js, metric.ParticipantVisibleError, wid)
    w = windows(GT.at[wid, "curves"], js, GT.at[wid, "zone"])
    return wid, (np.array(w).mean(0) if len(w) else None)

def feats(s):                                                       # D adds the candidate source as a 27th feature
    return np.c_[s["X"], s["src"]] if s.get("src") is not None else s["X"]

# %%
JOBS, TAGS = [], []
def add(cfg, keep, picker):
    for wid in IDS:
        JOBS.append((wid, picker(wid))); TAGS.append((cfg, keep, wid))
def sel(name, mask_fn):
    return lambda wid: [c for c, m in zip(C[wid]["sets"][name]["curves"], mask_fn(wid)) if m]
for name in ("FIN", "CR", "CRR"):
    add(f"{name}_raw", None, lambda wid, n=name: C[wid]["sets"][n]["curves"])
    add(f"{name}_oracle", None, sel(name, lambda wid, n=name: C[wid]["sets"][n]["y"] > 0))
for t in KEEPS:
    for n_ in ("CR", "CRR"):
        add(f"A1_{n_}_c5", t, sel(n_, lambda wid, t=t, n_=n_: C[wid]["sets"][n_]["p_c5"] >= t))
IMP = []
for cfg, name in (("B_CR", "CR"), ("B_CRR", "CRR")):
    P = {}
    for tr, te in (("DEV", "CONFIRM"), ("CONFIRM", "DEV")):
        tri = [i for i in IDS if C[i]["split"] == tr and len(C[i]["sets"][name]["y"])]
        X = np.concatenate([feats(C[i]["sets"][name]) for i in tri]); y = np.concatenate([C[i]["sets"][name]["y"] for i in tri])
        bst = lgb.train(PARAMS, lgb.Dataset(X, y), 300)
        print(f"{cfg}: train {tr} {len(y)} curves {y.mean():.0%} positive", flush=True)
        IMP.append(dict(cfg=cfg, train=tr, n=len(y), pos=float(y.mean()),
                        top=", ".join(n for _, n in sorted(zip(bst.feature_importance("gain"), [*curve_feats.FEATS, "src"]), reverse=True)[:8])))
        for i in IDS:
            if C[i]["split"] == te:
                s = C[i]["sets"][name]; P[i] = bst.predict(feats(s)) if len(s["y"]) else np.zeros(0)
    for t in KEEPS:
        add(cfg, t, sel(name, lambda wid, t=t, P=P: P[wid] >= t))
print("scoring", len(JOBS), "well predictions", flush=True); t0 = time.time()
if os.environ.get("E9_LOCAL"): R = list(map(score_one, JOBS))      # local test on Windows (no fork)
else:
    with Pool(os.cpu_count() or 1) as pool: R = pool.map(score_one, JOBS, chunksize=4)
rows = []
for (cfg, keep, wid), (_, s) in zip(TAGS, R):
    if s is None: continue
    rows.append(dict(cfg=cfg, keep=keep, id=wid, split=C[wid]["split"], score=s[0], pairs=s[1], missed=s[2], spurious=s[3]))
PW = pd.DataFrame(rows); PW.to_csv(f"{OUT}/per_well.csv", index=False); pd.DataFrame(IMP).to_csv(f"{OUT}/importance.csv", index=False)
g = PW.assign(keep=PW.keep.fillna(-1)).groupby(["cfg", "keep"])
RES = g.score.mean().rename("all").to_frame().join(PW[PW.split == "DEV"].assign(keep=lambda d: d.keep.fillna(-1)).groupby(["cfg", "keep"]).score.mean().rename("dev")) \
    .join(PW[PW.split == "CONFIRM"].assign(keep=lambda d: d.keep.fillna(-1)).groupby(["cfg", "keep"]).score.mean().rename("conf")) \
    .join(g.missed.mean()).join(g.spurious.mean()).join(g.size().rename("n")).reset_index()
RES.to_csv(f"{OUT}/results.csv", index=False)
pd.set_option("display.width", 200); print(RES.round(4).to_string(index=False)); print(pd.DataFrame(IMP).to_string(index=False))
print(f"scoring {(time.time() - t0) / 60:.1f} min")

# %%  paired gate, per keep: B_CRR vs B_CR and A1_CRR vs A1_CR (same wells)
rng = np.random.default_rng(0); GATE = []
for a, b in (("B_CR", "B_CRR"), ("A1_CR_c5", "A1_CRR_c5")):
    for t in KEEPS:
        pa = PW[(PW.cfg == a) & (PW.keep == t)].set_index("id"); pb = PW[(PW.cfg == b) & (PW.keep == t)].set_index("id")
        com = pa.index.intersection(pb.index); d = (pb.score[com] - pa.score[com]).values
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]); lo, hi = np.percentile(bs, [5, 95])
        sp = {s_: (pb.score[com] - pa.score[com])[pa.split[com] == s_].mean() for s_ in ("DEV", "CONFIRM")}
        ok = d.mean() >= 0.010 and lo > 0 and (bs > 0).mean() >= 0.95 and min(sp.values()) >= 0
        GATE.append(dict(base=a, new=b, keep=t, n=len(d), delta=d.mean(), ci90_lo=lo, ci90_hi=hi, p_gain=(bs > 0).mean(),
                         dev=sp["DEV"], conf=sp["CONFIRM"], wins=int((d > 0).sum()), losses=int((d < 0).sum()), verdict="SUBMIT" if ok else "NO"))
G = pd.DataFrame(GATE); G.to_csv(f"{OUT}/gate.csv", index=False); print(G.round(4).to_string(index=False))
