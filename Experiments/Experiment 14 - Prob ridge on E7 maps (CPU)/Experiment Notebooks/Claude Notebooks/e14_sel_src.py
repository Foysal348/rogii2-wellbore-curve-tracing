# %% [markdown]
# # Experiment 14 sel: the E10 selector (e10_sel_src.py, unchanged logic) with CR replaced by CRR = colour_rows c5 + prob ridge.
# Candidates: rogii2-e14-cand-k1..k3 pickles. Compare per_well.csv with E10 r2-sel/per_well.csv (same wells, same FIN).
# Original header:
# # Experiment 10 sel: per-window / per-well selector between FIN (our E5 decoder) and CR+B (colour_rows c5 + filter B, keep 0.15)
# METHODS_INVENTORY #48 / #49. Source idea: ROGII-1 public notebooks (NOTEBOOKS.md:150 "reliability tokens without a net: score
# each candidate by mean probability-map likelihood and by disagreement with consensus, then pick per segment"; k256 CELL 16/18 is
# the learned per-row version, a neural selector on 1-D tracks that does not port to 2-D curve sets, so the "without a net" form
# is used: a LightGBM regressor of S_FIN - S_CRB per 1600-row window on label-free features).
# Candidates: E9 cand pickles (CR c5 + FIN, the E9-B inputs). B = crows_filter.py LightGBM, cross-fit DEV <-> CONFIRM.
# Outputs are composed by clipping each source's curves to the chosen windows and scored with the official metric (native).
# Ceilings: per-window oracle and per-well oracle (composed and scored the same way).

# %%
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, cv2
from PIL import Image
from scipy.spatial import cKDTree
Image.MAX_IMAGE_PIXELS = None
from e10_common import *
T0 = time.time(); WIN = metric.WINDOW; KEEP = 0.15
CRSET = os.environ.get("E14_CRSET", "CRR")
C = load_pickles("e14-cand"); IDS = sorted(i for i in C if i in GT.index and i in MAPS)
print("wells", len(IDS), "| native", metric._NATIVE is not None, flush=True)

PB = {}
for tr, te in (("DEV", "CONFIRM"), ("CONFIRM", "DEV")):
    tri = [i for i in IDS if C[i]["split"] == tr and len(C[i]["sets"][CRSET]["y"])]; tei = [i for i in IDS if C[i]["split"] == te]
    pr, _ = train_predict_sub(np.concatenate([C[i]["sets"][CRSET]["X"] for i in tri]), np.concatenate([C[i]["sets"][CRSET]["y"] for i in tri]),
                              [C[i]["sets"][CRSET]["X"] for i in tei]); PB.update(dict(zip(tei, pr)))
SRC = {w: dict(FIN=C[w]["sets"]["FIN"]["curves"], CRB=[q for q, m in zip(C[w]["sets"][CRSET]["curves"], PB[w]) if m >= KEEP]) for w in IDS}
PK = {w: PB[w][PB[w] >= KEEP] for w in IDS}

def dense(c, step=4.0):
    out = []
    for a, b in zip(c[:-1], c[1:]):
        if a is None or b is None: continue
        n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // step))
        t = np.arange(n)[:, None] / n; out.append(np.array(a) + t * (np.array(b) - np.array(a)))
    pts = [q for q in c if q is not None][-1:]
    return np.concatenate(out + [np.array(pts, float)]) if out else np.array(pts, float).reshape(-1, 2)

def feat_job(wid):
    """per-window label-free features + per-window scores of both sources (native metric)"""
    t0 = time.time()
    try:
        with cap(300):
            prob = load_map(wid); H, W = prob.shape
            with Image.open(img_path(wid, C[wid]["part"])) as im: mode = im.mode
            pm3 = cv2.dilate(prob, np.ones((7, 7), np.uint8))
            wins = gt_windows(wid)
            S = {k: score_one((wid, v))[1] for k, v in SRC[wid].items()}
            D = {k: [dense(c) for c in v] for k, v in SRC[wid].items()}
            rows = []
            for n, (ya, nGw) in enumerate(wins):
                f = dict(id=wid, w=n, ya=ya, pos=ya / H, H=H, W=W, mode=mode)
                pts = {}
                for k in ("FIN", "CRB"):
                    sel = [d[(d[:, 1] >= ya) & (d[:, 1] < ya + WIN)] for d in D[k]]
                    keep = [i for i, s in enumerate(sel) if len(s) >= 2]
                    P = np.concatenate([sel[i] for i in keep]) if keep else np.zeros((0, 2))
                    pts[k] = P
                    f[f"n_{k}"] = len(keep); f[f"pts_{k}"] = len(P)
                    f[f"rows_{k}"] = sum(np.ptp(sel[i][:, 1]) for i in keep) / WIN
                    if len(P):
                        xi = np.clip(np.rint(P[:, 0]).astype(int), 0, W - 1); yi = np.clip(np.rint(P[:, 1]).astype(int), 0, H - 1)
                        v = pm3[yi, xi] / 255.0; f[f"p_{k}"] = v.mean(); f[f"p10_{k}"] = np.percentile(v, 10)
                    else: f[f"p_{k}"] = f[f"p10_{k}"] = np.nan
                    if k == "CRB":
                        pb = [PK[wid][i] for i in keep]; f["pb_mean"] = np.mean(pb) if pb else np.nan; f["pb_min"] = np.min(pb) if pb else np.nan
                for a, b in (("FIN", "CRB"), ("CRB", "FIN")):
                    if len(pts[a]) and len(pts[b]):
                        dd, _ = cKDTree(pts[b]).query(pts[a], distance_upper_bound=4.0); f[f"agree_{a}"] = float(np.isfinite(dd).mean())
                    else: f[f"agree_{a}"] = np.nan
                f["dn"] = f["n_FIN"] - f["n_CRB"]; f["drows"] = f["rows_FIN"] - f["rows_CRB"]
                for k in ("FIN", "CRB"):
                    s = S[k]; f[f"S_{k}"] = s[n, 0] if s is not None and n < len(s) else np.nan
                f["nG"] = nGw; f["ok"] = int(S["CRB"] is not None and len(S["CRB"]) == len(wins))
                rows.append(f)
        return wid, rows, time.time() - t0, ""
    except Timeout:
        return wid, [], time.time() - t0, "cap 300 s -> CRB only"
    except Exception as e:
        import traceback; return wid, [], time.time() - t0, "FAILED " + repr(e)[:200] + traceback.format_exc()[-400:]

POOL = make_pool(4, 8)                                               # [r2 fix] forked after SRC and feat_job exist; the parent never runs LightGBM
WF = []
for n_, (wid, rows, sec, note) in enumerate(POOL.imap_unordered(feat_job, IDS, chunksize=1)):
    WF += rows; log_jsonl("sel_log.jsonl", dict(id=wid, sec=sec, note=note, n=len(rows)))
    print(f"  {n_ + 1}/{len(IDS)} {wid} {len(rows)} windows {sec:.0f}s {note} | {(time.time() - T0) / 60:.0f} min", flush=True)
WF = pd.DataFrame(WF); WF["split"] = WF.id.map(lambda i: C[i]["split"]); WF["part"] = WF.id.map(lambda i: C[i]["part"])
WF["mode_c"] = WF["mode"].map({"RGB": 0, "RGBA": 0, "P": 1, "1": 2, "L": 3}).fillna(4)
print("window/metric alignment ok in", int(WF.groupby("id").ok.min().sum()), "of", WF.id.nunique(), "wells", flush=True)
WF.to_csv(f"{OUT}/windows.csv", index=False)

# %%  selector: regression of dS = S_FIN - S_CRB per window (cross-fit), compose, score
FCOLS = ["pos", "H", "W", "mode_c", "n_FIN", "n_CRB", "pts_FIN", "pts_CRB", "rows_FIN", "rows_CRB", "p_FIN", "p_CRB", "p10_FIN", "p10_CRB",
         "pb_mean", "pb_min", "agree_FIN", "agree_CRB", "dn", "drows"]
REG = dict(objective="regression", learning_rate=0.03, num_leaves=7, min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8,
           bagging_freq=1, verbose=-1, seed=0, num_threads=os.cpu_count() or 1)
POOL.terminate()                                                    # [r2 fix] no Pool alive while the child trainings run
WF = WF[WF.ok == 1].reset_index(drop=True); WF["dS"] = WF.S_FIN - WF.S_CRB; WF["pred"] = np.nan
for tr, te in (("DEV", "CONFIRM"), ("CONFIRM", "DEV")):
    a, b = WF[WF.split == tr], WF[WF.split == te]
    pr, imp = train_predict_sub(a[FCOLS].values.astype(float), a.dS.values, [b[FCOLS].values.astype(float)], params=REG, rounds=200)
    WF.loc[b.index, "pred"] = pr[0]; print(f"window selector trained on {tr}: top features", [FCOLS[j] for _, j in imp[:8]], flush=True)
WL = WF.groupby("id").agg(**{c: (c, "mean") for c in FCOLS}, dS=("dS", "mean"), split=("split", "first")).reset_index(); WL["pred"] = np.nan
for tr, te in (("DEV", "CONFIRM"), ("CONFIRM", "DEV")):
    a, b = WL[WL.split == tr], WL[WL.split == te]
    pr, _ = train_predict_sub(a[FCOLS].values.astype(float), a.dS.values, [b[FCOLS].values.astype(float)],
                              params=dict(REG, min_data_in_leaf=5), rounds=100); WL.loc[b.index, "pred"] = pr[0]
WF.to_csv(f"{OUT}/windows.csv", index=False); WL.to_csv(f"{OUT}/wells.csv", index=False)
POOL = make_pool(4)

def compose(wid, fin_wins):
    if not fin_wins: return SRC[wid]["CRB"]
    H = C[wid]["H"]; out = []; edges = sorted(fin_wins)
    ys = sorted(set([0.0] + [y for y in edges] + [y + WIN for y in edges] + [float(H + 1)]))
    for y0, y1 in zip(ys[:-1], ys[1:]):
        out += clip_rows(SRC[wid]["FIN" if y0 in fin_wins else "CRB"], y0, y1)
    return out

POL = {"CRB": lambda d: [], "FIN_all": lambda d: list(d.ya), "oracle_window": lambda d: list(d.ya[d.dS > 0])}
for m in (0.0, 0.05, 0.1, 0.2): POL[f"sel_win_m{m}"] = (lambda d, m=m: list(d.ya[d.pred > m]))
for m in (0.0, 0.05, 0.1): POL[f"sel_well_m{m}"] = (lambda d, m=m: list(d.ya) if WL.set_index("id").at[d.id.iloc[0], "pred"] > m else [])
POL["oracle_well"] = lambda d: list(d.ya) if d.dS.mean() > 0 else []
POL["check_all_CRB_clipped"] = None
ROWS = []
G = {w: d for w, d in WF.groupby("id")}
for name, f in POL.items():
    t = time.time()
    if f is None: jobs = [(w, [c for y in np.arange(0, C[w]["H"] + WIN, WIN) for c in clip_rows(SRC[w]["CRB"], y, y + WIN)]) for w in G]
    else: jobs = [(w, compose(w, set(float(v) for v in f(d)))) for w, d in G.items()]
    n_fin = {w: len(f(d)) if f else 0 for w, d in G.items()}
    r = []
    for (w, _), (_, sw) in zip(jobs, POOL.imap(score_one, jobs, chunksize=2)):
        if sw is None: continue
        s = sw.mean(0)
        r.append(dict(cfg=name, kind="sel", keep=None, id=w, part=C[w]["part"], split=C[w]["split"], mode=G[w]["mode"].iloc[0], score=s[0], pairs=s[1],
                      missed=s[2], spurious=s[3], fin_windows=n_fin[w], windows=len(G[w])))
    ROWS += r; pd.DataFrame(r).to_csv(f"{OUT}/per_well.csv", mode="a", header=not os.path.exists(f"{OUT}/per_well.csv"), index=False)
    d = pd.DataFrame(r); print(f"[{(time.time() - T0) / 60:.1f} min] {name}: all {d.score.mean():.4f} DEV {d[d.split == 'DEV'].score.mean():.4f} "
                               f"CONF {d[d.split == 'CONFIRM'].score.mean():.4f} | FIN windows {d.fin_windows.sum()}/{d.windows.sum()} ({time.time() - t:.0f}s)", flush=True)
PW = pd.DataFrame(ROWS); RES = summarize(PW); RES.to_csv(f"{OUT}/results.csv", index=False)
pd.set_option("display.width", 250); print(RES.round(4).to_string(index=False))
WF["bucket"] = pd.cut(WF.nG, [0, 2, 4, 6, 99], labels=["1-2", "3-4", "5-6", "7+"])
BK = WF.groupby(["bucket", "mode"], observed=True).agg(n=("dS", "size"), S_FIN=("S_FIN", "mean"), S_CRB=("S_CRB", "mean"), fin_better=("dS", lambda x: (x > 0).mean()),
                                                    oracle=("dS", lambda x: 0)).reset_index()
BK["oracle"] = WF.assign(o=np.maximum(WF.S_FIN, WF.S_CRB)).groupby(["bucket", "mode"], observed=True).o.mean().values
BK.to_csv(f"{OUT}/buckets.csv", index=False); print(BK.round(4).to_string(index=False))
print(f"total {(time.time() - T0) / 60:.1f} min", flush=True)
