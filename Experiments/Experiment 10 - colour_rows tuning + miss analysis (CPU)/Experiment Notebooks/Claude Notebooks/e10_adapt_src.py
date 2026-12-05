# %% [markdown]
# # Experiment 10 adapt: per-well adaptive mask threshold for colour_rows (METHODS_INVENTORY #51, CR section 11 z-score) (CPU)
# c5 colour_rows (thr 0.4 global) vs a per-well threshold from the well's own map statistics (ink pixels = prob >= 0.1):
#   rel   : 0.4 * m_w / M        (m_w = median ink prob of the well, M = median of m_w over the 90 wells)
#   relsq : 0.4 * sqrt(m_w / M)
#   q25   : 25th percentile of the ink probs
#   z     : mean - 0.5 sd of the ink probs
# every variant clipped to [0.25, 0.55]. Candidates/features/labels exactly as e10_sweep_src.py job(); scored with filter B
# (cross-fit DEV <-> CONFIRM, LightGBM in a child process), keep sweep. Per-well oracle over variants = ceiling of adaptivity.

# %%
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from e10_common import *
import colour_rows, curve_feats
T0 = time.time()
BASE = dict(merge_px=10, merge_px_far=5)
C = load_pickles("e10-sweep1"); IDS = sorted(i for i in C if i in GT.index and i in MAPS)
print("wells", len(IDS), "| native", metric._NATIVE is not None, flush=True)
def stats(wid):
    p = load_map(wid); ink = p[p >= 26].astype(np.float32) / 255.0
    if len(ink) < 100: return wid, (np.nan, np.nan, np.nan, np.nan)
    return wid, (float(np.median(ink)), float(np.percentile(ink, 25)), float(ink.mean()), float(ink.std()))
def thr_of(var, s, M):
    m, q25, mu, sd = s
    if not np.isfinite(m): return 0.4
    t = {"rel": 0.4 * m / M, "relsq": 0.4 * np.sqrt(m / M), "q25": q25, "z": mu - 0.5 * sd}[var]
    return float(np.clip(t, 0.25, 0.55))
VARS = ["rel", "relsq", "q25", "z"]

_BST = None
def job(a):
    global _BST
    wid, st, M = a
    t0 = time.time(); res = {}; note = ""
    try:
        import lightgbm as lgb
        if _BST is None: _BST = lgb.Booster(model_file=os.path.join(os.getcwd(), "filter_c5.txt"))
        prob = load_map(wid); img = np.asarray(Image.open(img_path(wid, C[wid]["part"])).convert("RGB")); H, W = img.shape[:2]
        lab = gt_labels(json.loads(GT.at[wid, "curves"]), H, W); done = {}
        for v in VARS:
            th = int(round(thr_of(v, st, M) * 255))
            if th in done: res[v] = done[th]; continue
            if th == 102: res[v] = {k: C[wid]["sets"]["c5"][k] for k in ("curves", "X", "y", "p_c5")}; done[th] = res[v]; continue
            try:
                with cap(400):
                    c = colour_rows.colour_row_curves(prob >= th, img, **BASE)
                    X = curve_feats.feats(c, prob, img) if c else np.zeros((0, len(curve_feats.FEATS)))
                y = labels(c, lab) if c else np.zeros(0)
                res[v] = dict(curves=c, X=X, y=y, p_c5=_BST.predict(X) if len(X) else np.zeros(0))
            except Timeout:
                res[v] = {k: C[wid]["sets"]["c5"][k] for k in ("curves", "X", "y", "p_c5")}; note += f" {v}:cap->c5"
            done[th] = res[v]
        return wid, res, time.time() - t0, note
    except Exception as e:
        import traceback; return wid, {}, time.time() - t0, "FAILED " + repr(e)[:200] + traceback.format_exc()[-500:]

POOL = make_pool(4, 2)                                               # [r2 fix] forked after every worker function is defined; LightGBM never runs in the parent
ST = dict(POOL.imap_unordered(stats, IDS, chunksize=2))
M = float(np.nanmedian([v[0] for v in ST.values()])); print("M (median of per-well median ink prob) =", round(M, 4), flush=True)
json.dump(dict(M=M), open(f"{OUT}/adapt_M.json", "w"))
TH = pd.DataFrame([dict(id=w, part=C[w]["part"], split=C[w]["split"], mode=C[w].get("mode"), m=ST[w][0], **{v: thr_of(v, ST[w], M) for v in VARS}) for w in IDS])
TH.to_csv(f"{OUT}/thresholds.csv", index=False); print(TH[VARS].describe().round(3).to_string(), flush=True)
order = sorted(IDS, key=lambda w: -os.path.getsize(img_path(w, C[w]["part"])))
for n_, (wid, res, sec, note) in enumerate(POOL.imap_unordered(job, [(w, ST[w], M) for w in order], chunksize=1)):
    for v, s in res.items(): C[wid]["sets"][v] = s
    if not res:
        for v in VARS: C[wid]["sets"][v] = C[wid]["sets"]["c5"]
    log_jsonl("adapt_log.jsonl", dict(id=wid, sec=sec, note=note, **{v: len(s["curves"]) for v, s in res.items()}))
    print(f"  {n_ + 1}/{len(order)} {wid} {sec:.0f}s {note} | {(time.time() - T0) / 60:.0f} min", flush=True)

# %%  filter B per variant (+ c5 itself), keep sweep, raw, A1
KEEPS = [0.1, 0.15, 0.2, 0.25]; ROWS = []; PBS = {}
POOL.terminate()                                                    # [r2 fix] no Pool alive while the child trainings run
for cfg in ["c5"] + VARS:
    P = {}
    for tr, te in (("DEV", "CONFIRM"), ("CONFIRM", "DEV")):
        tri = [i for i in IDS if C[i]["split"] == tr and len(C[i]["sets"][cfg]["y"])]; tei = [i for i in IDS if C[i]["split"] == te]
        pr, _ = train_predict_sub(np.concatenate([C[i]["sets"][cfg]["X"] for i in tri]), np.concatenate([C[i]["sets"][cfg]["y"] for i in tri]),
                                  [C[i]["sets"][cfg]["X"] for i in tei]); P.update(dict(zip(tei, pr)))
    PBS[cfg] = P
print("filters trained", flush=True)
POOL = make_pool(4)
for cfg in ["c5"] + VARS:
    t = time.time(); P = PBS[cfg]
    items = [("raw", None, lambda w, c=cfg: C[w]["sets"][c]["curves"]),
             ("oracle_label", None, lambda w, c=cfg: [q for q, m in zip(C[w]["sets"][c]["curves"], C[w]["sets"][c]["y"]) if m > 0]),
             ("A1", 0.15, lambda w, c=cfg: [q for q, m in zip(C[w]["sets"][c]["curves"], C[w]["sets"][c]["p_c5"]) if m >= 0.15])]
    items += [("B", k, lambda w, c=cfg, k=k, P=P: [q for q, m in zip(C[w]["sets"][c]["curves"], P[w]) if m >= k]) for k in KEEPS]
    jobs, tags = [], []
    for kind, keep, pick in items:
        for w in IDS: jobs.append((w, pick(w))); tags.append((kind, keep, w))
    r = []
    for (kind, keep, w), (_, sw) in zip(tags, POOL.imap(score_one, jobs, chunksize=4)):
        if sw is None: continue
        s = sw.mean(0); dense = sw[(sw[:, 1] + sw[:, 2]) >= 7]
        r.append(dict(cfg=cfg, kind=kind, keep=keep, id=w, part=C[w]["part"], split=C[w]["split"], mode=C[w].get("mode"), thr=TH.set_index("id").at[w, cfg] if cfg in VARS else 0.4,
                      score=s[0], pairs=s[1], missed=s[2], spurious=s[3], S_dense=dense[:, 0].mean() if len(dense) else np.nan))
    ROWS += r; pd.DataFrame(r).to_csv(f"{OUT}/per_well.csv", mode="a", header=not os.path.exists(f"{OUT}/per_well.csv"), index=False)
    q = pd.DataFrame(r).assign(keep=lambda d: d.keep.fillna(-1)).groupby(["kind", "keep"]).score.mean()
    print(f"[{(time.time() - T0) / 60:.1f} min] {cfg}: {time.time() - t:.0f}s | " + " ".join(f"{k}{'' if kp < 0 else kp}={v:.4f}" for (k, kp), v in q.items()), flush=True)

PW = pd.DataFrame(ROWS); RES = summarize(PW); RES.to_csv(f"{OUT}/results.csv", index=False)
pd.set_option("display.width", 250); print(RES.round(4).to_string(index=False))
b = PW[(PW.kind == "B") & (PW.keep == 0.15)].pivot(index="id", columns="cfg", values="score")
o = b.max(1); print("per-well oracle over {c5}+variants (B 0.15):", round(o.mean(), 4), "| c5", round(b.c5.mean(), 4), "| wins per variant:", (b.idxmax(1)).value_counts().to_dict())
print(f"total {(time.time() - T0) / 60:.1f} min", flush=True)
