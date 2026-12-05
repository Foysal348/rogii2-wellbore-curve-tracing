# %% [markdown]
# # Experiment 10 fit2: filter B per colour_rows config (20 sweep1 configs) + keep sweep + perfect-filter ceiling (top 3) (CPU)
# Port of e10_fit_src.py (fit part, unchanged logic): raw, label oracle, A1 (teammate c5 filter, keep 0.15), B (crows_filter.py
# L81-84 LightGBM retrained, cross-fit DEV <-> CONFIRM, keeps 0.1-0.3). Changes vs fit1: LightGBM runs in a child process
# (lesson b), the native metric for every score (lesson c), the match-oracle ceiling only for the top 3 configs with a 90 s
# per-well cap (falls back to the label oracle; lesson d), results appended per config (lesson a), per-window rows kept for buckets.

# %%
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from e10_common import *
import curve_feats
T0 = time.time(); BUDGET = 1.75 * 3600
C = load_pickles("e10-sweep1"); IDS = sorted(i for i in C if i in GT.index)
CFGS = sorted(set.intersection(*[set(C[i]["sets"]) for i in IDS]))
print("wells", len(IDS), pd.Series([C[i]["split"] for i in IDS]).value_counts().to_dict(), "| configs", CFGS, "| native", metric._NATIVE is not None, flush=True)
KEEPS = [0.1, 0.15, 0.2, 0.25, 0.3]

_P = []
def pool():
    if not _P: _P.append(make_pool())
    return _P[0]

def run_items(cfg, items):
    jobs, tags = [], []
    for kind, keep, picker in items:
        for wid in IDS: jobs.append((wid, picker(wid))); tags.append((kind, keep, wid))
    rows, wrows = [], []
    for (kind, keep, wid), (_, w) in zip(tags, pool().imap(score_one, jobs, chunksize=4)):
        if w is None: continue
        s = w.mean(0); c = C[wid]
        if len(rows) % 180 == 0: print(f"    scored {len(rows)}/{len(jobs)} | {(time.time() - T0) / 60:.1f} min", flush=True)
        rows.append(dict(cfg=cfg, kind=kind, keep=keep, id=wid, part=c["part"], split=c["split"], mode=c.get("mode"),
                         score=s[0], pairs=s[1], missed=s[2], spurious=s[3]))
        for k, r in enumerate(w):
            wrows.append(dict(cfg=cfg, kind=kind, keep=keep, id=wid, w=k, S=r[0], pairs=r[1], missed=r[2], spurious=r[3], nG=r[1] + r[2]))
    return rows, wrows

def sel(cfg, mask_fn): return lambda wid: [c for c, m in zip(C[wid]["sets"][cfg]["curves"], mask_fn(wid)) if m]

PB, ROWS, IMPS = {}, [], []
for n_, cfg in enumerate(CFGS):                                     # [r2 fix] all trainings first (child processes), no Pool alive yet
    P = {}
    for tr, te in (("DEV", "CONFIRM"), ("CONFIRM", "DEV")):
        tri = [i for i in IDS if C[i]["split"] == tr and len(C[i]["sets"][cfg]["y"])]; tei = [i for i in IDS if C[i]["split"] == te]
        X = np.concatenate([C[i]["sets"][cfg]["X"] for i in tri]); y = np.concatenate([C[i]["sets"][cfg]["y"] for i in tri])
        print(f'  {cfg} train {tr}: {len(y)} curves', flush=True)
        pr, imp = train_predict_sub(X, y, [C[i]["sets"][cfg]["X"] for i in tei])
        P.update(dict(zip(tei, pr))); IMPS.append(dict(cfg=cfg, train=tr, n=len(y), pos=float(y.mean()), top=", ".join(curve_feats.FEATS[j] for _, j in imp[:6])))
    PB[cfg] = P
print(f"[{(time.time() - T0) / 60:.1f} min] {len(PB)} filters trained", flush=True)
for n_, cfg in enumerate(CFGS):
    t = time.time(); P = PB[cfg]
    items = [("raw", None, lambda wid, c=cfg: C[wid]["sets"][c]["curves"]),
             ("oracle_label", None, sel(cfg, lambda wid, c=cfg: C[wid]["sets"][c]["y"] > 0)),
             ("A1", 0.15, sel(cfg, lambda wid, c=cfg: C[wid]["sets"][c]["p_c5"] >= 0.15))]
    items += [("B", k, sel(cfg, lambda wid, k=k, P=P: P[wid] >= k)) for k in KEEPS]
    r, wr = run_items(cfg, items); ROWS += r
    pd.DataFrame(r).to_csv(f"{OUT}/per_well.csv", mode="a", header=not os.path.exists(f"{OUT}/per_well.csv"), index=False)
    pd.DataFrame(wr).to_csv(f"{OUT}/per_window.csv", mode="a", header=not os.path.exists(f"{OUT}/per_window.csv"), index=False)
    q = pd.DataFrame(r).assign(keep=lambda d: d.keep.fillna(-1)).groupby(["kind", "keep"]).score.mean()
    print(f"[{(time.time() - T0) / 60:.1f} min] {n_ + 1}/{len(CFGS)} {cfg}: {time.time() - t:.0f}s | " + " ".join(f"{k}{'' if kp < 0 else kp}={v:.4f}" for (k, kp), v in q.items()), flush=True)
pd.DataFrame(IMPS).to_csv(f"{OUT}/importance.csv", index=False)
np.save(f"{OUT}/pB.npy", {c: {w: v.tolist() for w, v in P.items()} for c, P in PB.items()}, allow_pickle=True)

# %%  perfect-filter ceiling (match oracle, e10_fit_src.py details()/raw_detail(), pure Python) for the top 3 configs by DEV of best B
PW = pd.DataFrame(ROWS); B = PW[PW.kind == "B"].groupby(["cfg", "keep"]).apply(lambda d: d[d.split == "DEV"].score.mean()).rename("dev").reset_index()
TOP = list(B.sort_values("dev", ascending=False).drop_duplicates("cfg").cfg[:3]); print("top 3 configs by DEV (best keep):", TOP, flush=True)
from scipy.optimize import linear_sum_assignment

def _win(parts, zc):                                                # e10_fit_src.py, unchanged
    out, idx = [], []
    cand = np.flatnonzero((parts.ymax >= zc[:, 1].min()) & (parts.ymin <= zc[:, 3].max())) if len(parts.curves) else []
    for i in cand:
        c = metric._prepare_sampled([parts.curves[i]], zc)
        if c is not None: out.append(c); idx.append(int(i))
    return out, idx

def _F(G, P):                                                       # metric._match lines, F matrix kept
    if not P: return np.zeros((0, len(G)))
    n_g, n_p = len(G), len(P); gl = np.array([len(c.pts) for c in G]); pl = np.array([len(c.pts) for c in P])
    tg = cKDTree(np.concatenate([c.pts for c in G]), balanced_tree=False, compact_nodes=False)
    tp = cKDTree(np.concatenate([c.pts for c in P]), balanced_tree=False, compact_nodes=False); reach = metric.TAU + 1e-9
    if tp.count_neighbors(tg, reach) > metric.MAX_NEIGHBOUR_PAIRS:
        F = np.zeros((n_p, n_g))
        for i, p in enumerate(P):
            for j, g in enumerate(G): F[i, j] = metric._pair_f(p, g)
    else:
        g_of = np.repeat(np.arange(n_g), gl); p_of = np.repeat(np.arange(n_p), pl)
        m = tp.sparse_distance_matrix(tg, reach, output_type="ndarray"); i, j = m["i"], m["j"]
        u = np.unique(i * n_g + g_of[j]); prec = np.bincount(p_of[u // n_g] * n_g + u % n_g, minlength=n_p * n_g).reshape(n_p, n_g) / pl[:, None]
        u = np.unique(j * n_p + p_of[i]); rec = np.bincount(g_of[u // n_p] * n_p + u % n_p, minlength=n_p * n_g).reshape(n_g, n_p).T / gl[None, :]
        tot = prec + rec; F = np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1.0), 0.0)
    F[F < metric.PAIR_F_MIN] = 0.0; return F

def raw_detail(job):
    wid, cfg, curves = job; t = time.time()
    try:
        with cap(90):
            keep = top300(curves); cur = [curves[k] for k in keep]
            js = json.dumps(cur, separators=(",", ":"))
            gt = metric._parse_curves(GT.at[wid, "curves"], ValueError, "solution"); pred = metric._parse_curves(js, metric.ParticipantVisibleError, "pred")
            zone = np.asarray(metric._parse_zone(GT.at[wid, "zone"]), float); G_all, P_all = metric._Parts(gt), metric._Parts(pred); ch = metric.WINDOW
            matched = set()
            for ya in np.arange(np.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
                zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch); zc = zc[zc[:, 3] > zc[:, 1]]
                if len(zc) == 0: continue
                G, _ = _win(G_all, zc)
                if not G: continue
                P, pi = _win(P_all, zc); F = _F(G, P)
                if len(P):
                    r, c = linear_sum_assignment(-F); ok = F[r, c] >= metric.PAIR_F_MIN
                    matched |= {keep[pi[a]] for a in r[ok]}
        return wid, cfg, sorted(matched), time.time() - t, ""
    except Timeout:
        return wid, cfg, None, time.time() - t, "cap 90 s -> label oracle"

for cfg in TOP:
    if time.time() - T0 > BUDGET: print("budget used up before", cfg, flush=True); break
    t = time.time(); M = {}
    with make_pool() as P2:                                         # fresh pool: raw_detail exists now (the parent never ran LightGBM)
        for n_, (wid, _, matched, sec, note) in enumerate(P2.imap_unordered(raw_detail, [(w, cfg, C[w]["sets"][cfg]["curves"]) for w in IDS], chunksize=1)):
            M[wid] = matched if matched is not None else list(np.flatnonzero(C[wid]["sets"][cfg]["y"] > 0))
            print(f"  oracle {cfg} {n_ + 1}/{len(IDS)} {wid} {sec:.0f}s {note}", flush=True)
    r, wr = run_items(cfg, [("oracle_match", None, lambda wid, c=cfg, M=M: [C[wid]["sets"][c]["curves"][k] for k in M[wid]])]); ROWS += r
    pd.DataFrame(r).to_csv(f"{OUT}/per_well.csv", mode="a", header=False, index=False)
    pd.DataFrame(wr).to_csv(f"{OUT}/per_window.csv", mode="a", header=False, index=False)
    print(f"[{(time.time() - T0) / 60:.1f} min] {cfg} oracle_match {pd.DataFrame(r).score.mean():.4f} ({time.time() - t:.0f}s)", flush=True)

RES = summarize(pd.DataFrame(ROWS)); RES.to_csv(f"{OUT}/results.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(RES.round(4).to_string(index=False)); print(pd.DataFrame(IMPS).to_string(index=False))
print(f"total {(time.time() - T0) / 60:.1f} min", flush=True)
