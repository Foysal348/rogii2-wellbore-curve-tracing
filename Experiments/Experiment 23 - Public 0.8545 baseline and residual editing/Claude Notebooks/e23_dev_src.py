# E23 Phases 2-3 (CPU): official Curve-PQ, exact loss decomposition and oracles on the 32 development wells.
# Ours: rogii2-e23-ours-curves. Public (optional): final*/<id>.json and cap/<id>.npz of the chain kernel. Traced (optional): traced/<id>.npz.
import os, sys, json, csv, time, pickle, traceback
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba"); import numpy as np, pandas as pd, multiprocessing as mp
ROOT, OUT, T0 = "/kaggle/input", "/kaggle/working", time.time(); sys.path.insert(0, OUT); IDX = {}
for d, sub, fs in os.walk(ROOT):
    sub[:] = [s for s in sub if not s.startswith(("train_images", "train_masks", "test_images"))]
    for f in fs: IDX.setdefault(f, []).append(os.path.join(d, f))
def opt(f, part): q = [p for p in IDX.get(f, []) if part in p]; return q[0] if q else None
sys.path.insert(0, os.path.dirname(IDX["metric.py"][0])); import metric, e23_eval as E, e23_oracle as O
DEV = pd.read_csv(f"{OUT}/dev32.csv", dtype={"id": str}); IDS = list(DEV.id); csv.field_size_limit(2**31 - 1); GT = {}
with open(IDX["train_curves_b12.csv"][0], newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if r["id"] in set(IDS): GT[r["id"]] = r
assert len(GT) == 32; PUB = [k for k in ("final", "final_mean", "final_zero") if opt(IDS[0] + ".json", f"/{k}/")]; print("public outputs:", PUB, "| bank:", bool(opt(IDS[0] + ".npz", "/cap/")), "| traced:", bool(opt(IDS[0] + ".npz", "/traced/")), flush=True)
def bank_curves(w):                                                    # every public candidate of every window as a polyline (rows top + 4 i + 1)
    z = np.load(opt(w + ".npz", "/cap/"), allow_pickle=False); o = {}
    for i, top in enumerate(z["tops"]):
        L = []
        for g in z[f"{i}_grid"]:
            r = np.flatnonzero(g >= 0); c = []
            for q in np.split(r, np.flatnonzero(np.diff(r) > 1) + 1) if len(r) else []:
                if len(q) >= 2: c += ([None] if c else []) + np.column_stack((g[q], int(top) + 4 * q + 1)).astype(float).tolist()
            if c: L.append(c)
        o[int(top)] = L
    return o
def traced_curves(w):                                                  # tracer rows -> candidate polylines, three readout rules per public curve
    z = np.load(opt(w + ".npz", "/traced/")); a = np.r_[0, np.cumsum(z["n"])]; o = []
    for k, y0 in enumerate(z["ymin"]):
        g, x, p = (z[q][a[k]:a[k + 1]].astype(float) for q in ("guide", "x", "p")); on = np.isfinite(x) & np.isfinite(g)
        for ok in (on & (np.abs(x - g) <= 32), on, np.isfinite(x) & (p >= 0.08)):
            r = np.flatnonzero(ok); c = []
            for q in np.split(r, np.flatnonzero(np.diff(r) > 1) + 1) if len(r) else []:
                if len(q) >= 2: c += ([None] if c else []) + np.column_stack((x[q], q + int(y0))).tolist()
            if c: o.append(c)
    return o
def job(w):
    try:
        t = time.time(); W = E.Well(metric, json.loads(GT[w]["curves"]), json.loads(GT[w]["zone"])); d = pickle.load(open(opt(w + ".pkl", "/ours/"), "rb")); C, P, S = d["curves"], d["p"], d["sel"]
        kept = {k: [c for c, q in zip(C[k], P[k]) if q >= 0.15] for k in ("CR", "CRR", "CRE")}; kept.update(FIN=C["FIN"], FIN11=C["FIN11"]); R, chk = [], {}
        for k, c in list(kept.items()) + [(p, json.load(open(opt(w + ".json", f"/{p}/")))) for p in PUB]:
            rows = E.eval_well(W, c); R += [dict(id=w, set=k, **r) for r in rows]; sol = pd.DataFrame([dict(id=w, curves=GT[w]["curves"], zone=GT[w]["zone"])]); chk[k] = abs(np.mean([r["S"] for r in rows]) - metric.score_per_well(sol, pd.DataFrame({"id": [w], "curves": [json.dumps(c)]}), "id", n_jobs=1)[w])
        by = {(r["set"], r["y"]): r for r in R}; ys = [x[0] for x in W.win]                    # complete-window selections of our own pipeline
        for y in ys:
            i = min(y // 1600, len(S["MIX"]) - 1); R.append(dict(by[("FIN11" if S["MIX"][i] > 0.05 else "CR", y)], set="MIX")); a = "CRE" if S["CRE"][i] <= S["CRR"][i] else "CRR"; R.append(dict(by[("FIN" if S[a][i] > 0 else a, y)], set="K3E"))
        A = {k: W.parts(C[k]) for k in C}; base = "final" if "final" in PUB else None; bk = bank_curves(w) if base and opt(w + ".npz", "/cap/") else {}; Tr = W.parts(traced_curves(w)) if base and opt(w + ".npz", "/traced/") else None; Pp = W.parts(json.load(open(opt(w + ".json", "/final/")))) if base else None; OR = []
        Kp = {k: W.parts(v) for k, v in kept.items()}
        for win in W.win:
            y, z, g = win; ours = [q for k in A for q in W.clip(A[k], z)]
            if base: r = O.window(W, win, W.clip(Pp, z), [("O2", W.clip(W.parts(bk[y]), z) if bk.get(y) else []), ("O3", ours)] + ([("O4", W.clip(Tr, z))] if Tr else []))
            else: s = "FIN11" if S["MIX"][min(y // 1600, len(S["MIX"]) - 1)] > 0.05 else "CR"; r = O.window(W, win, W.clip(Kp[s], z), [("ours", ours)])
            OR.append(dict(id=w, **r))
        G = [dict(id=w, y=y, touch=E.crossings(g)) for y, _, g in W.win]; return w, R, OR, G, chk, time.time() - t, ""
    except Exception: return w, [], [], [], {}, 0, traceback.format_exc()[-900:]
with mp.get_context("fork").Pool(4, maxtasksperchild=2) as Q:
    X = []
    for k, r in enumerate(Q.imap_unordered(job, sorted(IDS, key=lambda w: -len(GT[w]["curves"]))), 1): X.append(r); print(f"{k}/32 {r[0]} {r[5]:.0f}s {r[6]} | {(time.time() - T0) / 60:.1f} min", flush=True)
R, OR, G = (pd.DataFrame([x for r in X for x in r[i]]) for i in (1, 2, 3)); print("failed", sum(bool(r[6]) for r in X), "| largest difference to the official score", max(max(r[4].values()) for r in X if r[4]))
R = R.merge(DEV[["id", "kind", "split"]], on="id").merge(G, on=["id", "y"]); OR = OR.merge(DEV[["id", "kind", "split"]], on="id"); R.to_csv(f"{OUT}/dev_windows.csv", index=False); OR.to_csv(f"{OUT}/dev_oracle_windows.csv", index=False)
wm = lambda d, c: d.groupby("id")[c].mean(); sets = list(dict.fromkeys(R.set)); T = pd.DataFrame({s: wm(R[R.set == s], "S") for s in sets}); T = T.join(DEV.set_index("id")[["kind", "split", "H", "dens"]]); T.to_csv(f"{OUT}/dev_per_well.csv"); pd.set_option("display.width", 250)
tw = {"colour": .624, "bin": .192, "pal": .184}; print("\n== Curve-PQ, mean over wells (test-mix weighted in the last column)"); rng = np.random.default_rng(0)
for s in sets:
    v = T[s]; b = v.values[rng.integers(0, 32, (5000, 32))].mean(1); k = T.groupby("kind")[s].mean(); print(f"{s:10s} {v.mean():.4f}  CI90 [{np.quantile(b, .05):.3f}, {np.quantile(b, .95):.3f}]  " + "  ".join(f"{a} {k[a]:.3f}" for a in tw) + f"  mix {sum(tw[a] * k[a] for a in tw):.4f}")
LC = ["L_fit", "L_missed", "L_spur"] + ["Lm_" + k for k in E.MISS] + ["Ls_" + k for k in E.SPUR]
for s in [x for x in ("MIX", "final") if x in sets]:
    d = R[R.set == s]; print(f"\n== {s}: loss decomposition (well mean, adds up to 1 - score = {1 - wm(d, 'S').mean():.4f})"); print(pd.Series({c: wm(d, c).mean() for c in LC}).round(4).to_string()); d = d.assign(b=pd.cut(d.G, [0, 2, 4, 8, 999], labels=["1-2", "3-4", "5-8", ">8"])); g = d.groupby("b", observed=True); print(pd.DataFrame(dict(windows=g.size(), S=g.S.mean(), F_matched=g.sumF.sum() / g.pairs.sum(), missed=g.apply(lambda q: (q.G - q.pairs).mean()), spurious=g.apply(lambda q: (q.P - q.pairs).mean()), lost_share=g.S.apply(lambda q: (1 - q).sum()) / (1 - d.S).sum())).round(3).to_string()); g = d.groupby(d.touch > 0); print("windows with touching or crossing GT curves:", {bool(k): (len(q), round(q.S.mean(), 3)) for k, q in g})
c = [x for x in OR.columns if x[:4] in ("S_ba", "sel_", "spl_", "swap", "repa")]; print("\n== oracles (well mean)"); B = wm(OR, "S_base")
for x in c: q = wm(OR, x); dlt = (q - B).values; b = dlt[rng.integers(0, 32, (5000, 32))].mean(1); print(f"{x:12s} {q.mean():.4f}  gain {dlt.mean():+.4f}  CI90 [{np.quantile(b, .05):+.4f}, {np.quantile(b, .95):+.4f}]")
if "final" in sets: print("\n== O1 window choice"); F = R[R.set == "final"].set_index(["id", "y"]).S; [print(s, round(np.maximum(F, R[R.set == s].set_index(["id", "y"]).S.reindex(F.index)).groupby(level=0).mean().mean(), 4), "base", round(F.groupby(level=0).mean().mean(), 4)) for s in sets if not s.startswith("final")]
print(f"total {(time.time() - T0) / 60:.1f} min")
