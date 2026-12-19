# E23 Phase 2 (CPU): candidate-bank coverage, value of every source, and score of every public stage on the 32 development wells.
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
import gzip
STG = ("1slab", "1select", "2fields", "3seeds", "4combined"); ED = ("base", "payoff", "optical", "first", "second", "final")
def job(w):
    try:
        t = time.time(); W = E.Well(metric, json.loads(GT[w]["curves"]), json.loads(GT[w]["zone"])); d = pickle.load(open(opt(w + ".pkl", "/ours/"), "rb")); P = {"final": W.parts(json.load(open(opt(w + ".json", "/final/"))))}; P.update({k: W.parts(c) for k, c in d["curves"].items() if c}); P["traced"] = W.parts(traced_curves(w)); bk = bank_curves(w); graphs = {}
        for g in STG:
            f = opt(f"{w}_{g}.json.gz", "/graphs/"); graphs[g] = W.parts(json.loads(gzip.decompress(open(f, "rb").read()))) if f else None
        z = np.load(opt(w + "_sets.npz", "/final/")); cap = np.load(opt(w + ".npz", "/cap/"), allow_pickle=False); a = np.r_[0, np.cumsum(z["n"])]; st = {int(y): k for k, y in enumerate(z["tops"])}; V, C = [], []
        def grid_parts(y, idx):                                        # candidate rows idx of window y as polylines
            G = cap[f"{st[y]}_grid"]; L = []
            for q in idx:
                r = np.flatnonzero(G[q] >= 0); c = []
                for u in np.split(r, np.flatnonzero(np.diff(r) > 1) + 1) if len(r) else []:
                    if len(u) >= 2: c += ([None] if c else []) + np.column_stack((G[q][u], y + 4 * u + 1)).astype(float).tolist()
                if c: L.append(c)
            return W.parts(L) if L else None
        for win in W.win:
            y, zz, g = win; nG = len(g); F = {k: W.fmat(W.clip(p, zz), g) for k, p in P.items()}; F["public_bank"] = W.fmat(W.clip(W.parts(bk[y]), zz), g) if bk.get(y) else np.zeros((0, nG)); j = lambda K: np.concatenate([F[k] for k in K if k in F]); o = lambda K: E.oracle(j(K), nG)[0]
            OU = [k for k in ("CR", "CRR", "CRE", "FIN", "FIN11") if k in F]; B = ["final", "public_bank"]; r = dict(id=w, y=y, G=nG, base=E.score(F["final"], len(F["final"]), nG)[0], delete=o(["final"]), O2=o(B), O3=o(B + OU), traced_only=o(["final", "traced"]), O2_traced=o(B + ["traced"])); r.update({"O2+" + k: o(B + [k]) for k in OU}); r.update({"O3-" + k: o(B + [q for q in OU if q != k]) for k in OU})
            for s_, p in graphs.items():
                if p is not None: c = W.clip(p, zz); r["graph_" + s_] = E.score(W.fmat(c, g), len(c), nG)[0]
            if y in st:
                k = st[y]
                for e in ED: p = grid_parts(y, np.flatnonzero(z["keep_" + e][a[k]:a[k + 1]])); c = W.clip(p, zz) if p else []; r["edit_" + e] = E.score(W.fmat(c, g), len(c), nG)[0]
            else:
                for e in ED: r["edit_" + e] = 0.0
            V.append(r); mx = {k: (f.max(0) if len(f) else np.zeros(nG)) for k, f in F.items()}; ou = np.max([mx[k] for k in OU], 0) if OU else np.zeros(nG)
            for q in range(nG): C.append(dict(id=w, y=y, G=nG, final=mx["final"][q], public=max(mx["final"][q], mx["public_bank"][q]), ours=ou[q], traced=mx["traced"][q]))
        return w, V, C, time.time() - t, ""
    except Exception: return w, [], [], 0, traceback.format_exc()[-900:]
with mp.get_context("fork").Pool(4, maxtasksperchild=2) as Q:
    X = []
    for k, r in enumerate(Q.imap_unordered(job, sorted(IDS, key=lambda w: -len(GT[w]["curves"]))), 1): X.append(r); print(f"{k}/32 {r[0]} {r[3]:.0f}s {r[4]} | {(time.time() - T0) / 60:.1f} min", flush=True)
V, C = (pd.DataFrame([x for r in X for x in r[i]]) for i in (1, 2)); V.to_csv(f"{OUT}/dev_sources.csv", index=False); C.to_csv(f"{OUT}/dev_coverage.csv", index=False); print("failed", sum(bool(r[4]) for r in X), "| windows", len(V), "| GT curve-windows", len(C)); K = DEV.set_index("id").kind
C["all"] = C[["public", "ours", "traced"]].max(axis=1); pw = lambda c, t: (C[c] >= t).groupby([C.id, C.y]).mean().groupby(level=0).mean().mean(); print("\n== coverage: share of GT curves whose best candidate reaches F (window mean, then well mean)"); print(pd.DataFrame({c: {f"F>={t}": pw(c, t) for t in (.5, .8, .9, .95)} for c in ("final", "public", "ours", "traced", "all")}).round(3).to_string())
print("GT curves with no candidate at F>=0.5:", {b: round(float((C["all"][q] < .5).mean()), 3) for b, q in (("1-2 curves", C.G <= 2), ("3-8", (C.G > 2) & (C.G <= 8)), (">8", C.G > 8))})
m = V.groupby("id").mean(numeric_only=True); rg = np.random.default_rng(0).integers(0, 32, (10000, 32))
def row(n, x): b = x.values[rg].mean(1); print(f"{n:34s} {x.mean():+.4f}  CI90 [{np.quantile(b, .05):+.4f}, {np.quantile(b, .95):+.4f}]")
print("\n== value of each source (oracle)"); row("traced alone, over DELETE", m.traced_only - m.delete); row("traced over O2", m.O2_traced - m.O2)
for k in ("CR", "CRR", "CRE", "FIN", "FIN11"): row(f"{k} added to O2", m["O2+" + k] - m.O2); row(f"{k} unique (O3 without it)", m.O3 - m["O3-" + k])
print("\n== public stages (well mean): parent graph after each stage, then the kept set after each editor stage (grid lines, before geometry)"); print(m[[c for c in m.columns if c.startswith(("graph_", "edit_"))] + ["base"]].mean().round(4).to_string()); row("stage 03 seeds - stage 02", m["graph_3seeds"] - m["graph_2fields"]); row("editors: final set - base set", m.edit_final - m.edit_base); print("by type\n", m.join(K)[["kind", "base", "delete", "O2", "O3", "graph_4combined", "edit_final"]].groupby("kind").mean().round(3).to_string()); print(f"total {(time.time() - T0) / 60:.1f} min")
