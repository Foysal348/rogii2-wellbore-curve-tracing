# E23 residual editor (CPU). E23_STAGE=table: labelled wells -> tables/<id>.pkl.gz (moves, features, exact window-score change).
# E23_STAGE=fit: train tables -> 5-fold OOF policy choice (threshold, moves per window, move types) -> final model -> one evaluation on dev32 tables.
import os, sys, json, csv, time, pickle, gzip, traceback
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np, pandas as pd
ROOT, OUT, T0 = os.environ.get("E23_IN", "/kaggle/input"), os.environ.get("E23_OUT", "/kaggle/working"), time.time(); sys.path.insert(0, OUT); STAGE = os.environ.get("E23_STAGE", "table"); IDX = {}
for d, sub, fs in os.walk(ROOT):
    sub[:] = [s for s in sub if not s.startswith(("train_images", "train_masks", "test_images"))]
    for f in fs: IDX.setdefault(f, []).append(os.path.join(d, f))
def find(f, part):
    q = [p for p in IDX.get(f, []) if part in p.replace(os.sep, "/")]; assert len(q) <= 1, (f, part, q); return q[0] if q else None
sys.path.insert(0, os.path.dirname(IDX["metric.py"][0])); import metric, e23_eval as E, e23_editor as ED

if STAGE == "table":
    import multiprocessing as mp, cv2
    ids = list(pd.read_csv(f"{OUT}/" + os.environ["E23_WELLS"], dtype={"id": str}).id); k, n = map(int, os.environ.get("E23_SHARD", "0/1").split("/")); ids = ids[k::n]; csv.field_size_limit(2**31 - 1); GT = {}
    with open(IDX["train_curves_b12.csv"][0], newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["id"] in set(ids): GT[r["id"]] = r
    os.makedirs(f"{OUT}/tables", exist_ok=True)
    def job(w):
        t = time.time()
        try:
            d = pickle.load(open(find(w + ".pkl", "/ours/"), "rb")); ours = {q: (d["curves"][q], np.asarray(d["p"][q])) for q in d["curves"]}
            ymap = cv2.dilate(np.load(find(w + ".npz", "/maps/e7/"))["prob"], np.ones((3, 3), np.uint8)); cap = dict(np.load(find(w + ".npz", "/cap/"), allow_pickle=False))
            sets = dict(np.load(find(w + "_sets.npz", "/final/"), allow_pickle=False)); final = json.load(open(find(w + ".json", "/final/")))
            T = ED.well_table(metric, json.loads(GT[w]["curves"]), json.loads(GT[w]["zone"]), final, cap, sets, ours, ymap, d["mode"])
            with gzip.open(f"{OUT}/tables/{w}.pkl.gz", "wb", 3) as f: pickle.dump(dict(id=w, mode=d["mode"], H=d["H"], W=d["W"], win=T), f, protocol=4)
            y = [x["y"] for x in T]; return dict(id=w, windows=len(T), moves=sum(map(len, y)), base=float(np.mean([x["s0"] for x in T])) if T else np.nan, best_move=float(np.mean([max(0.0, float(v.max())) if len(v) else 0.0 for v in y])) if T else np.nan, sec=round(time.time() - t, 1), err="")
        except Exception: return dict(id=w, err=traceback.format_exc()[-800:])
    with mp.get_context("fork").Pool(4, maxtasksperchild=4) as P: R = list(P.imap_unordered(job, ids))
    R = pd.DataFrame(R); R.to_csv(f"{OUT}/table_log.csv", index=False); bad = R[R.err != ""]; print(R.drop(columns="err").describe().round(4).to_string()); print("wells", len(R), "failed", len(bad), bad.err.head(2).tolist(), f"| {(time.time() - T0) / 60:.1f} min")

if STAGE == "fit":
    import lightgbm as lgb
    def load(tag):
        L = []
        for f in sorted(p for q in IDX.values() for p in q if "/tables/" in p and p.endswith(".pkl.gz")):
            if tag in f: L.append(pickle.load(gzip.open(f)))
        return L
    TR, DV = load(os.environ.get("E23_TRAIN_TAG", "-trn")), load(os.environ.get("E23_DEV_TAG", "table-dev")); TR = [w for w in TR if w["win"]]; DV = [w for w in DV if w["win"]]
    kind = pd.read_csv(f"{OUT}/dev32.csv", dtype={"id": str}).set_index("id").kind.to_dict(); print("train wells", len(TR), "windows", sum(len(w["win"]) for w in TR), "| dev wells", len(DV), flush=True)
    def stack(L):
        X, y, t, wt, g = [], [], [], [], []
        for i, w in enumerate(L):
            for x in w["win"]: X.append(x["X"]); y.append(x["y"]); t.append(x["t"]); wt.append(np.full(len(x["y"]), 1.0 / len(w["win"]))); g.append(np.full(len(x["y"]), i))
        return np.concatenate(X), np.concatenate(y), np.concatenate(t), np.concatenate(wt), np.concatenate(g)
    X, y, t, wt, g = stack(TR); print("moves", X.shape, "| share with gain > 0:", round(float((y > 1e-9).mean()), 4), "| by type", {k: int((t == k).sum()) for k in (0, 1, 2)}, flush=True)
    PR = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=80, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=4, seed=0); NR = int(os.environ.get("E23_ROUNDS", 500))
    fold = np.array([hash(w["id"]) % 5 for w in TR]) if False else np.array([int(w["id"], 16) % 5 for w in TR]); oof = np.zeros(len(y))
    for k in range(5):
        tr = fold[g] != k; m = lgb.train(PR, lgb.Dataset(X[tr], y[tr], weight=wt[tr]), NR); oof[~tr] = m.predict(X[~tr]); print(f"fold {k} done {(time.time() - T0) / 60:.1f} min", flush=True)
    def run(L, pred, tau, K, types):
        """well-mean gain of the greedy policy (exact window scores)"""
        o, at, G = [], 0, []
        for w in L:
            s = []
            for x in w["win"]:
                p = pred[at:at + len(x["y"])].copy(); at += len(x["y"]); p[~np.isin(x["t"], types)] = -1e9; ch, mem = ED.apply_policy(x, p, tau, K); s.append(ED.window_score(x, mem) - x["s0"])
            G.append(np.mean(s))
        return np.array(G)
    TY = {"DEL": (0,), "DEL+REP": (0, 2), "ALL": (0, 1, 2)}; rows = []
    for tn, ty in TY.items():
        for tau in (0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05):
            for K in (1, 2, 3, 6):
                gg = run(TR, oof, tau, K, ty); rows.append(dict(types=tn, tau=tau, K=K, gain=gg.mean(), up=int((gg > 1e-9).sum()), down=int((gg < -1e-9).sum())))
    G = pd.DataFrame(rows).sort_values("gain", ascending=False); G.to_csv(f"{OUT}/oof_grid.csv", index=False); print("\n== OOF policy grid (train wells, well-mean gain), top 12\n", G.head(12).round(5).to_string(index=False)); best = G.iloc[0]
    oracle = run(TR, y, 0.0, 6, (0, 1, 2)); print(f"true-gain greedy on train (upper bound of this move set): {oracle.mean():+.4f}", flush=True)
    M = lgb.train(PR, lgb.Dataset(X, y, weight=wt), NR); M.save_model(f"{OUT}/editor.txt"); imp = pd.Series(M.feature_importance("gain"), index=ED.COLS).sort_values(ascending=False); print("\ntop features\n", (imp / imp.sum()).head(20).round(3).to_string())
    pol = dict(types=list(TY[best.types]), tau=float(best.tau), K=int(best.K), rounds=NR); json.dump(pol, open(f"{OUT}/policy.json", "w")); print("\nchosen on OOF:", pol)
    Xd, yd, td, _, gd = stack(DV); pd_ = M.predict(Xd); rg = np.random.default_rng(0).integers(0, len(DV), (20000, len(DV))); tw = {"colour": .624, "bin": .192, "pal": .184}; R = []
    for tn, ty in TY.items():
        gg = run(DV, pd_, pol["tau"], pol["K"], ty); b = gg[rg].mean(1); kk = np.array([kind[w["id"]] for w in DV]); byk = {q: gg[kk == q].mean() for q in tw}
        R.append(dict(types=tn, gain=gg.mean(), lo=np.quantile(b, .05), hi=np.quantile(b, .95), up=int((gg > 1e-9).sum()), down=int((gg < -1e-9).sum()), mix=sum(tw[q] * byk[q] for q in tw), **{f"g_{q}": byk[q] for q in tw}))
        if tn == best.types: pd.DataFrame(dict(id=[w["id"] for w in DV], kind=kk, base=[np.mean([x["s0"] for x in w["win"]]) for w in DV], gain=gg)).to_csv(f"{OUT}/dev_editor_wells.csv", index=False)
    R = pd.DataFrame(R); R.to_csv(f"{OUT}/dev_editor.csv", index=False); print("\n== DEV32, policy chosen on train OOF (threshold and K fixed; the move-type row marked * is the chosen one)\n", R.round(4).to_string(index=False))
    print(f"dev true-gain greedy (upper bound): {run(DV, yd, 0.0, 6, (0, 1, 2)).mean():+.4f} | base dev {np.mean([np.mean([x['s0'] for x in w['win']]) for w in DV]):.4f} | total {(time.time() - T0) / 60:.1f} min")

    if os.environ.get("E23_ASSEMBLE", "1") == "1":                    # the test path on dev32: label-free edits -> written curves -> official score
        import cv2
        csv.field_size_limit(2**31 - 1); GTD = {}
        with open(IDX["train_curves_b12.csv"][0], newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["id"] in kind: GTD[r["id"]] = r
        csv.field_size_limit(2**31 - 1); A = []
        for w in [x["id"] for x in DV]:
            d = pickle.load(open(find(w + ".pkl", "/ours/"), "rb")); ours = {q: (d["curves"][q], np.asarray(d["p"][q])) for q in d["curves"]}; ymap = cv2.dilate(np.load(find(w + ".npz", "/maps/e7/"))["prob"], np.ones((3, 3), np.uint8))
            cap, sets, final = dict(np.load(find(w + ".npz", "/cap/"), allow_pickle=False)), dict(np.load(find(w + "_sets.npz", "/final/"), allow_pickle=False)), json.load(open(find(w + ".json", "/final/")))
            dels, adds, nmv = ED.well_delta(metric, d["H"], final, cap, sets, ours, ymap, d["mode"], M.predict, pol); new = ED.apply_delta(final, dels, adds); metric._parse_curves(json.dumps(new), metric.ParticipantVisibleError, w)
            sol = pd.DataFrame([dict(id=w, curves=GTD[w]["curves"], zone=GTD[w]["zone"])]); sc = lambda c: metric.score_per_well(sol, pd.DataFrame({"id": [w], "curves": [json.dumps(c)]}), "id", n_jobs=1)[w]
            A.append(dict(id=w, base=sc(final), edited=sc(new), dels=nmv[0], adds=nmv[1], reps=nmv[2], curves=len(new))); os.makedirs(f"{OUT}/dev_deltas", exist_ok=True); json.dump(dict(dels=dels, adds=adds), open(f"{OUT}/dev_deltas/{w}.json", "w"))
        A = pd.DataFrame(A); A["gain"] = A.edited - A.base; A.to_csv(f"{OUT}/dev_assembled.csv", index=False); sim = pd.read_csv(f"{OUT}/dev_editor_wells.csv", dtype={"id": str}).set_index("id").gain
        print(f"\n== dev32 written curves (official metric): base {A.base.mean():.4f} -> edited {A.edited.mean():.4f}, gain {A.gain.mean():+.4f} (simulated {sim.mean():+.4f}, largest well difference {float((A.set_index('id').gain - sim).abs().max()):.4f}) | moves DEL {A.dels.sum()} ADD {A.adds.sum()} REP {A.reps.sum()} | max curves {A.curves.max()}")

if STAGE == "apply":                                                    # test wells -> deltas/<id>.json (applied to the baseline file outside Kaggle)
    import cv2, zipfile, io, multiprocessing as mp
    pol = json.load(open(find("policy.json", "editor-fit"))); MODEL = find("editor.txt", "editor-fit"); k, n = map(int, os.environ.get("E23_SHARD", "0/1").split("/"))
    POLS = json.loads(os.environ["E23_POLICIES"]) if os.environ.get("E23_POLICIES") else {"main": pol}
    ids = sorted(f[:-4] for f in IDX if f.endswith(".pkl") and find(f, "/ours/"))[k::n]; csv.field_size_limit(2**31 - 1); FINAL = {}
    with zipfile.ZipFile(find("submission.csv.zip", "e23-pub8545")) as z, z.open("submission.csv") as b, io.TextIOWrapper(b, encoding="utf-8", newline="") as t:
        for r in csv.DictReader(t):
            if r["id"] in set(ids): FINAL[r["id"]] = r["curves"]
    print("wells", len(ids), "| baseline rows", len(FINAL), "| policy", pol, f"| {(time.time() - T0) / 60:.1f} min", flush=True); os.makedirs(f"{OUT}/deltas", exist_ok=True); _M = {}
    def load_map(w):
        z = np.load(find(w + ".npz", "e7-full/test_prob")); p = z["prob"]
        if "shape" in z.files and p.shape != tuple(int(a) for a in z["shape"]):
            x0, y0 = (int(a) for a in z["offset"]); h, w_ = (int(a) for a in z["shape"]); f = np.zeros((h, w_), np.uint8); f[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; p = f
        return p
    def job(w):
        t = time.time()
        try:
            import lightgbm as lgb
            if not _M: _M["m"] = lgb.Booster(model_file=MODEL)
            d = pickle.load(open(find(w + ".pkl", "/ours/"), "rb")); ours = {q: (d["curves"][q], np.asarray(d["p"][q])) for q in d["curves"]}; ymap = cv2.dilate(load_map(w), np.ones((3, 3), np.uint8))
            B = dict(np.load(find(w + ".npz", "/bank/"), allow_pickle=False)); a = np.r_[0, np.cumsum(B["n"])]; cap = {f"{i}_grid": B["grid"][a[i]:a[i + 1]] for i in range(len(B["tops"]))}
            final = json.loads(FINAL[w])
            if all(pl.get("modes") and d["mode"] not in pl["modes"] for pl in POLS.values()):     # no policy applies to this image mode: empty deltas
                for nm_ in POLS: os.makedirs(f"{OUT}/deltas/{nm_}", exist_ok=True); json.dump(dict(dels=[], adds=[]), open(f"{OUT}/deltas/{nm_}/{w}.json", "w"))
                return dict(id=w, mode=d["mode"], sec=round(time.time() - t, 1), err="", **{nm_: 0 for nm_ in POLS})
            NL = ED.NoLabels(metric, d["H"]); T = ED.windows(metric, NL, NL.win, final, cap, B, ours, ymap, d["mode"], refs=True); OF = ED.filter_ours(ours)
            P = [_M["m"].predict(x["X"], num_threads=1) if len(x["t"]) else None for x in T]; row = dict(id=w, mode=d["mode"], sec=0.0, err="")
            for nm_, pl in POLS.items():
                dels, adds, nmv = ED.window_deltas(T, P, pl, OF) if (not pl.get("modes") or d["mode"] in pl["modes"]) else ([], [], [0, 0, 0])
                new = ED.apply_delta(final, dels, adds); metric._parse_curves(json.dumps(new), metric.ParticipantVisibleError, w)
                if len(new) > metric.MAX_CURVES: dels, adds, nmv = [], [], [0, 0, 0]
                os.makedirs(f"{OUT}/deltas/{nm_}", exist_ok=True); json.dump(dict(dels=dels, adds=adds), open(f"{OUT}/deltas/{nm_}/{w}.json", "w")); row[nm_] = sum(nmv)
            row["sec"] = round(time.time() - t, 1); return row
        except Exception: return dict(id=w, err=traceback.format_exc()[-600:])
    with mp.get_context("fork").Pool(4, maxtasksperchild=8) as Q: R = list(Q.imap_unordered(job, ids))
    R = pd.DataFrame(R); R.to_csv(f"{OUT}/apply_log.csv", index=False); print(R.drop(columns=["err"]).describe().round(2).to_string()); print("policies", POLS); print("wells", len(R), "failed", int((R.err != "").sum()), R[R.err != ""].err.head(2).tolist(), f"| {(time.time() - T0) / 60:.1f} min")
