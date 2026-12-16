# E23 surrogate (CPU): can the 83 unreleased columns be rebuilt from what we can compute, and how much do the decisions change if they are not exact?
import os, sys
STAGE = os.environ.get("E23_STAGE", "main")
if STAGE != "fit":
    for v in ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
import json, time, zipfile, subprocess, tempfile, traceback, numpy as np
from pathlib import Path
ROOT, OUT = Path("/kaggle/input"), Path("/kaggle/working"); TMP = Path("/tmp/e23s"); TMP.mkdir(exist_ok=True); T0 = time.time(); NFIT, NTEST = int(os.environ.get("E23_FIT", 420)), int(os.environ.get("E23_TEST", 160))
def one(n): f = list(ROOT.rglob(n)); assert len(f) == 1, (n, len(f)); return f[0]
def unpack(f, d):
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(f) as z:
        for e in z.namelist(): assert (d / e).resolve().is_relative_to(d.resolve()), e
        z.extractall(d)
    return d
DATA = one("editors.bin").parent; ENG, sys_ok = TMP / "engine", True
if STAGE == "main":
    unpack(DATA / "editors.bin", ENG); env = dict(os.environ); wh = sorted(unpack(DATA / "runtime.bin", TMP / "pk").glob("*.whl")); lib = TMP / "libs"
    if sys.version_info[:2] == (3, 13): subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile", "--target", str(lib), *map(str, wh)], check=True); env["PYTHONPATH"] = str(lib) + ":" + str(OUT)
    for s in ("collect", "fit", "check"):
        e = dict(env, E23_STAGE=s)
        if s == "fit": [e.pop(v, None) for v in ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")]
        subprocess.run([sys.executable, "-u", os.path.abspath(__file__)], env=e, check=True); print(f"== {s} done {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(0)
sys.path[:0] = [str(ENG), str(OUT)]; import e23_fill as FL
MP = one("metric.py"); sys.path.insert(0, str(MP.parent)); REF = json.loads((ENG / "reference.json").read_text()); ids = list(REF); o = np.random.default_rng(23).permutation(len(ids)); FIT, TEST = [ids[k] for k in o[:NFIT]], [ids[k] for k in o[NFIT:NFIT + NTEST]]
TG = [f"profile{c}" for c in range(66, 121)] + [f"links{c}" for c in range(28)]
if STAGE in ("collect", "check"):
    import infer, pipeline, editor, metric, multiprocessing as mp
    S = infer.STATE; mem = {}
    for p in DATA.glob("features-*.bin"):
        with zipfile.ZipFile(p) as z: mem.update({Path(k).stem: p.name for k in z.namelist()})
    S.update(source=DATA, metric=metric, index=json.loads((DATA / "index.json").read_text()), members=mem, model=infer.Ensemble())
    def load(w):
        d = infer.read_capture(w); raw, prof, links = [], {}, {}
        for i, top in enumerate(d["tops"]):
            g = lambda n: d[f"{i}_{n}"]; y = int(top); q = {k: g(k) for k in ("actions", "overlap", "x", "forecast", "rejection")}; q["global_ids"] = g("global_ids").tolist(); raw.append(dict(top=y, base=g("base").tolist(), grid=g("grid"), query=q)); prof[y] = g("profile"); links[y] = d.get(f"{i}_links")
        bl, st = pipeline.restore_queries(raw); rows = pipeline.build_records(bl, st, S["model"].payoff)
        for r, s in zip(rows, raw, strict=True): r["grid"] = s["grid"]
        kn = [dict(top=r["top"], nodes=r["nodes"], p66=prof[r["top"]][:, :66], grid=r["grid"], overlap=r["overlap"], base=r["base"], gid=np.r_[np.array(b["global_ids"], int), -np.ones(len(r["grid"]) - b["old_n"], int)]) for r, b in zip(rows, bl)]
        return d, rows, prof, links, kn
def collect(w):
    try:
        d, rows, prof, links, kn = load(w); X = FL.known(kn); rng = np.random.default_rng(abs(hash(w)) % 2**32); miss = sum(links[r["top"]] is None for r in rows)
        Y = [np.column_stack((prof[r["top"]][:, 66:121], links[r["top"]] if links[r["top"]] is not None else np.full((len(r["grid"]), 28), np.nan))).astype(np.float32) for r in rows]
        X, Y = np.concatenate(X), np.concatenate(Y); k = rng.permutation(len(X))[:900]; np.savez(TMP / f"c_{w}.npz", X=X[k], Y=Y[k]); return w, len(X), miss, len(rows), ""
    except Exception: return w, 0, 0, 0, traceback.format_exc()[-500:]
if STAGE == "collect":
    with mp.get_context("fork").Pool(4, maxtasksperchild=40) as P:
        R = list(P.imap_unordered(collect, FIT + TEST))
    bad = [r for r in R if r[4]]; print("collected", len(R) - len(bad), "failed", len(bad), bad[:1], "| windows without links", sum(r[2] for r in R), "of", sum(r[3] for r in R), "| candidates", sum(r[1] for r in R))
if STAGE == "fit":
    import lightgbm as lgb
    L = lambda I: [np.load(TMP / f"c_{w}.npz") for w in I if (TMP / f"c_{w}.npz").exists()]; A, B = L(FIT), L(TEST); X, Y, Xt, Yt = (np.concatenate([a[k] for a in Z]) for Z, k in ((A, "X"), (A, "Y"), (B, "X"), (B, "Y"))); print("fit rows", X.shape, "held-out rows", Xt.shape, flush=True); nm = FL.NAMES; assert len(nm) == X.shape[1], (len(nm), X.shape)
    s = np.random.default_rng(0).permutation(len(X))[:60000]; Z = X[s]; Zc = (Z - Z.mean(0)) / (Z.std(0) + 1e-9); rep = []; (OUT / "fill_models").mkdir(exist_ok=True)
    for t, name in enumerate(TG):
        y, yt = Y[:, t], Yt[:, t]; ok, okt = np.isfinite(y), np.isfinite(yt); v = y[s][np.isfinite(y[s])]; c = np.where(np.isfinite(y[s]), y[s] - np.nanmean(y[s]), 0); r = (Zc * c[:, None]).mean(0) / (c.std() + 1e-12); top = np.argsort(-np.abs(r))[:3]
        ex = [nm[j] for j in top if np.nanmax(np.abs(Z[:, j] - y[s])) < 1e-3]; u = len(np.unique(v[:20000]))
        m = lgb.train(dict(objective="l2", num_leaves=63, learning_rate=0.12, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, min_data_in_leaf=40, verbose=-1, num_threads=4, max_bin=127), lgb.Dataset(X[ok], y[ok]), 160); p = m.predict(Xt[okt]); sd = yt[okt].std(); r2 = 1 - ((p - yt[okt]) ** 2).mean() / (sd ** 2 + 1e-12); m.save_model(str(OUT / "fill_models" / f"{name}.txt"))
        imp = np.argsort(-m.feature_importance("gain"))[:4]; rep.append(dict(col=name, r2=round(float(r2), 4), min=float(np.min(v)), med=float(np.median(v)), max=float(np.max(v)), zero=round(float((v == 0).mean()), 3), nuniq=u, equal_to=ex, corr=[(nm[j], round(float(r[j]), 3)) for j in top], imp=[nm[j] for j in imp])); print(f"{name:11s} R2 {r2:6.3f} | {np.min(v):9.3g} {np.median(v):9.3g} {np.max(v):9.3g} zero {(v == 0).mean():.2f} uniq {u:5d} | {' '.join(f'{nm[j]}:{r[j]:+.2f}' for j in top)} | {' '.join(nm[j] for j in imp)} {ex or ''} | {(time.time() - T0) / 60:.1f}m", flush=True)
    json.dump(rep, open(OUT / "fill_report.json", "w"), indent=0); R2 = np.array([r["r2"] for r in rep]); print("R2 median print/temporal/links:", np.round([np.median(R2[:23]), np.median(R2[23:55]), np.median(R2[55:])], 3)); np.save(TMP / "ymean.npy", np.nanmean(Y, 0))
if STAGE == "check":
    import lightgbm as lgb
    MD = [lgb.Booster(model_file=str(OUT / "fill_models" / f"{n}.txt")) for n in TG]; YM = np.load(TMP / "ymean.npy")
    def check(w):
        try:
            d, rows, prof, links, kn = load(w); X = FL.known(kn); n = [len(x) for x in X]; V = np.column_stack([m.predict(np.concatenate(X), num_threads=1) for m in MD]).astype(np.float32); V = np.split(V, np.cumsum(n)[:-1]); res = {}; mode = REF[w]["mode"]
            for kind in ("real", "surrogate", "mean", "zero"):
                pr, lk = {}, {}
                for r, v in zip(rows, V):
                    t = r["top"]; f = {"real": None, "surrogate": v, "mean": np.broadcast_to(YM, v.shape), "zero": np.zeros_like(v)}[kind]; pr[t] = prof[t] if f is None else np.column_stack((prof[t][:, :66], f[:, :55])).astype(prof[t].dtype); lk[t] = links[t] if f is None or links[t] is None else f[:, 55:].astype(np.float32)
                res[kind] = S["model"].decide(w, mode, [dict(r) for r in rows], pr, lk, infer.Observations(d, rows))[1]
            o = dict(id=w, mode=mode, windows=len(rows), kept=sum(map(len, res["real"])))
            for kind in ("surrogate", "mean", "zero"):
                q = []; same = 0; ch = 0
                for r, a, b in zip(rows, res["real"], res[kind]):
                    a, b = set(a), set(b); same += a == b; ch += len(a ^ b)
                    if a or b:
                        from scipy.optimize import linear_sum_assignment as L2
                        M = r["overlap"].astype(float).copy(); np.fill_diagonal(M, 1.0); M = M[np.ix_(sorted(a), sorted(b))] if a and b else np.zeros((1, 1)); i, j = L2(-M); q.append(2 * M[i, j].sum() / max(1, len(a) + len(b)))
                o[kind + "_same"], o[kind + "_changed"], o[kind + "_agree"] = same, ch, float(np.mean(q)) if q else 1.0
            return o
        except Exception: return dict(id=w, err=traceback.format_exc()[-500:])
    with mp.get_context("fork").Pool(4, maxtasksperchild=20) as P: R = list(P.imap_unordered(check, TEST))
    bad = [r for r in R if "err" in r]; R = [r for r in R if "err" not in r]; print("checked", len(R), "failed", len(bad), bad[:1]); import csv
    with open(OUT / "fill_check.csv", "w", newline="") as f: q = csv.DictWriter(f, list(R[0])); q.writeheader(); q.writerows(R)
    W, Kp = sum(r["windows"] for r in R), sum(r["kept"] for r in R)
    for k in ("surrogate", "mean", "zero"): print(f"{k:10s} windows with the identical final set {sum(r[k + '_same'] for r in R) / W:.4f} | changed lines per kept line {sum(r[k + '_changed'] for r in R) / Kp:.4f} | mean agreement {np.mean([r[k + '_agree'] for r in R]):.4f}")
    for md in sorted({r["mode"] for r in R}): g = [r for r in R if r["mode"] == md]; print(md, len(g), "wells: identical windows", {k: round(sum(r[k + "_same"] for r in g) / sum(r["windows"] for r in g), 4) for k in ("surrogate", "mean", "zero")})
