import sys, glob, gzip, pickle, time, numpy as np, pandas as pd, lightgbm as lgb
B = "repo/Experiments/Experiment 23 - Public 0.8545 baseline and residual editing/Claude Notebooks"; sys.path.insert(0, B)
import e23_editor as ED
L = [pickle.load(gzip.open(f)) for f in sorted(glob.glob("work/pub8545/table_trn/t/*.gz"))]; L = [w for w in L if w["win"]]
def auc(s, y):
    r = pd.Series(s).rank().to_numpy(); p = y.sum(); n = len(y) - p; return (r[y].sum() - p * (p + 1) / 2) / (p * n) if p and n else np.nan
def stack(L, f): return np.concatenate([f(i, w, x) for i, w in enumerate(L) for x in w["win"]])
X = stack(L, lambda i, w, x: x["X"]); y = stack(L, lambda i, w, x: x["y"]); t = stack(L, lambda i, w, x: x["t"]); wt = stack(L, lambda i, w, x: np.full(len(x["y"]), 1 / len(w["win"]))); g = stack(L, lambda i, w, x: np.full(len(x["y"]), i))
fold = np.array([int(w["id"], 16) % 5 for w in L]); print("wells", len(L), "moves", len(y), "fold sizes", np.bincount(fold), flush=True)
def run(pred, tau, K, types, only=None):
    at, G = 0, []
    for i, w in enumerate(L):
        s = []
        for x in w["win"]:
            n = len(x["y"]); p = pred[at:at + n].copy(); at += n
            if only is not None and not only[i]: continue
            p[~np.isin(x["t"], types)] = -1e9; _, mem = ED.apply_policy(x, p, tau, K); s.append(ED.window_score(x, mem) - x["s0"])
        G.append(np.mean(s) if s else np.nan)
    return np.array(G)
ctxcols = ["W", "pos", "b_xmean", "c_xmean", "n_members", "n_base", "n_bank", "n_ours", "mode", "b_n_base", "c_n_base", "b_first", "c_first", "b_last", "c_last"]
keep = np.array([c not in ctxcols for c in ED.COLS])
base = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=80, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=10, seed=0)
V = {"as run (500 r)": (base | dict(objective="regression"), 500, None),
     "small: 100 r, 15 leaves, 500/leaf": (base | dict(objective="regression", num_leaves=15, min_data_in_leaf=500), 100, None),
     "small, no well-level cols": (base | dict(objective="regression", num_leaves=15, min_data_in_leaf=500), 100, keep),
     "tiny: 40 r, 7 leaves, no well cols": (base | dict(objective="regression", num_leaves=7, min_data_in_leaf=1000), 40, keep)}
P = {}
for nm, (pr, nr, kc) in V.items():
    Xv = X if kc is None else X[:, kc]; o = np.zeros(len(y)); T = time.time()
    for k in range(5):
        tr = fold[g] != k; o[~tr] = lgb.train(pr, lgb.Dataset(Xv[tr], y[tr], weight=wt[tr]), nr).predict(Xv[~tr])
    P[nm] = o; a = [auc(o[t == q], y[t == q] > 1e-9) for q in (0, 1, 2)]; c = [np.corrcoef(o[t == q], y[t == q])[0, 1] for q in (0, 1, 2)]
    print(f"\n{nm} | AUC gain>0 DEL {a[0]:.3f} ADD {a[1]:.3f} REP {a[2]:.3f} | corr {c[0]:.3f} {c[1]:.3f} {c[2]:.3f} | {time.time() - T:.0f}s")
    for q, n in ((0, "DEL"), (1, "ADD"), (2, "REP")):
        s = np.flatnonzero(t == q); hi = s[np.argsort(-o[s])]
        print("  ", n, "top n: predicted / real mean change / share that helps:", " | ".join(f"{m}: {o[hi[:m]].mean():+.4f} / {y[hi[:m]].mean():+.4f} / {(y[hi[:m]] > 1e-9).mean():.2f}" for m in (50, 200, 800)))
    R = [(ty, tau, K, run(o, tau, K, ty)) for ty in ((0,), (0, 2), (0, 1, 2)) for tau in (.002, .005, .01, .02, .03) for K in (1, 3)]
    R.sort(key=lambda r: -r[3].mean()); print("   best policies:", "; ".join(f"{r[0]} tau {r[1]} K {r[2]}: {r[3].mean():+.4f}±{r[3].std() / len(L) ** .5:.4f}" for r in R[:3]), flush=True)
np.savez_compressed("work/pub8545/diag/oof.npz", **{f"p{i}": v for i, v in enumerate(P.values())})
