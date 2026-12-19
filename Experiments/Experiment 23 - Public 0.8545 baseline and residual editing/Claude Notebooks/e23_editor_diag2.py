import sys, time, numpy as np
exec(open("work/pub8545/diag/d1.py").read().split("ctxcols =")[0])
ctxcols = ["W", "b_xmean", "c_xmean", "pos", "mode"]; keep = np.array([c not in ctxcols for c in ED.COLS])
# target: the (marginal) F the edit adds or removes, bounded in [-1, 1]; rows whose curve does not count are left out of training
f, ok, w2, P_, S_, wi = [], [], [], [], [], []; n_w = 0
for i, w in enumerate(L):
    for x in w["win"]:
        c = x["counted"]; b, q = x["bc"][:, 0], x["bc"][:, 1]; tt = x["t"]; P0 = int((c & (x["src"] == 0)).sum()); G = x["G"]; s0 = x["s0"]; s1 = s0 + x["y"]
        cb, cq = np.where(b >= 0, c[b], False), np.where(q >= 0, c[q], False); P1 = P0 - np.where(tt != 1, cb, 0).astype(int) + np.where(tt != 0, cq, 0).astype(int)
        v = np.where(tt == 0, s0 * (P0 + G) / 2 - s1 * (P1 + G) / 2, s1 * (P1 + G) / 2 - s0 * (P0 + G) / 2)
        f.append(v); ok.append(np.where(tt == 0, cb, np.where(tt == 1, cq, cb & cq))); w2.append(np.full(len(v), 2 / (P0 + G) / len(w["win"]))); P_.append(np.full(len(v), (x["src"] == 0).sum())); S_.append(np.full(len(v), s0)); wi.append(np.full(len(v), n_w)); n_w += 1
f, ok, w2, P_, S_, wi = map(np.concatenate, (f, ok, w2, P_, S_, wi)); print("target range", f.min().round(3), f.max().round(3), "| counted share", ok.mean().round(3))
for q, n in ((0, "DEL"), (1, "ADD"), (2, "REP")): s = (t == q) & ok; print(n, "mean F", f[s].mean().round(3), "share <0.1", (f[s] < .1).mean().round(3), "share >0.5", (f[s] > .5).mean().round(3))
pr = base = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=10, seed=0)
def oofs(nr, kc, leaves):
    o = np.zeros(len(y)); Xv = X[:, kc]
    for k in range(5):
        for q in (0, 1, 2):
            tr = (fold[g] != k) & ok & (t == q); te = (fold[g] == k) & (t == q); o[te] = lgb.train(pr | dict(num_leaves=leaves), lgb.Dataset(Xv[tr], f[tr], weight=w2[tr] / w2[tr].mean()), nr).predict(Xv[te])
    return o
res = {}
for nm, (nr, kc, lv) in {"F model, 200 r": (200, np.ones(len(keep), bool), 31), "F model, 200 r, no position cols": (200, keep, 31), "F model, 80 r, 15 leaves, no position cols": (80, keep, 15)}.items():
    T = time.time(); o = oofs(nr, kc, lv); d = t == 0
    sm = np.bincount(wi[d], o[d].clip(0, 1), n_w); nb = np.bincount(wi[d], minlength=n_w); Sh = np.where(nb > 0, sm / np.maximum(nb, 1), .5)[wi]        # window score guess: mean predicted F of its base curves
    den = 2 * np.maximum(P_, 1) + 1; pred = np.where(t == 0, 2 / den * (Sh / 2 - o), np.where(t == 1, 2 / den * (o - Sh / 2), 2 / den * o)); res[nm] = pred
    print(f"\n{nm} | corr with F: DEL {np.corrcoef(o[d & ok], f[d & ok])[0, 1]:.3f} ADD {np.corrcoef(o[(t == 1) & ok], f[(t == 1) & ok])[0, 1]:.3f} REP {np.corrcoef(o[(t == 2) & ok], f[(t == 2) & ok])[0, 1]:.3f} | AUC gain>0", *[f"{auc(pred[t == q], y[t == q] > 1e-9):.3f}" for q in (0, 1, 2)], f"| {time.time() - T:.0f}s")
    for q, n in ((0, "DEL"), (1, "ADD"), (2, "REP")):
        s = np.flatnonzero(t == q); hi = s[np.argsort(-pred[s])]
        print("  ", n, "top n: predicted / real / share that helps:", " | ".join(f"{m}: {pred[hi[:m]].mean():+.4f} / {y[hi[:m]].mean():+.4f} / {(y[hi[:m]] > 1e-9).mean():.2f}" for m in (50, 200, 800)))
    grid = [(ty, tau, K) for ty in ((0,), (2,), (0, 2), (0, 1, 2)) for tau in (0, .001, .002, .004, .008, .015, .03) for K in (1, 3, 6)]; M = np.array([run(pred, tau, K, ty) for ty, tau, K in grid])
    od = np.argsort(-M.mean(1)); print("   best policies:", "; ".join(f"{grid[j][0]} tau {grid[j][1]} K {grid[j][2]}: {M[j].mean():+.4f}±{M[j].std() / len(L) ** .5:.4f} ({(M[j] > 1e-9).sum()} up {(M[j] < -1e-9).sum()} down)" for j in od[:4]))
    ne = np.zeros(len(L))
    for k in range(5): ne[fold == k] = M[np.argmax(M[:, fold != k].mean(1))][fold == k]
    print(f"   nested (policy chosen on the other folds): {ne.mean():+.4f} ± {ne.std() / len(L) ** .5:.4f}", flush=True)
np.savez_compressed("work/pub8545/diag/oof2.npz", **{f"p{i}": v for i, v in enumerate(res.values())})
