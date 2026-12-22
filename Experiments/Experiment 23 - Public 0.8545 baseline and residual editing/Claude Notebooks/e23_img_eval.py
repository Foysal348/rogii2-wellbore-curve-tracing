"""img_eval.py preds.pkl : OOF policy grid on the 177 training wells, then ONE dev32 evaluation with the chosen policy (exact window scores = official)."""
import sys, glob, gzip, pickle, json, numpy as np, pandas as pd
B = "repo/Experiments/Experiment 23 - Public 0.8545 baseline and residual editing/Claude Notebooks"; sys.path.insert(0, B)
import e23_editor as ED
P = pickle.load(open(sys.argv[1], "rb")); kind = pd.read_csv("work/pub8545/dev32.csv", dtype={"id": str}).set_index("id").kind.to_dict()
TR = [pickle.load(gzip.open(f)) for f in sorted(glob.glob("work/pub8545/table_trn/t/*.gz"))]; TR = [w for w in TR if w["win"] and w["id"] in P["oof"]]
DV = [pickle.load(gzip.open(f)) for f in sorted(glob.glob("work/pub8545/table_dev/t/*.gz"))]; DV = [w for w in DV if w["win"]]
for L, Q in ((TR, P["oof"]), (DV, P["dev"])):
    for w in L: assert len(Q[w["id"]]) == sum(len(x["y"]) for x in w["win"]), ("prediction count", w["id"])
def run(L, Q, tau, K, types, harm):
    G = []
    for w in L:
        q, at, s = np.asarray(Q[w["id"]], float), 0, []
        for x in w["win"]:
            n = len(x["y"]); g = q[at:at + n, 0].copy(); h = q[at:at + n, 1]; at += n
            g[~np.isin(x["t"], types) | (h > harm)] = -1e9; _, mem = ED.apply_policy(x, g, tau, K); s.append(ED.window_score(x, mem) - x["s0"])
        G.append(np.mean(s))
    return np.array(G)
TY = {"DEL": (0,), "REP": (2,), "DEL+REP": (0, 2), "ALL": (0, 1, 2)}; grid = [(tn, tau, K, h) for tn in TY for tau in (0.0, 0.002, 0.005, 0.01, 0.02, 0.04) for K in (1, 2, 3) for h in (1.01, 0.6, 0.4, 0.25)]
M = np.array([run(TR, P["oof"], tau, K, TY[tn], h) for tn, tau, K, h in grid]); fold = np.array([int(w["id"], 16) % 2 for w in TR])
G = pd.DataFrame([dict(types=a, tau=b, K=c, harm=d, gain=m.mean(), f0=m[fold == 0].mean(), f1=m[fold == 1].mean(), up=int((m > 1e-9).sum()), down=int((m < -1e-9).sum())) for (a, b, c, d), m in zip(grid, M)]).sort_values("gain", ascending=False)
print("== OOF policy grid, 177 training wells (well-mean gain), top 10\n", G.head(10).round(5).to_string(index=False))
ne = np.zeros(len(TR))
for k in (0, 1): ne[fold == k] = M[np.argmax(M[:, fold != k].mean(1))][fold == k]
print(f"nested OOF (policy picked on the other fold): {ne.mean():+.4f} ± {ne.std() / len(TR) ** .5:.4f}")
b = G.iloc[0]; pol = dict(types=list(TY[b.types]), tau=float(b.tau), K=int(b.K), harm=float(b.harm)); print("chosen on OOF:", pol)
if "--dev" in sys.argv:
    gg = run(DV, P["dev"], pol["tau"], pol["K"], pol["types"], pol["harm"]); rg = np.random.default_rng(0).integers(0, len(DV), (20000, len(DV))); bb = gg[rg].mean(1)
    kk = np.array([kind[w["id"]] for w in DV]); tw = {"colour": .624, "bin": .192, "pal": .184}; byk = {q: gg[kk == q].mean() for q in tw}; base = np.mean([np.mean([x["s0"] for x in w["win"]]) for w in DV])
    print(f"== DEV32 ONE evaluation: base {base:.4f} -> {base + gg.mean():.4f} | gain {gg.mean():+.4f} CI90 [{np.quantile(bb, .05):+.4f}, {np.quantile(bb, .95):+.4f}] | test-mix {sum(tw[q] * byk[q] for q in tw):+.4f} | "
          + " ".join(f"{q} {v:+.4f}" for q, v in byk.items()) + f" | wells up {(gg > 1e-9).sum()} down {(gg < -1e-9).sum()} | oracle capture {gg.mean() / 0.0575:.1%} of +0.0575")
    pd.DataFrame(dict(id=[w["id"] for w in DV], kind=kk, gain=gg)).sort_values("gain").to_csv("work/pub8545/diag/img_dev_wells.csv", index=False); json.dump(pol, open("work/pub8545/diag/img_policy.json", "w"))
