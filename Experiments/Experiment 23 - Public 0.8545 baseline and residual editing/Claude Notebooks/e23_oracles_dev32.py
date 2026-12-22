"""Standalone and joint oracles on the dev32 tables (pool: baseline + unused public candidates + CR, CRR, FIN). Exact where marked, greedy (true gains) otherwise."""
import sys, glob, gzip, pickle, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
B = "repo/Experiments/Experiment 23 - Public 0.8545 baseline and residual editing/Claude Notebooks"; sys.path.insert(0, B)
import e23_eval as E, e23_editor as ED
kind = pd.read_csv("work/pub8545/dev32.csv", dtype={"id": str}).set_index("id").kind.to_dict()
L = [pickle.load(gzip.open(f)) for f in sorted(glob.glob("work/pub8545/table_dev/t/*.gz"))]
def forced(F, nG, fixed, opt):
    """exact best: rows in `fixed` always count in P, any subset of `opt` may be added (Dinkelbach)"""
    if not nG: return 0.0
    Fx = F[fixed]; Fo = F[opt]; S = E.score(Fx, len(fixed), nG)[0] if len(fixed) else 0.0
    for _ in range(50):
        w = np.vstack([np.where(Fx >= .5, 2 * Fx, 0), np.where(Fo >= .5, np.maximum(0, 2 * Fo - S), 0)]) if len(fixed) + len(opt) else np.zeros((0, nG))
        if not w.size: return S
        a, b = linear_sum_assignment(-w); M = [(i, j) for i, j in zip(a, b) if w[i, j] > 0]; Fa = np.vstack([Fx, Fo])
        k = sum(1 for i, j in M if i >= len(fixed)); T = 2 * sum(Fa[i, j] for i, j in M) / (len(fixed) + k + nG)
        if T <= S + 1e-13: break
        S = T
    return S
def greedy(x, types, K=6):
    p = np.where(np.isin(x["t"], types), x["y"], -1e9).astype(float); _, mem = ED.apply_policy(x, p, 0.0, K); return ED.window_score(x, mem)
R = []
for w in L:
    acc = {k: [] for k in ("base", "DEL", "ADD", "DEL+ADD (any subset)", "REP greedy", "DEL+REP greedy", "ALL greedy K6", "ALL greedy K1")}
    for x in w["win"]:
        c = x["counted"]; src = x["src"]; F, G = x["F"], x["G"]; b = np.flatnonzero(c & (src == 0)); o = np.flatnonzero(c & (src != 0)); allc = np.flatnonzero(c)
        acc["base"].append(x["s0"]); acc["DEL"].append(E.oracle(F[b], G)[0] if len(b) else 0.0); acc["ADD"].append(forced(F, G, b, o))
        acc["DEL+ADD (any subset)"].append(E.oracle(F[allc], G)[0] if len(allc) else 0.0)
        acc["REP greedy"].append(greedy(x, (2,))); acc["DEL+REP greedy"].append(greedy(x, (0, 2))); acc["ALL greedy K6"].append(greedy(x, (0, 1, 2))); acc["ALL greedy K1"].append(greedy(x, (0, 1, 2), 1))
    R.append(dict(id=w["id"], kind=kind[w["id"]], **{k: np.mean(v) for k, v in acc.items()}))
R = pd.DataFrame(R); rg = np.random.default_rng(0).integers(0, len(R), (20000, len(R))); tw = {"colour": .624, "bin": .192, "pal": .184}
print(f"wells {len(R)} | base {R.base.mean():.4f}")
for k in R.columns[3:]:
    g = (R[k] - R.base).to_numpy(); b = g[rg].mean(1); byk = {q: g[(R.kind == q).to_numpy()].mean() for q in tw}
    print(f"{k:24s} gain {g.mean():+.4f}  CI90 [{np.quantile(b, .05):+.4f}, {np.quantile(b, .95):+.4f}]  test-mix {sum(tw[q] * byk[q] for q in tw):+.4f}  " + " ".join(f"{q} {v:+.4f}" for q, v in byk.items()))
R.to_csv("work/pub8545/diag/oracles_dev32.csv", index=False)
