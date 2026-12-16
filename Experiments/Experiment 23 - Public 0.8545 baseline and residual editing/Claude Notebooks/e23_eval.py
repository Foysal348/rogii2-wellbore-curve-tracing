"""E23 evaluation library on top of the official metric.py (its sampling, clipping and F are used as they are).
Window score identity: pairs + 0.5*missed + 0.5*spurious = 0.5*(P + G), so S = 2*sum(F) / (P + G) and
  1 - S = [ 2*sum(1 - F) + missed + spurious ] / (P + G)      (exact loss decomposition, additive over windows and wells)
Exact whole-curve selection oracle: the best subset of a candidate bank is the matching M (edges with F >= 0.5) that maximises
2*sum(F) / (|M| + G). This is a ratio, so the matching with the largest sum(F) is NOT always the best one (fewer pairs can score higher).
It is solved exactly by Dinkelbach iterations: repeat an assignment with edge weights 2F - S until S stops growing (checked against brute force)."""
import math, numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
WIN = 1600
class Well:
    """GT windows of one well. gt / zone as in train_curves csv (parsed json)."""
    def __init__(s, metric, gt, zone):
        s.m = metric; s.zone = np.asarray(zone, float); s.G = metric._Parts(metric._parse_curves(gt, ValueError, "gt")); s.win = []
        for ya in np.arange(math.floor(s.zone[:, 1].min() / WIN) * WIN, s.zone[:, 3].max(), WIN):
            z = s.zone.copy(); z[:, 1] = np.maximum(z[:, 1], ya); z[:, 3] = np.minimum(z[:, 3], ya + WIN); z = z[z[:, 3] > z[:, 1]]
            if len(z) == 0: continue
            g = s.G.window(z)
            if g: s.win.append((int(ya), z, g))
    def parts(s, curves): return s.m._Parts(s.m._parse_curves(curves, ValueError, "pred"))
    def clip(s, P, z):
        """[(index, prepared curve)] of the curves that keep >= MIN_LEN inside the window's zone (only these are counted as P)"""
        c = np.flatnonzero((P.ymax >= z[:, 1].min()) & (P.ymin <= z[:, 3].max())); o = [(int(i), s.m._prepare_sampled([P.curves[i]], z)) for i in c]; return [(i, q) for i, q in o if q is not None]
    def fmat(s, pc, g): return np.array([[s.m._pair_f(p, h) for h in g] for _, p in pc], float).reshape(len(pc), len(g))
def assign(F):
    if F.size == 0: return []
    a, b = linear_sum_assignment(-np.where(F >= 0.5, F, 0.0)); return [(int(i), int(j)) for i, j in zip(a, b) if F[i, j] >= 0.5]
def score(F, nP, nG):
    M = assign(F); sf = sum(F[i, j] for i, j in M); return 2 * sf / (nP + nG), M, sf
def oracle(F, nG):
    if not nG or F.size == 0: return 0.0, []
    S, best = 0.0, []
    for _ in range(50):
        w = np.where(F >= 0.5, np.maximum(0.0, 2 * F - S), 0.0); a, b = linear_sum_assignment(-w); M = [(int(i), int(j)) for i, j in zip(a, b) if w[i, j] > 0]; T = 2 * sum(F[i, j] for i, j in M) / (len(M) + nG)
        if T <= S + 1e-13: break
        S, best = T, M
    return S, best
def causes(pc, g, M, tau=4.0):
    """Why each GT curve is missed and each predicted curve is spurious. Shares are of 1-px samples within 4 px."""
    e = tau + 1e-9; mg, mp = {j: i for i, j in M}, {i: j for i, j in M}; nP, nG = len(pc), len(g); R, Q = np.zeros((nP, nG)), np.zeros((nP, nG)); hit = {}
    for i, (_, p) in enumerate(pc):
        for j, h in enumerate(g):
            if p.bbox[0] > h.bbox[2] + e or h.bbox[0] > p.bbox[2] + e or p.bbox[1] > h.bbox[3] + e or h.bbox[1] > p.bbox[3] + e: continue
            dg = np.isfinite(p.tree.query(h.pts, distance_upper_bound=e)[0]); R[i, j] = dg.mean(); hit[i, j] = dg
            Q[i, j] = np.isfinite(h.tree.query(p.pts, distance_upper_bound=e)[0]).mean()
    miss = []
    for j in range(nG):
        if j in mg: continue
        cov = np.zeros(len(g[j].pts), bool)
        for i in range(nP):
            if (i, j) in hit: cov |= hit[i, j]
        u = float(cov.mean()); b = int(R[:, j].argmax()) if nP else -1; r = float(R[b, j]) if nP else 0.0
        if u < 0.25: k = "not_found"
        elif r >= 0.5: k = "merged" if (b in mp or (Q[b] >= 0.25).sum() >= 2) else "noisy"      # a curve follows it but belongs to another GT / follows several
        elif u >= 0.5:
            own = [i for i in range(nP) if R[i, j] >= 0.1]; k = "switched" if any(i in mp or Q[i].max() > Q[i, j] + 0.2 for i in own) else "split"
        else: k = "partial"
        miss.append((j, k, u))
    spur = []
    for i in range(nP):
        if i in mp: continue
        tot = float(min(1.0, Q[i].max())) if nG else 0.0; several = int((Q[i] >= 0.25).sum())
        k = "off_gt" if Q[i].sum() < 0.3 else ("mixed" if several >= 2 and tot < 0.75 else ("duplicate" if int(Q[i].argmax()) in mg else "fragment")); spur.append((i, k, tot))
    return miss, spur
MISS, SPUR = ("not_found", "partial", "split", "switched", "merged", "noisy"), ("off_gt", "duplicate", "fragment", "mixed")
def eval_well(W, curves, want_causes=True):
    """rows, one per scored window: S, P, G, pairs, mean F, loss parts, causes"""
    P = W.parts(curves) if curves else W.m._Parts([]); out = []
    for ya, z, g in W.win:
        pc = W.clip(P, z) if curves else []; F = W.fmat(pc, g); nP, nG = len(pc), len(g); S, M, sf = score(F, nP, nG); T = nP + nG
        r = dict(y=ya, S=S, P=nP, G=nG, pairs=len(M), sumF=sf, L_fit=2 * (len(M) - sf) / T, L_missed=(nG - len(M)) / T, L_spur=(nP - len(M)) / T)
        if want_causes:
            ms, sp = causes(pc, g, M); r.update({"m_" + k: sum(1 for x in ms if x[1] == k) for k in MISS}); r.update({"s_" + k: sum(1 for x in sp if x[1] == k) for k in SPUR})
            r.update({"Lm_" + k: r["m_" + k] / T for k in MISS}); r.update({"Ls_" + k: r["s_" + k] / T for k in SPUR})
        out.append(r)
    return out
def crossings(g, near=4.0):
    """pairs of GT curves in a window that come within `near` px of each other"""
    n = 0
    for a in range(len(g)):
        for b in range(a + 1, len(g)):
            A, B = g[a], g[b]
            if A.bbox[0] > B.bbox[2] + near or B.bbox[0] > A.bbox[2] + near or A.bbox[1] > B.bbox[3] + near or B.bbox[1] > A.bbox[3] + near: continue
            if np.isfinite(A.tree.query(B.pts[::4], distance_upper_bound=near)[0]).any(): n += 1
    return n
