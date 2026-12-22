"""E23 residual editor on top of the public baseline: DELETE / ADD / REPLACE of whole curves inside one 1,600-row window.

Pool of a window: the baseline curves (final output), the public candidates the baseline did not keep, and our CR, CRR (filter >= 0.15) and FIN curves.
Features use only images, maps and curves; labels give the target (exact change of the official window score) and nothing else.
Every curve is described on 400 cells of 4 rows (row = top + 4k .. top + 4k + 3), x = median of its 1-px samples in the cell.
"""
import numpy as np
import e23_eval as E

NC, CELL, WIN, TAU = 400, 4, 1600, 4.0
SRC = {"base": 0, "bank0": 1, "bank1": 2, "bank2": 3, "bank3": 4, "bank4": 5, "CR": 6, "CRR": 7, "FIN": 8}
GROUPS = [("base", (0,)), ("graph", (1,)), ("det", (2, 3, 4, 5)), ("CR", (6,)), ("CRR", (7,)), ("FIN", (8,))]
MODE = {"RGB": 0, "RGBA": 0, "P": 1, "1": 2, "L": 3}
KEEPS = ("keep_base", "keep_payoff", "keep_optical", "keep_first", "keep_second")


def cells(sp, ya):
    """official 1-px samples of one curve (metric._Sampled) -> x per cell of window ya (NaN where absent)"""
    o = np.full(NC, np.nan, np.float32)
    lo, hi = np.searchsorted(sp.ys, ya, "left"), np.searchsorted(sp.ys, ya + WIN, "left")
    if hi <= lo: return o
    p = sp.pts[sp.order[lo:hi]]; k = ((p[:, 1] - ya) // CELL).astype(np.int64).clip(0, NC - 1); x = p[:, 0]
    s = np.lexsort((x, k)); k, x = k[s], x[s]; st = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]); n = np.diff(np.r_[st, len(k)])
    o[k[st]] = x[st + n // 2]; return o


def grid_polylines(G, top):
    """public candidate grid (n x 400 int16, -1 = absent, row = top + 4k + 1) -> polylines"""
    out = []
    for g in G:
        r = np.flatnonzero(g >= 0); c = []
        for q in np.split(r, np.flatnonzero(np.diff(r) > 1) + 1) if len(r) else []:
            if len(q) >= 2: c += ([None] if c else []) + np.column_stack((g[q], top + 4 * q + 1)).astype(float).tolist()
        out.append(c)
    return out


def curve_feats(X, Pm, W):
    """per member: shape and map support. X n x 400 (NaN = absent), Pm n x 400 map values 0..255 at the cells"""
    pres = ~np.isnan(X); n = len(X); cnt = pres.sum(1); safe = np.maximum(cnt, 1)
    idx = np.arange(NC); first = np.where(cnt > 0, np.argmax(pres, 1), 0); last = np.where(cnt > 0, NC - 1 - np.argmax(pres[:, ::-1], 1), 0)
    runs = (pres[:, 1:] & ~pres[:, :-1]).sum(1) + pres[:, 0]
    xm = np.where(pres, X, 0).sum(1) / safe; xs = np.sqrt(np.maximum(np.where(pres, X * X, 0).sum(1) / safe - xm ** 2, 0))
    both = pres[:, 1:] & pres[:, :-1]; dx = np.abs(np.diff(np.nan_to_num(X), axis=1)) * both; nb = np.maximum(both.sum(1), 1)
    pm = np.where(pres, Pm, np.nan)
    with np.errstate(all="ignore"):
        p10 = np.nan_to_num(np.nanpercentile(pm, 10, axis=1), nan=0.0); pmean = np.nan_to_num(np.nanmean(pm, 1), nan=0.0)
    return np.column_stack((cnt / NC, first / NC, last / NC, (last - first + 1) * (cnt > 0) / NC, runs, xm / W, xs / W, dx.sum(1) / nb, dx.max(1, initial=0), (dx > 8).sum(1) / nb,
                            pmean / 255, p10 / 255, (np.where(pres, Pm, 0) >= 102).sum(1) / safe)).astype(np.float32)
CF = ["rows", "first", "last", "span", "runs", "xmean", "xstd", "jag", "jagmax", "jumps", "map", "map10", "mapon"]


def window_members(W, win, srcs, ymap):
    """srcs: list of (src code, metric._Parts, indices, meta n x 8 [conf, p, keep flags x5, keep_final]) for this window.
    -> dict with X, src, meta, F (n x G), counted (n), ids [(code, index)]"""
    ya, z, g = win; X, S, M, ids, F, cnt = [], [], [], [], [], []
    for code, P, ix, meta in srcs:
        if not len(ix): continue
        clip = dict(W.clip(P, z))                                       # prepared (zone-clipped, >= 50 px) curves that count in P
        for j, i in enumerate(ix):
            x = cells(P.curves[i], ya)
            nc = (~np.isnan(x)).sum()
            if (code != 0 and nc < 3) or (code == 0 and nc < 1 and int(i) not in clip): continue   # candidates: >= 3 cells, label-free; baseline: every piece that counts
            X.append(x); S.append(code); M.append(meta[j]); ids.append((code, int(i))); c = clip.get(int(i)); cnt.append(c is not None)
            F.append(W.fmat([(0, c)], g)[0] if c is not None else np.zeros(len(g)))
    if not X: return None
    X = np.array(X, np.float32); H, Wd = ymap.shape; rows = (ya + CELL * np.arange(NC) + 1).clip(0, H - 1)
    xi = np.nan_to_num(np.rint(X), nan=0).astype(np.int64).clip(0, Wd - 1); Pm = ymap[rows[None, :].repeat(len(X), 0), xi].astype(np.float32)
    return dict(X=X, src=np.array(S, np.int8), meta=np.array(M, np.float32), F=np.array(F, np.float32).reshape(len(X), len(g)), counted=np.array(cnt), ids=ids, Pm=Pm, G=len(g), ya=ya)


def coverage(X):
    """cov[q, r] = share of q's cells with r within 4 px; close[q, r] cell mask kept implicit"""
    pres = ~np.isnan(X); n = len(X); d = np.abs(X[:, None] - X[None]); close = (d <= TAU) & pres[:, None] & pres[None]
    cov = close.sum(2) / np.maximum(pres.sum(1), 1)[:, None]; np.fill_diagonal(cov, 0); return cov.astype(np.float32), close


def member_feats(m, W, mode, H):
    X, src = m["X"], m["src"]; n = len(X); cov, close = coverage(X); pres = ~np.isnan(X); cnt = np.maximum(pres.sum(1), 1)
    base = src == 0; f = [curve_feats(X, m["Pm"], W), m["meta"]]
    for name, codes in GROUPS:
        gm = np.isin(src, codes); cl = close & gm[None, :, None]
        for q in range(n): cl[q, q] = False
        f.append(np.column_stack((cl.any(1).sum(1) / cnt, np.where(gm[None], cov, 0).max(1), (np.where(gm[None], cov, 0) >= 0.5).sum(1))))
    bc = np.where(base[None], cov, 0); b = bc.argmax(1); hb = base.any() & (bc.max(1) > 0)
    f.append(np.column_stack((bc.max(1), np.where(hb, cov[b, np.arange(n)], 0), base.sum() * np.ones(n), np.where(hb, f[0][b, 10], -1))))
    return np.concatenate(f, 1).astype(np.float32), cov, close, b, hb
MF = CF + ["conf", "pfilt"] + list(KEEPS) + ["keep_final"] + [f"{g}_{k}" for g, _ in GROUPS for k in ("union", "max", "n50")] + ["base_cov", "base_rev", "n_base", "base_map"]


def pair_feats(m, cov, q, r):
    X = m["X"]; a, b = ~np.isnan(X[q]), ~np.isnan(X[r]); both = a & b; nb = max(both.sum(), 1); d = np.abs(X[q] - X[r])[both]; un = max((a | b).sum(), 1)
    return [cov[q, r], cov[r, q], d.mean() if len(d) else -1, (d > 6).sum() / nb, (a & ~b).sum() / un, (b & ~a).sum() / un, m["Pm"][q][a].mean() / 255 - (m["Pm"][r][b].mean() / 255 if b.any() else 0)]
PF = ["cov_cb", "cov_bc", "dxmean", "diverge", "only_c", "only_b", "map_diff"]


def score(F, rows, nG):
    """official window score of the set `rows` (members that count)"""
    if not len(rows): return 0.0
    return E.score(F[rows], len(rows), nG)[0]


def moves(m, feats, cov, b, hb, ctx, rep_min=0.25):
    """-> types (0 DEL, 1 ADD, 2 REP), (b, c) indices, X, target dS"""
    src, cnt, F, G = m["src"], m["counted"], m["F"], m["G"]; base = np.flatnonzero(src == 0); cand = np.flatnonzero(src != 0)
    cur = [i for i in base if cnt[i]]; s0 = score(F, cur, G); T, BC, Y, R = [], [], [], []
    nf = feats.shape[1]; nan = np.full(nf, np.nan, np.float32); npf = len(PF)
    def add(t, bi, ci, new):
        T.append(t); BC.append((bi, ci)); Y.append(score(F, [i for i in new if cnt[i]], G) - s0)
        fb = feats[bi] if bi >= 0 else nan; fc = feats[ci] if ci >= 0 else nan; p = pair_feats(m, cov, ci, bi) if (bi >= 0 and ci >= 0) else [np.nan] * npf
        R.append(np.concatenate(([t], ctx, fb, fc, p)).astype(np.float32))
    for i in base: add(0, i, -1, [j for j in base if j != i])
    for c in cand:
        add(1, int(b[c]) if hb[c] else -1, c, list(base) + [c])          # ADD: the best base partner is context only, it stays
        part = [i for i in base if cov[c, i] >= rep_min or cov[i, c] >= rep_min]
        for i in sorted(part, key=lambda i: -(cov[c, i] + cov[i, c]))[:2]: add(2, i, c, [j for j in base if j != i] + [c])
    return np.array(T, np.int8), np.array(BC, np.int32).reshape(-1, 2), np.array(R, np.float32), np.array(Y, np.float32), s0
COLS = ["type"] + ["mode", "W", "pos", "n_members", "n_base", "n_bank", "n_ours"] + [f"b_{c}" for c in MF] + [f"c_{c}" for c in MF] + PF


def well_table(metric, gt, zone, final, cap, sets, ours, ymap, mode):
    """all scored windows of one labelled well -> list of window dicts (moves, X, dS, F, counted, src, cov, ids)"""
    W = E.Well(metric, gt, zone); return windows(metric, W, W.win, final, cap, sets, ours, ymap, mode)


def filter_ours(ours):
    """CR and CRR are kept at filter p >= 0.15 (as in the dev32 oracles), FIN as it is"""
    return {k: ([c for c, q in zip(cs, p) if k == "FIN" or q >= 0.15], np.asarray([q for q in p if k == "FIN" or q >= 0.15], np.float32)) for k, (cs, p) in ours.items() if k in ("CR", "CRR", "FIN")}


def windows(metric, W, wins, final, cap, sets, ours, ymap, mode, refs=False):
    """ours: {name: (curves, filter p)}. refs=True keeps the public candidate polylines of every window (needed to write the edits)"""
    ours = filter_ours(ours)
    H, Wd = ymap.shape; Pf = W.parts(final); a = np.r_[0, np.cumsum(sets["n"])]; at = {int(y): k for k, y in enumerate(sets["tops"])}
    flags = np.column_stack([sets[k] for k in KEEPS + ("keep_final",)]).astype(np.float32); conf = sets["conf"].astype(np.float32); bsrc = sets["source"].astype(int)
    OP = {k: (W.parts(c), p) for k, (c, p) in ours.items()}; out = []
    for win in wins:
        ya = int(win[0]); pl = []; srcs = [(0, Pf, np.flatnonzero((Pf.ymax >= ya) & (Pf.ymin < ya + WIN)), None)]
        k = at.get(ya)
        if k is not None:
            sl = slice(a[k], a[k + 1]); un = np.flatnonzero(~sets["keep_final"][sl].astype(bool)); G = cap[f"{k}_grid"]
            pl = grid_polylines(G[un], ya); ok = np.array([len(q) >= 2 for q in pl], bool); un = un[ok]; pl = [q for q, o in zip(pl, ok) if o]
            if len(un):
                Pb = W.parts(pl)
                for code in range(5):
                    j = np.flatnonzero(bsrc[sl][un] == code)
                    if len(j): srcs.append((1 + code, Pb, j, np.column_stack((conf[sl][un][j], np.zeros(len(j)), flags[sl][un][j]))))
        for name in ("CR", "CRR", "FIN"):
            if name not in OP: continue
            P, p = OP[name]; ix = np.flatnonzero((P.ymax >= ya) & (P.ymin < ya + WIN)) if len(P.curves) else []
            srcs.append((SRC[name], P, ix, np.column_stack((np.full(len(ix), -1.0), p[ix] if len(ix) else np.zeros(0), np.full((len(ix), 6), -1.0)))))
        srcs[0] = (0, Pf, srcs[0][2], np.column_stack((np.full(len(srcs[0][2]), -1.0), np.full(len(srcs[0][2]), -1.0), np.ones((len(srcs[0][2]), 6)))))
        m = window_members(W, win, srcs, ymap)
        if m is None: continue
        feats, cov, close, b, hb = member_feats(m, Wd, mode, H)
        ctx = [MODE.get(mode, 4), Wd, ya / H, len(m["src"]), (m["src"] == 0).sum(), ((m["src"] >= 1) & (m["src"] <= 5)).sum(), (m["src"] >= 6).sum()]
        t, bc, X, y, s0 = moves(m, feats, cov, b, hb, ctx)
        out.append(dict(ya=ya, G=m["G"], s0=s0, t=t, bc=bc, X=X, y=y, F=m["F"], counted=m["counted"], src=m["src"], cov=cov.astype(np.float16), ids=m["ids"], **(dict(bank=pl) if refs else {})))
    return out


def apply_policy(w, pred, tau, K, dup=0.5):
    """greedy edits of one window -> chosen moves and the member set after them"""
    base = list(np.flatnonzero(w["src"] == 0)); cur = set(base); used_b, added, chosen = set(), [], []
    for j in np.argsort(-pred):
        if pred[j] <= tau or len(chosen) >= K: break
        t, (bi, ci) = w["t"][j], w["bc"][j]
        if t == 0:
            if bi in used_b or bi not in cur: continue
            cur.discard(bi); used_b.add(bi)
        else:
            if ci in cur or any(float(w["cov"][ci, q]) >= dup or float(w["cov"][q, ci]) >= dup for q in added): continue
            if t == 2:
                if bi in used_b or bi not in cur: continue
                cur.discard(bi); used_b.add(bi)
            cur.add(ci); added.append(ci)
        chosen.append(j)
    return chosen, sorted(cur)


def window_score(w, members):
    rows = [i for i in members if w["counted"][i]]; return score(w["F"], rows, w["G"])


class NoLabels:
    """stand-in for e23_eval.Well on an unlabelled well: every 1,600-row window, nothing counts"""
    def __init__(s, metric, H): s.m = metric; s.win = [(ya, None, []) for ya in range(0, int(H), WIN)]
    def parts(s, curves): return s.m._Parts(s.m._parse_curves(curves, ValueError, "pred") if curves else [])
    def clip(s, P, z): return []
    def fmat(s, pc, g): return np.zeros((len(pc), 0))


def split(curve):
    out, cur = [], []
    for p in list(curve) + [None]:
        if p is None:
            if len(cur) >= 2: out.append(np.asarray(cur, float))
            cur = []
        else: cur.append(p[:2])
    return out


def clip_part(P, a, b):
    """pieces of polyline P (k x 2) with a <= y <= b, cut exactly at the bounds"""
    out, cur = [], []
    def flush():
        if len(cur) >= 2: out.append(np.asarray(cur))
        cur.clear()
    for i in range(len(P) - 1):
        p, q = P[i], P[i + 1]; dy = q[1] - p[1]
        if dy == 0:
            if not (a <= p[1] <= b): flush(); continue
            lo, hi = 0.0, 1.0
        else:
            t0, t1 = (a - p[1]) / dy, (b - p[1]) / dy; lo, hi = max(min(t0, t1), 0.0), min(max(t0, t1), 1.0)
            if lo > hi: flush(); continue
        s_, e_ = p + lo * (q - p), p + hi * (q - p)
        if lo > 0 or not cur: flush(); cur.append(s_)
        cur.append(e_)
        if hi < 1: flush()
    flush(); return out


def join(parts):
    line = []
    for P in parts:
        if len(P) < 2: continue
        if line: line.append(None)
        line.extend(np.round(P, 3).tolist())
    return line


def clip_rows(curve, a, b): return join([q for P in split(curve) for q in clip_part(P, a, b)])


def apply_delta(final, dels, adds):
    """dels: [(curve index, window top)], adds: [(window top, polyline)] -> new curve list (added pieces packed into tracks)"""
    rm = {}
    for j, y in dels: rm.setdefault(int(j), set()).add(int(y))
    out = []
    for j, c in enumerate(final):
        if j not in rm: out.append(c); continue
        ys = sorted(rm[j]); iv, lo = [], -1e18
        for y in ys: iv.append((lo, y - 1e-3)); lo = y + WIN
        iv.append((lo, 1e18)); line = join([q for P in split(c) for a, b in iv for q in clip_part(P, a, b)])
        if line: out.append(line)
    by = {}
    for y, pl in adds:
        if pl: by.setdefault(int(y), []).append(pl)
    tracks = []
    for y in sorted(by):
        for i, pl in enumerate(by[y]):
            if i == len(tracks): tracks.append([])
            if tracks[i]: tracks[i].append(None)
            tracks[i].extend(pl)
    return out + [t for t in tracks if t]


def well_delta(metric, H, final, cap, sets, ours, ymap, mode, predict, pol, W=None):
    """label-free edits of one well (the test path): -> dels, adds, number of moves by type"""
    W = W or NoLabels(metric, H); T = windows(metric, W, W.win, final, cap, sets, ours, ymap, mode, refs=True)
    return window_deltas(T, [np.asarray(predict(x["X"]), float) if len(x["t"]) else None for x in T], pol, filter_ours(ours))


def window_deltas(T, preds, pol, OF):
    """windows with refs + per-window predictions + policy -> dels, adds, number of moves by type"""
    nm = {6: "CR", 7: "CRR", 8: "FIN"}; dels, adds, n = [], [], [0, 0, 0]
    for x, p in zip(T, preds):
        if not len(x["t"]): continue
        p = p.astype(float).copy()
        if pol.get("off"): p = p + np.asarray(pol["off"], float)[np.minimum(x["t"], 2)] * np.isin(x["t"], (0, 1, 2))   # per-type threshold shift (DEL, ADD, REP)
        p[~np.isin(x["t"], pol["types"])] = -1e9; ch, _ = apply_policy(x, p, pol["tau"], pol["K"])
        for j in ch:
            t, (bi, ci) = int(x["t"][j]), x["bc"][j]; n[t] += 1
            if t in (0, 2): dels.append((x["ids"][bi][1], x["ya"]))
            if t in (1, 2):
                code, i = x["ids"][ci]; adds.append((x["ya"], x["bank"][i] if 1 <= code <= 5 else clip_rows(OF[nm[code]][0][i], x["ya"], x["ya"] + WIN - 1e-3)))
    return dels, adds, n
