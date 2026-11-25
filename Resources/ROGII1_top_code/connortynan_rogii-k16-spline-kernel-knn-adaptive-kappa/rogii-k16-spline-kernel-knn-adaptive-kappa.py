"""ROGII v8: v6 deterministic stack + lb71-style GBM meta-layer (LGBM x15 over 17
arm/disagreement/look-around features incl. a 16-seed particle-filter arm) + U-projection.
LOO pooled 8.061 (split-half honest +0.24/+0.40 cold vs v7.1); v7 committee (LB 9.745) and v6
remain as graceful fallbacks. Deterministic (fixed seeds)."""
import glob
import os

import numpy as np
import pandas as pd

DATA = "/kaggle/input/rogii-wellbore-geology-prediction"
OUT = "/kaggle/working/submission.csv"
if not os.path.isdir(DATA):
    import kagglehub
    DATA = kagglehub.competition_download("rogii-wellbore-geology-prediction")
    OUT = "submission.csv"
COMP = "rogii-wellbore-geology-prediction"
THETA0 = 118.4
K = 16
LL_K, LL_H = 50, 500.0
RIDGE = 1.0
RHO = 10.0
GATE = 0.35
FIELD_MIN_PROJ = 0.3
KBINS = [0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18]
KAPPA_REGIMES = [0.0, 1000.0, 1500.0, 2000.0]
NBIN = len(KBINS) - 1
ROT_MAX = 60.0

def segment_geometry(X, Y, s, n):
    edges = np.linspace(0, n, K + 1)
    segid = np.clip(np.searchsorted(edges[1:], np.arange(1, n + 1.0), side="left"), 0, K - 1)
    mid = np.empty((K, 2))
    proj = np.empty(K)
    az = np.empty(K)
    for j in range(K):
        f0 = s + 1 + int(edges[j])
        f1 = min(s + 1 + max(int(edges[j + 1]) - 1, int(edges[j])), len(X) - 1)
        az[j] = np.arctan2(Y[f1] - Y[f0], X[f1] - X[f0])
        mid[j] = ((X[f0] + X[f1]) / 2, (Y[f0] + Y[f1]) / 2)
        proj[j] = np.cos(az[j] - np.radians(THETA0))
    return segid, mid, proj, az

def fit_coeffs(R0, U, n, rho=0.0):
    t = np.arange(1, n + 1.0)
    edges = np.linspace(0, n, K + 1)
    phi = np.column_stack([np.clip(t - edges[j], 0, edges[j + 1] - edges[j]) for j in range(K)])
    A = phi.T @ phi
    if rho > 0:
        Dm = np.diff(np.eye(K), axis=0)
        A = A + rho * np.mean(np.diag(phi.T @ phi)) * Dm.T @ Dm
    return np.linalg.solve(A, phi.T @ (R0 - U))

def load_train(path, with_gr=False):
    """773 training wells -> list of dicts with lateral arrays, segmentation, coefficients,
    ANCC surface samples attached as module-level pack via build_fields()."""
    wells = []
    for fp in sorted(glob.glob(os.path.join(path, "train", "*__horizontal_well.csv"))):
        cols = ["X", "Y", "Z", "MD", "TVT", "TVT_input", "ANCC"] + (["GR"] if with_gr else [])
        w = pd.read_csv(fp, usecols=cols)
        X, Y, Z = w["X"].to_numpy(), w["Y"].to_numpy(), w["Z"].to_numpy()
        tvt, ti = w["TVT"].to_numpy(), w["TVT_input"].to_numpy()
        s = int(np.where(np.isfinite(ti))[0].max())
        ndz = -np.diff(Z)[s:]
        n = len(ndz)
        U = np.cumsum(ndz)
        R0 = tvt[s + 1:] - tvt[s]
        segid, mid, proj, az = segment_geometry(X, Y, s, n)
        wd = dict(wid=os.path.basename(fp).split("__")[0], wi=len(wells), s=s, n=n,
                  ndz=ndz, U=U, R0=R0, anchor=tvt[s], tvt=tvt,
                  c_raw=fit_coeffs(R0, U, n, rho=0.0), c_sm=fit_coeffs(R0, U, n, rho=RHO),
                  segid=segid, mid=mid, proj=proj, az=az, X=X, Y=Y,
                  anc=w["ANCC"].to_numpy())
        if with_gr:
            wd["gr"] = w["GR"].to_numpy()
        wells.append(wd)
    return wells

def load_test(path, with_gr=False):
    tests = []
    for fp in sorted(glob.glob(os.path.join(path, "test", "*__horizontal_well.csv"))):
        cols = ["X", "Y", "Z", "MD", "TVT_input"] + (["GR"] if with_gr else [])
        w = pd.read_csv(fp, usecols=cols)
        X, Y, Z = w["X"].to_numpy(), w["Y"].to_numpy(), w["Z"].to_numpy()
        ti = w["TVT_input"].to_numpy()
        s = int(np.where(np.isfinite(ti))[0].max())
        ndz = -np.diff(Z)[s:]
        n = len(ndz)
        segid, mid, proj, az = segment_geometry(X, Y, s, n)
        wd = dict(wid=os.path.basename(fp).split("__")[0], s=s, n=n, ndz=ndz,
                  ti=ti, anchor=ti[s], segid=segid, mid=mid, proj=proj, az=az, X=X, Y=Y,
                  z_eval=Z[s + 1:])
        if with_gr:
            wd["gr"] = w["GR"].to_numpy()
        tests.append(wd)
    return tests

def build_fields(wells):
    """dual donor fields + ANCC surface samples + global surface gradient direction."""
    def pack(key):
        return np.array([(wd["mid"][j, 0], wd["mid"][j, 1], wd[key][j] / wd["proj"][j], wd["wi"])
                         for wd in wells for j in range(K) if abs(wd["proj"][j]) > FIELD_MIN_PROJ])
    F_raw, F_sm = pack("c_raw"), pack("c_sm")
    SP = []
    for wd in wells:
        st = max(len(wd["X"]) // 120, 1)
        anc = wd["anc"][::st]
        SP.append(np.column_stack([wd["X"][::st], wd["Y"][::st], anc,
                                   np.full(len(anc), wd["wi"])]))
    SP = np.vstack(SP)
    SP = SP[np.isfinite(SP[:, 2])]
    Xg = np.column_stack([np.ones(len(SP)), SP[:, 0] - SP[:, 0].mean(), SP[:, 1] - SP[:, 1].mean()])
    gb = np.linalg.lstsq(Xg, SP[:, 2], rcond=None)[0]
    return F_raw, F_sm, SP, np.arctan2(gb[2], gb[1])

def local_linear(field, own_wi, mid, min_dist=0.0):
    keep = field[:, 3] != own_wi
    fx, fy, fD = field[keep, 0], field[keep, 1], field[keep, 2]
    KK = len(mid)
    Dh = np.empty(KK)
    dd = np.empty(KK)
    for j in range(KK):
        d2 = (fx - mid[j, 0]) ** 2 + (fy - mid[j, 1]) ** 2
        cand = np.where(d2 >= min_dist * min_dist)[0] if min_dist else np.arange(len(d2))
        sel = cand[np.argpartition(d2[cand], LL_K)[:LL_K]]
        w = np.exp(np.maximum(-d2[sel] / (2 * LL_H ** 2), -700))
        dx = (fx[sel] - mid[j, 0]) / 1000.0
        dy = (fy[sel] - mid[j, 1]) / 1000.0
        Xd = np.column_stack([np.ones(len(sel)), dx, dy])
        A = (Xd * w[:, None]).T @ Xd + RIDGE * np.sum(w) * np.diag([0.0, 1.0, 1.0])
        Dh[j] = np.linalg.solve(A, (Xd * w[:, None]).T @ fD[sel])[0]
        dd[j] = np.sqrt(np.median(np.sort(d2[sel])[:15]))
    return Dh, dd

def kernel_mean(field, own_wi, mid, min_dist=0.0):
    keep = field[:, 3] != own_wi
    fx, fy, fD = field[keep, 0], field[keep, 1], field[keep, 2]
    KK = len(mid)
    Dh = np.empty(KK)
    for j in range(KK):
        d2 = (fx - mid[j, 0]) ** 2 + (fy - mid[j, 1]) ** 2
        cand = np.where(d2 >= min_dist * min_dist)[0] if min_dist else np.arange(len(d2))
        sel = cand[np.argpartition(d2[cand], 15)[:15]]
        w = np.exp(np.maximum(-d2[sel] / (2 * 500.0 ** 2), -700))
        Dh[j] = np.sum(w * fD[sel]) / np.sum(w)
    return Dh

def theta_loc_at(SP, mids, own_wi, g_dir, h=1500.0):
    out = np.empty(len(mids))
    for q in range(len(mids)):
        d2 = (SP[:, 0] - mids[q, 0]) ** 2 + (SP[:, 1] - mids[q, 1]) ** 2
        m = (d2 < (4 * h) ** 2) & (SP[:, 3] != own_wi)
        if m.sum() < 30:
            out[q] = g_dir
            continue
        w = np.exp(-d2[m] / (2 * h * h))
        x = SP[m, 0] - mids[q, 0]
        y = SP[m, 1] - mids[q, 1]
        z = SP[m, 2]
        A = np.array([[np.sum(w), np.sum(w * x), np.sum(w * y)],
                      [np.sum(w * x), np.sum(w * x * x), np.sum(w * x * y)],
                      [np.sum(w * y), np.sum(w * x * y), np.sum(w * y * y)]])
        try:
            beta = np.linalg.solve(A, np.array([np.sum(w * z), np.sum(w * x * z), np.sum(w * y * z)]))
            out[q] = np.arctan2(beta[2], beta[1])
        except np.linalg.LinAlgError:
            out[q] = g_dir
    return out

def committee_inputs(wd, F_raw, SP, g_dir, min_dist=0.0):
    """(substituted drift per segment, per-step mask) for gated segments, or None."""
    if not (np.abs(wd["proj"]) < GATE).any():
        return None
    th = theta_loc_at(SP, wd["mid"], wd.get("wi", -1), g_dir)
    rot = np.degrees(np.abs(np.arctan2(np.sin(th - np.radians(THETA0)),
                                       np.cos(th - np.radians(THETA0)))))
    Dk = kernel_mean(F_raw, wd.get("wi", -1), wd["mid"], min_dist=min_dist)
    chL = Dk * np.cos(wd["az"] - th)
    subm = (np.abs(wd["proj"][wd["segid"]]) < GATE) & (rot < ROT_MAX)[wd["segid"]]
    return chL, subm

def build_columns(ndz, segid, proj, ch_raw, ch_sm, dd, sub=None):
    """the 12 kappa design columns for one well."""
    gated = np.abs(proj[segid]) < GATE
    gr_ = np.where(gated, 0.0, ndz + ch_raw[segid])
    gs_ = np.where(gated, 0.0, ndz + ch_sm[segid])
    bstep = np.digitize(dd, KBINS[1:-1])[segid]
    pos = (segid + 0.5) / K
    cols = [np.cumsum(np.where(bstep == b, gr_, 0.0)) for b in range(NBIN)]
    cols += [np.cumsum(np.where(bstep == b, gs_, 0.0)) for b in range(NBIN)]
    cols.append(np.cumsum(0.5 * (gr_ + gs_) * np.sqrt(pos)))
    if sub is None:
        cols.append(np.zeros(len(ndz)))
    else:
        cols.append(np.cumsum(np.where(sub[1], ndz + sub[0][segid], 0.0)))
    return np.column_stack(cols)

def well_design(wd, F_raw, F_sm, SP, g_dir, min_dist=0.0):
    """LOO (or full-field for test wells, wi absent) design matrix + per-seg estimates."""
    wi = wd.get("wi", -1)
    Dr, dd = local_linear(F_raw, wi, wd["mid"], min_dist=min_dist)
    Ds, _ = local_linear(F_sm, wi, wd["mid"], min_dist=min_dist)
    sub = committee_inputs(wd, F_raw, SP, g_dir, min_dist=min_dist)
    G = build_columns(wd["ndz"], wd["segid"], wd["proj"], Dr * wd["proj"], Ds * wd["proj"], dd, sub)
    return G, Dr, Ds, dd

def fit_kappa(wells, F_raw, F_sm, SP, g_dir, regimes=KAPPA_REGIMES):
    A = np.zeros((2 * NBIN + 2, 2 * NBIN + 2))
    y = np.zeros(2 * NBIN + 2)
    for R in regimes:
        for wd in wells:
            G, _, _, _ = well_design(wd, F_raw, F_sm, SP, g_dir, min_dist=R)
            A += G.T @ G
            y += G.T @ wd["R0"]
    return np.linalg.lstsq(A, y, rcond=None)[0]

GRG = 0.5
L = 500
STRIDE = 125
TAU = 2.0
W_MSE = 0.5
W_LVL = 0.1
SH_A = 1.1
SH_B = 0.12
SH_LO = 0.3
CAP = 4.0
S0 = 0.10
EXTENT = 30.0

def affine_cal(gr_known, tw_at_known):
    """robust gain/offset mapping well GR -> typewell units, fit on the known section."""
    m = np.isfinite(gr_known) & np.isfinite(tw_at_known)
    if m.sum() < 30:
        return 1.0, 0.0
    x, y = gr_known[m], tw_at_known[m]
    for _ in range(2):
        A = np.polyfit(x, y, 1)
        r = y - np.polyval(A, x)
        keep = np.abs(r) < 2.5 * (np.std(r) + 1e-9)
        if keep.sum() < 20:
            break
        x, y = x[keep], y[keep]
    a, b = np.polyfit(x, y, 1)
    if not (0.2 < a < 5):
        return 1.0, float(np.median(y - x))
    return float(a), float(b)

def emissions(grid, tw, g_lat, relpath, n):
    """per column: corr and MSE profiles of the window's TVT-binned GR vs the typewell."""
    centers = list(range(L // 2, n - L // 2, STRIDE))
    if not centers:
        return None
    nz = len(grid)
    R = np.full((len(centers), nz), np.nan)
    M = np.full((len(centers), nz), np.nan)
    D = np.full((len(centers), nz), np.nan)
    for k, c0 in enumerate(centers):
        sl = slice(c0 - L // 2, c0 + L // 2)
        gw = g_lat[sl]
        fin = np.isfinite(gw)
        if fin.mean() < 0.5:
            continue
        pw = relpath[sl] - relpath[sl].mean()
        if pw.max() - pw.min() < 4:
            continue
        rb = np.arange(pw.min(), pw.max() + GRG, GRG)
        ri = np.clip(((pw - pw.min()) / GRG).astype(int), 0, len(rb) - 1)
        prof = np.full(len(rb), np.nan)
        for b in range(len(rb)):
            v = gw[(ri == b) & fin]
            if len(v) >= 3:
                prof[b] = np.mean(v)
        okp = np.isfinite(prof)
        maxoff = nz - len(rb)
        if okp.sum() < 7 or maxoff < 6:
            continue
        pv = prof[okp]
        pz = (pv - pv.mean()) / (pv.std() + 1e-9)
        base = np.arange(len(rb))
        for o in range(maxoff):
            tv = tw[base + o][okp]
            if np.isnan(tv).any():
                continue
            zc = int(round(o - pw.min() / GRG))
            if 0 <= zc < nz:
                R[k, zc] = np.mean(pz * (tv - tv.mean()) / (tv.std() + 1e-9))
                M[k, zc] = np.mean((pv - tv) ** 2)
                D[k, zc] = (pv.mean() - tv.mean()) ** 2
    return np.array(centers), R, M, D

def decode(grid, centers, LL, geop):
    nz = len(grid)
    nk = len(centers)
    gm = np.array([np.nanmean(geop[max(0, c - L // 2):c + L // 2]) for c in centers])

    def prop(p, mu, sig):
        p2 = np.interp(grid, grid + mu, p, left=0, right=0)
        rad = max(int(4 * sig / GRG), 1)
        k = np.exp(-0.5 * (np.arange(-rad, rad + 1) * GRG / sig) ** 2)
        p3 = np.convolve(p2, k / k.sum(), "same")
        s = p3.sum()
        return p3 / s if s > 0 else np.ones(nz) / nz

    alpha = np.zeros((nk, nz))
    p = np.exp(-0.5 * ((grid - gm[0]) / max(S0 * np.sqrt(max(centers[0], 1)), GRG)) ** 2)
    p /= p.sum()
    a = p * np.exp(LL[0] - LL[0].max())
    alpha[0] = a / max(a.sum(), 1e-300)
    for k in range(1, nk):
        pr = prop(alpha[k - 1], gm[k] - gm[k - 1], max(S0 * np.sqrt(centers[k] - centers[k - 1]), GRG / 2))
        a = pr * np.exp(LL[k] - LL[k].max())
        alpha[k] = a / max(a.sum(), 1e-300)
    B = np.zeros((nk, nz))
    B[-1] = np.ones(nz) / nz
    for k in range(nk - 2, -1, -1):
        b = B[k + 1] * np.exp(LL[k + 1] - LL[k + 1].max())
        B[k] = prop(b[::-1], -(gm[k + 1] - gm[k]), max(S0 * np.sqrt(centers[k + 1] - centers[k]), GRG / 2))[::-1]
        B[k] /= max(B[k].sum(), 1e-300)
    post = alpha * B
    post /= np.maximum(post.sum(1, keepdims=True), 1e-300)
    mu = post @ grid
    sd = np.sqrt(np.maximum((post @ grid ** 2) - mu ** 2, 0.0))
    return mu - gm, sd

def gr_correction(tw_df, tvt_known, gr_known, gr_lateral, geop, relpath, n):
    """per-step TVT correction delta(t) from the typewell decode; zeros on any degeneracy."""
    try:
        tws = tw_df.sort_values("TVT")
        tt = tws["TVT"].to_numpy(float)
        tg = tws["GR"].to_numpy(float)
        if len(tt) < 10 or not np.isfinite(tg).any():
            return np.zeros(n)
        lo, hi = np.nanmin(geop) - EXTENT, np.nanmax(geop) + EXTENT
        grid = np.arange(lo, hi + GRG, GRG)
        tw = np.interp(grid, tt, tg, left=np.nan, right=np.nan)
        twk = np.interp(np.asarray(tvt_known, float), tt, tg, left=np.nan, right=np.nan)
        a, b = affine_cal(np.asarray(gr_known, float), twk)
        g_lat = pd.Series(np.asarray(gr_lateral, float)).interpolate(limit=10).to_numpy() * a + b
        gk = np.asarray(gr_known, float) * a + b
        mk = np.isfinite(gk) & np.isfinite(twk)
        gs = float(np.clip(np.std(gk[mk] - twk[mk]), 5.0, 60.0)) if mk.sum() > 30 else 30.0
        em = emissions(grid, tw, g_lat, relpath, n)
        if em is None:
            return np.zeros(n)
        centers, R, M, D = em
        LL = np.where(np.isfinite(R), TAU * np.arctanh(np.clip(R, -0.95, 0.95)), 0.0)
        LL = LL + np.where(np.isfinite(M), -W_MSE * M / (2 * gs ** 2), 0.0)
        LL = LL + np.where(np.isfinite(D), -W_LVL * D / (2 * gs ** 2 / 8.0), 0.0)
        dl, sd = decode(grid, centers, LL, geop)
        dl = dl * np.clip(SH_A - SH_B * sd, SH_LO, 1.0)
        d = np.interp(np.arange(1, n + 1.0), np.r_[0.0, centers, n], np.r_[0.0, dl, dl[-1]])
        return np.clip(d, -CAP, CAP)
    except Exception:
        return np.zeros(n)

def project_u(pred, z_eval, deg=4, beta=0.75, iters=4):
    U = np.asarray(pred, float) + np.asarray(z_eval, float)
    x = np.linspace(-1, 1, len(U))
    w = np.ones(len(U))
    for _ in range(iters):
        cf = np.polyfit(x, U, deg, w=w)
        r = U - np.polyval(cf, x)
        sc = np.median(np.abs(r)) * 1.4826 + 1e-9
        w = 1.0 / (1.0 + (r / (2.5 * sc)) ** 2)
    return (1 - beta) * pred + beta * (np.polyval(cf, x) - z_eval)


# ======================= v7: neural committee (e2e2 + 1D stacker) =======================
COL2, WEVAL2, HIST2, NOFF2 = 16, 640, 48, 384
OFF2 = (np.arange(NOFF2) - NOFF2 // 2) * 0.5
W2 = HIST2 + WEVAL2
TSOFT = 8.0
WT_V6, WT_E2, WT_ST = 0.25, 0.5, 0.25

def _find_weights():
    import glob as g_
    hits = g_.glob("/kaggle/input/**/e2e2_fold0.pt", recursive=True)
    if not hits and os.environ.get("ROGII_WEIGHTS"):
        hits = g_.glob(os.path.join(os.environ["ROGII_WEIGHTS"], "e2e2_fold0.pt"))
    return os.path.dirname(hits[0]) if hits else None

def block_mean2(a, col=COL2):
    n = len(a)
    nc = (n + col - 1) // col
    out = np.full(nc, np.nan)
    for c in range(nc):
        v = a[c * col:(c + 1) * col]
        v = v[np.isfinite(v)]
        if len(v):
            out[c] = v.mean()
    return out

def decode_post(grid, centers, LL, geop):
    nz, nk = len(grid), len(centers)
    gm = np.array([np.nanmean(geop[max(0, c - L // 2):c + L // 2]) for c in centers])
    def prop(p, mu, sig):
        p2 = np.interp(grid, grid + mu, p, left=0, right=0)
        rad = max(int(4 * sig / GRG), 1)
        k = np.exp(-0.5 * (np.arange(-rad, rad + 1) * GRG / sig) ** 2)
        p3 = np.convolve(p2, k / k.sum(), "same")
        sm = p3.sum()
        return p3 / sm if sm > 0 else np.ones(nz) / nz
    alpha = np.zeros((nk, nz))
    p0 = np.exp(-0.5 * ((grid - gm[0]) / max(S0 * np.sqrt(max(centers[0], 1)), GRG)) ** 2)
    p0 /= p0.sum()
    a0 = p0 * np.exp(LL[0] - LL[0].max())
    alpha[0] = a0 / max(a0.sum(), 1e-300)
    for k in range(1, nk):
        pr = prop(alpha[k - 1], gm[k] - gm[k - 1], max(S0 * np.sqrt(centers[k] - centers[k - 1]), GRG / 2))
        a1 = pr * np.exp(LL[k] - LL[k].max())
        alpha[k] = a1 / max(a1.sum(), 1e-300)
    B = np.zeros((nk, nz))
    B[-1] = np.ones(nz) / nz
    for k in range(nk - 2, -1, -1):
        b1 = B[k + 1] * np.exp(LL[k + 1] - LL[k + 1].max())
        B[k] = prop(b1[::-1], -(gm[k + 1] - gm[k]), max(S0 * np.sqrt(centers[k + 1] - centers[k]), GRG / 2))[::-1]
        B[k] /= max(B[k].sum(), 1e-300)
    post = alpha * B
    post /= np.maximum(post.sum(1, keepdims=True), 1e-300)
    return post, gm

def _nets(torch, nn, wdir):
    def block2(ci, co):
        return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU(),
                             nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU())
    class UNet2(nn.Module):
        def __init__(self, cin=7, ch=(32, 64, 128, 256)):
            super().__init__()
            self.enc = nn.ModuleList()
            c = cin
            for co in ch:
                self.enc.append(block2(c, co))
                c = co
            self.pool = nn.MaxPool2d(2)
            self.up = nn.ModuleList()
            self.dec = nn.ModuleList()
            for i in range(len(ch) - 1, 0, -1):
                self.up.append(nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2))
                self.dec.append(block2(2 * ch[i - 1], ch[i - 1]))
            self.head = nn.Conv2d(ch[0], 1, 1)
        def forward(self, x):
            skips = []
            for i, e in enumerate(self.enc):
                x = e(x)
                if i < len(self.enc) - 1:
                    skips.append(x)
                    x = self.pool(x)
            for u, d, sk in zip(self.up, self.dec, reversed(skips)):
                x = u(x)
                x = d(torch.cat([x, sk[:, :, :x.shape[2], :x.shape[3]]], 1))
            return self.head(x)[:, 0]
    def block1(ci, co):
        return nn.Sequential(nn.Conv1d(ci, co, 5, padding=2), nn.GroupNorm(8, co), nn.SiLU(),
                             nn.Conv1d(co, co, 5, padding=2), nn.GroupNorm(8, co), nn.SiLU())
    class UNet1(nn.Module):
        def __init__(self, cin=12, ch=(32, 64, 128, 256)):
            super().__init__()
            self.enc = nn.ModuleList()
            c = cin
            for co in ch:
                self.enc.append(block1(c, co))
                c = co
            self.pool = nn.MaxPool1d(2)
            self.up = nn.ModuleList()
            self.dec = nn.ModuleList()
            for i in range(len(ch) - 1, 0, -1):
                self.up.append(nn.ConvTranspose1d(ch[i], ch[i - 1], 2, stride=2))
                self.dec.append(block1(2 * ch[i - 1], ch[i - 1]))
            self.head = nn.Conv1d(ch[0], 1, 1)
        def forward(self, x):
            skips = []
            for i, e in enumerate(self.enc):
                x = e(x)
                if i < len(self.enc) - 1:
                    skips.append(x)
                    x = self.pool(x)
            for u, d, sk in zip(self.up, self.dec, reversed(skips)):
                x = u(x)
                x = d(torch.cat([x, sk[:, :, :x.shape[2]]], 1))
            return self.head(x)[:, 0]
    import glob as g_
    e2 = []
    st = []
    for f in sorted(g_.glob(os.path.join(wdir, "e2e2*fold*.pt"))):
        n2 = UNet2()
        n2.load_state_dict(torch.load(f, map_location="cpu"))
        n2.eval()
        e2.append(n2)
    for f in range(5):
        n1 = UNet1()
        n1.load_state_dict(torch.load(os.path.join(wdir, f"stacker_fold{f}.pt"), map_location="cpu"))
        n1.eval()
        st.append(n1)
    print(f"e2e2 models loaded: {len(e2)}")
    return e2, st

def panel_test(ti_known, gr_known, gr_lat, fused, relinc, tw_df, ev):
    tws = tw_df.sort_values("TVT")
    tt, tg = tws["TVT"].to_numpy(float), tws["GR"].to_numpy(float)
    twm, twsd = np.nanmean(tg), np.nanstd(tg) + 1e-6
    twk = np.interp(ti_known, tt, tg, left=np.nan, right=np.nan)
    a, b = affine_cal(gr_known, twk)
    lat = pd.Series(gr_lat).interpolate(limit=10).to_numpy() * a + b
    kn = gr_known * a + b
    n = len(fused)
    cen_e = block_mean2(fused)
    lat_e = block_mean2(lat)
    slope_e = block_mean2(relinc) * 50.0
    ne = len(cen_e)
    hs = min(len(ti_known), HIST2 * COL2)
    cen_h = block_mean2(np.asarray(ti_known, float)[-hs:])
    lat_h = block_mean2(kn[-hs:])
    nh = len(cen_h)
    x = np.zeros((7, NOFF2, W2), np.float32)
    h0 = HIST2 - nh
    for hist, cen, latv, sl in [(True, cen_h, lat_h, np.zeros(nh)), (False, cen_e, lat_e, slope_e)]:
        base = h0 if hist else HIST2
        for c in range(len(cen)):
            w_ = base + c
            if w_ >= W2 or not np.isfinite(cen[c]):
                continue
            zq = cen[c] + OFF2
            x[0, :, w_] = np.nan_to_num((np.interp(zq, tt, tg, left=np.nan, right=np.nan) - twm) / twsd)
            x[1, :, w_] = 0.0 if not np.isfinite(latv[c]) else (latv[c] - twm) / twsd
            x[2, :, w_] = 1.0 if hist else 0.0
            x[3, :, w_] = 0.0 if hist else min(c / max(ne, 1), 1.0)
            x[4, :, w_] = 0.0 if hist or not np.isfinite(sl[c]) else np.clip(sl[c], -3, 3)
            if not hist and ev is not None:
                grid, centers, R, sd = ev
                k = int(np.argmin(np.abs(centers - (c + 0.5) * COL2)))
                zi = np.clip(((zq - grid[0]) / GRG).astype(int), 0, len(grid) - 1)
                x[5, :, w_] = np.nan_to_num(R[k][zi])
                x[6, :, w_] = min(sd[k] / 10.0, 3.0)
    return x, ne

def feats_test(ti_known, gr_known, gr_lat, geop, relinc, dd, segid, proj, tw_df, n):
    tws = tw_df.sort_values("TVT")
    tt, tg = tws["TVT"].to_numpy(float), tws["GR"].to_numpy(float)
    grid = np.arange(np.nanmin(geop) - EXTENT, np.nanmax(geop) + EXTENT + GRG, GRG)
    tw = np.interp(grid, tt, tg, left=np.nan, right=np.nan)
    twk = np.interp(ti_known, tt, tg, left=np.nan, right=np.nan)
    a, b = affine_cal(gr_known, twk)
    g_lat = pd.Series(gr_lat).interpolate(limit=10).to_numpy() * a + b
    gk = gr_known * a + b
    mk = np.isfinite(gk) & np.isfinite(twk)
    gs = float(np.clip(np.std(gk[mk] - twk[mk]), 5.0, 60.0)) if mk.sum() > 30 else 30.0
    relpath = np.cumsum(relinc)
    F = np.zeros((12, n), np.float32)
    em = emissions(grid, tw, g_lat, relpath, n)
    if em is not None:
        centers, R, M, D = em
        def sint(v):
            return np.interp(np.arange(1, n + 1.0), np.r_[0.0, centers, n], np.r_[v[0], v, v[-1]])
        for i, tau in enumerate((1.0, 2.0, 4.0)):
            LL = np.where(np.isfinite(R), tau * np.arctanh(np.clip(R, -0.95, 0.95)), 0.0)
            post, gm = decode_post(grid, centers, LL, geop)
            mu = post @ grid
            F[i] = sint(mu - gm)
            if tau == 2.0:
                sd = np.sqrt(np.maximum((post @ grid ** 2) - mu ** 2, 0.0))
                F[3] = sint(sd)
                ratio = np.zeros(len(centers))
                for k, row in enumerate(post):
                    r = np.convolve(row, np.ones(9) / 9, "same")
                    pk = np.where((r[1:-1] > r[:-2]) & (r[1:-1] >= r[2:]) & (r[1:-1] > r.max() * 0.05))[0] + 1
                    if len(pk) >= 2:
                        top = pk[np.argsort(r[pk])][::-1][:2]
                        ratio[k] = r[top[1]] / max(r[top[0]], 1e-12)
                F[4] = sint(ratio)
        cm = np.array([np.nanmax(r) if np.isfinite(r).any() else 0.0 for r in R])
        F[5] = sint(cm)
    F[6] = relinc * 50.0
    return F, gs, grid, tw

def v7_predict(nets, wd, geop, relpath_inc, dd, tw_df, fused, delta_sd_ev):
    import torch
    e2n, stn = nets
    n = wd["n"]
    x, ne = panel_test(wd["ti"][:wd["s"] + 1], wd["gr"][:wd["s"] + 1], wd["gr"][wd["s"] + 1:],
                       fused, relpath_inc, tw_df, delta_sd_ev)
    xt = torch.from_numpy(x[None]).float()
    ph, pw = (-NOFF2) % 8, (-W2) % 8
    xt = torch.nn.functional.pad(xt, (0, pw, 0, ph))
    with torch.no_grad():
        sdfs = [net(xt)[:, :NOFF2, :W2] for net in e2n]
        d_cols = 0
        for sdf in sdfs:
            w = torch.softmax(-(sdf * 40.0 / TSOFT) ** 2, dim=1)
            d_cols = d_cols + (w * torch.tensor(OFF2, dtype=torch.float32)[None, :, None]).sum(1)
        d_cols = (d_cols / len(sdfs))[0].numpy()[HIST2:HIST2 + ne]
    e2pred = fused + np.interp(np.arange(1, n + 1.0), (np.arange(ne) + 0.5) * COL2, d_cols)
    F, gs, grid, tw = feats_test(wd["ti"][:wd["s"] + 1], wd["gr"][:wd["s"] + 1],
                                 wd["gr"][wd["s"] + 1:], geop, relpath_inc, dd, wd["segid"],
                                 wd["proj"], tw_df, n)
    F[7] = wd["ndz"] * 50.0
    F[8] = np.arange(1, n + 1.0) / 1000.0
    F[9] = dd[wd["segid"]] / 1000.0
    F[10] = wd["proj"][wd["segid"]]
    F[11] = gs / 30.0
    F = np.nan_to_num(F)
    WIN, STR = 512, 256
    ssum = np.zeros(n)
    scnt = np.zeros(n)
    starts = list(range(0, max(n - WIN, 0) + 1, STR)) or [0]
    if starts[-1] + WIN < n:
        starts.append(max(n - WIN, 0))
    with torch.no_grad():
        for s0 in starts:
            xw = np.zeros((12, WIN), np.float32)
            Lw = min(s0 + WIN, n) - s0
            xw[:, :Lw] = F[:, s0:s0 + Lw]
            pr = 0
            for net in stn:
                pr = pr + net(torch.from_numpy(xw[None]).float())[0].numpy()
            ssum[s0:s0 + Lw] += (pr / len(stn))[:Lw]
            scnt[s0:s0 + Lw] += 1
    stpred = project_u(geop + ssum / np.maximum(scnt, 1), wd["z_eval"])
    return WT_V6 * fused + WT_E2 * e2pred + WT_ST * stpred, e2pred, stpred


# ======================= v8: lb71-style GBM meta-layer =======================
FEATNAMES = ["d_em3","d_st","d_pf","d_geo","dis_es","dis_ep","dis_sg","lk0","lkm5","lkp5",
             "lk0_e","lkm5_e","lkp5_e","frac","tkft","gs","grz"]

def pf_arm(wid, geop, tt, tg, glat_cal, gs, anchor):
    n = len(geop)
    ginc = np.diff(np.r_[anchor, geop])
    NS, NP = 16, 300
    rng = np.random.default_rng(1000 + int(wid[:6], 16) % 100000)
    pos = np.full((NS, NP), anchor) + rng.normal(0, 1.0, (NS, NP))
    rate = rng.normal(0, 0.01, (NS, NP))
    logw = np.zeros((NS, NP))
    llseed = np.zeros(NS)
    traj = np.empty((NS, n))
    gsc = max(gs, 10.0)
    for k in range(n):
        rate = 0.998 * rate + rng.normal(0, 0.004, (NS, NP))
        pos = pos + ginc[k] + rate
        g = glat_cal[k]
        if np.isfinite(g) and k % 4 == 0:
            twp = np.interp(pos, tt, tg, left=np.nan, right=np.nan)
            ll = np.where(np.isfinite(twp), -0.5 * ((g - twp) / gsc) ** 2, 0.0)
            logw += ll
            mx = logw.max(1, keepdims=True)
            w = np.exp(logw - mx)
            sw = w.sum(1, keepdims=True)
            llseed += (mx[:, 0] + np.log(sw[:, 0] / NP))
            logw -= (mx + np.log(sw))
            ess = sw[:, 0] ** 2 / (w ** 2).sum(1)
            for si in np.where(ess < NP / 2)[0]:
                ws = np.exp(logw[si] - logw[si].max())
                ws /= ws.sum()
                idx = np.clip(np.searchsorted(np.cumsum(ws), (rng.random() + np.arange(NP)) / NP), 0, NP - 1)
                pos[si] = pos[si][idx] + rng.normal(0, 0.05, NP)
                rate[si] = rate[si][idx]
                logw[si] = 0.0
        w = np.exp(logw - logw.max(1, keepdims=True))
        traj[:, k] = (w * pos).sum(1) / w.sum(1)
    sm = np.exp((llseed - llseed.max()) / 5.0)
    sm /= sm.sum()
    return (sm[:, None] * traj).sum(0)

def _gbms():
    import glob as g_
    import lightgbm as lgb
    fs = sorted(g_.glob("/kaggle/input/**/gbm_f*_s*.txt", recursive=True))
    if not fs and os.environ.get("ROGII_WEIGHTS"):
        fs = sorted(g_.glob(os.path.join(os.environ["ROGII_WEIGHTS"], "gbm_f*_s*.txt")))
    return [lgb.Booster(model_file=f) for f in fs]

def v8_features(wid, wd, geop, v6, em3, st, tt, tg, glat_cal, gs):
    n = wd["n"]
    pf = pf_arm(wid, geop, tt, tg, glat_cal, gs, wd["anchor"])
    gsm = pd.Series(glat_cal).rolling(101, center=True, min_periods=10).mean().to_numpy()
    def look(pred, off):
        return np.nan_to_num((gsm - np.interp(pred + off, tt, tg, left=np.nan, right=np.nan)) / gs, nan=0.0)
    t = np.arange(1, n + 1.0)
    F = {"d_em3": em3 - v6, "d_st": st - v6, "d_pf": np.clip(pf - v6, -30, 30), "d_geo": geop - v6,
         "dis_es": em3 - st, "dis_ep": np.clip(em3 - pf, -30, 30), "dis_sg": st - geop,
         "lk0": look(v6, 0), "lkm5": look(v6, -5), "lkp5": look(v6, 5),
         "lk0_e": look(em3, 0), "lkm5_e": look(em3, -5), "lkp5_e": look(em3, 5),
         "frac": t / n, "tkft": t / 1000.0, "gs": np.full(n, gs / 30.0),
         "grz": np.nan_to_num((gsm - np.nanmean(tg)) / (np.nanstd(tg) + 1e-6), nan=0.0)}
    return np.column_stack([F[k] for k in FEATNAMES]).astype(np.float32)

def main():
    global NETS, GBMS
    NETS = None
    GBMS = []
    try:
        import torch
        import torch.nn as nn
        wdir = _find_weights()
        if wdir:
            NETS = _nets(torch, nn, wdir)
            print(f"v7 weights loaded from {wdir}")
            try:
                if os.environ.get("ROGII_FDUMP"):
                    raise RuntimeError("feature-dump mode: gbm deferred to process B")
                GBMS = _gbms()
                print(f"gbm boosters loaded: {len(GBMS)}")
            except Exception as e:
                print(f"gbm unavailable ({e}) -> v7 committee")
        else:
            print("v7 weights not found -> v6 fallback")
    except Exception as e:
        print(f"torch unavailable ({e}) -> v6 fallback")
    path = DATA
    train = load_train(path, with_gr=True)
    F_raw, F_sm, SP, g_dir = build_fields(train)
    print(f"training wells: {len(train)}   fields: raw {len(F_raw)}, smoothed {len(F_sm)}, "
          f"surface {len(SP)} samples")

    kappa = fit_kappa(train, F_raw, F_sm, SP, g_dir)
    print("kappa raw   :", np.round(kappa[:NBIN], 3))
    print("kappa smooth:", np.round(kappa[NBIN:2 * NBIN], 3))
    print(f"kappa sqrt(pos): {kappa[2 * NBIN]:+.3f}   kappa committee: {kappa[2 * NBIN + 1]:+.3f}")

    preds = {}
    for wd in load_test(path, with_gr=True):
        G, Dr, Ds, dd = well_design(wd, F_raw, F_sm, SP, g_dir)
        geop = wd["anchor"] + G @ kappa
        chat = (Dr * wd["proj"])[wd["segid"]]
        relpath = np.cumsum(wd["ndz"] + chat)
        tw_df = pd.read_csv(os.path.join(path, "test", f"{wd['wid']}__typewell.csv"))
        delta = gr_correction(tw_df, wd["ti"][:wd["s"] + 1], wd["gr"][:wd["s"] + 1],
                                 wd["gr"][wd["s"] + 1:], geop, relpath, wd["n"])
        fused = project_u(geop + delta, wd["z_eval"])
        pred = fused
        if NETS is not None:
            try:
                tws_ = tw_df.sort_values("TVT")
                tt_, tg_ = tws_["TVT"].to_numpy(float), tws_["GR"].to_numpy(float)
                grid_ = np.arange(np.nanmin(geop) - EXTENT, np.nanmax(geop) + EXTENT + 0.5, 0.5)
                tw_ = np.interp(grid_, tt_, tg_, left=np.nan, right=np.nan)
                twk_ = np.interp(wd["ti"][:wd["s"] + 1], tt_, tg_, left=np.nan, right=np.nan)
                a_, b_ = affine_cal(wd["gr"][:wd["s"] + 1], twk_)
                gl_ = pd.Series(wd["gr"][wd["s"] + 1:]).interpolate(limit=10).to_numpy() * a_ + b_
                gk_ = wd["gr"][:wd["s"] + 1] * a_ + b_
                mk_ = np.isfinite(gk_) & np.isfinite(twk_)
                gs_ = float(np.clip(np.std(gk_[mk_] - twk_[mk_]), 5.0, 60.0)) if mk_.sum() > 30 else 30.0
                em_ = emissions(grid_, tw_, gl_, relpath, wd["n"])
                ev = None
                if em_ is not None:
                    c_, R_, M_, D_ = em_
                    LL_ = np.where(np.isfinite(R_), TAU * np.arctanh(np.clip(R_, -0.95, 0.95)), 0.0)
                    LL_ = LL_ + np.where(np.isfinite(M_), -W_MSE * M_ / (2 * gs_ ** 2), 0.0)
                    LL_ = LL_ + np.where(np.isfinite(D_), -W_LVL * D_ / (2 * gs_ ** 2 / 8.0), 0.0)
                    dl_, sd_ = decode(grid_, c_, LL_, geop)
                    ev = (grid_, c_, R_, sd_)
                pred, e2pred_, stpred_ = v7_predict(NETS, wd, geop, chat + wd["ndz"], dd, tw_df, fused, ev)
                print(f"  v7 committee ok {wd['wid']}")
                if GBMS or os.environ.get("ROGII_FDUMP"):
                    F_ = v8_features(wd["wid"], wd, geop, fused, e2pred_, stpred_, tt_, tg_, gl_, gs_)
                    if os.environ.get("ROGII_FDUMP"):
                        np.savez(os.path.join(os.environ["ROGII_FDUMP"], f"fd_{wd['wid']}.npz"),
                                 F=F_, fused=fused, z=wd["z_eval"], s=wd["s"])
                        print(f"  v8 features dumped {wd['wid']}")
                    if GBMS:
                        resid_ = np.mean([bst.predict(F_) for bst in GBMS], axis=0)
                        pred = project_u(fused + resid_, wd["z_eval"])
                        print(f"  v8 gbm ok {wd['wid']} |resid| med {np.median(np.abs(resid_)):.2f}")
            except Exception as e:
                import traceback
                print(f"  v7 fallback to v6 for {wd['wid']}: {e}")
                print("   " + " | ".join(traceback.format_exc().splitlines()[-4:-1]))
        preds[wd["wid"]] = dict(s=wd["s"], tvt=pred)
        print(f"  GR fusion {wd['wid']}: |delta| med {np.median(np.abs(delta)):.2f} max {np.abs(delta).max():.2f} ft")
        gated = int((np.abs(wd["proj"]) < GATE).sum())
        print(f"{wd['wid']}: rows {wd['s'] + 1}..{wd['s'] + wd['n']}  anchor {wd['anchor']:.1f}  "
              f"gate fires {gated}/16  donor dist [{dd.min():.0f}..{dd.max():.0f}] ft  "
              f"end-anchor {(G @ kappa)[-1]:+.1f} ft")

    sub_df = pd.read_csv(os.path.join(path, "sample_submission.csv"))
    parts = sub_df["id"].str.rsplit("_", n=1)
    wids = parts.str[0].to_numpy()
    ris = parts.str[1].astype(int).to_numpy()
    out = np.empty(len(sub_df))
    for wid, p in preds.items():
        m = wids == wid
        out[m] = p["tvt"][ris[m] - (p["s"] + 1)]
    assert np.isfinite(out).all() and set(wids) == set(preds)
    sub_df["tvt"] = out
    sub_df.to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({len(sub_df)} rows)")

if __name__ == "__main__":
    main()
