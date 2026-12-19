# E23: our own candidate curves on the 32 development wells (b12, outside the public valdump sample, inside split_v1 DEV / CONFIRM / SEL).
# E7 map + E15 map and embedding (networks trained on b01-b11 only), then CR, CRR, CRE and FIN exactly as in E22, with the E22 filter models
# (trained on our 90 validation wells, which do not contain any of these 32). Two control wells from the 90 check the maps against the stored ones.
import os, sys, json, time, pickle, copy, traceback, subprocess
os.environ.setdefault("NUMBA_CACHE_DIR", "/kaggle/temp/numba")
import numpy as np, pandas as pd, cv2
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; ROOT, OUT = "/kaggle/input", "/kaggle/working"; T0 = time.time(); sys.path.insert(0, OUT); LIM = int(os.environ.get("E23_LIMIT", 0)) or None; CONTROL = os.environ.get("E23_CONTROL", "fd72976d f0dcd3eb").split()
IDX = {}
for d, _, fs in os.walk(ROOT):
    for f in fs: IDX.setdefault(f, []).append(os.path.join(d, f))
def path(f, part=""): q = [p for p in IDX.get(f, []) if part + "/" in p.replace(os.sep, "/") or (not part) or part == "train_images" and part in p]; assert len(q) == 1, (f, part, len(q)); return q[0]
DEV32 = pd.read_csv(f"{OUT}/" + os.environ.get("E23_WELLS", "dev32.csv"), dtype={"id": str}).sort_values("H"); IDS = list(DEV32.id)[:LIM]; TIF = {w: path(w + ".tif", "train_images") for w in IDS + CONTROL}; STAGE = os.environ.get("E23_STAGE", "maps")
if STAGE == "maps":
    try: import segmentation_models_pytorch as smp
    except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch", "timm"], check=True); import segmentation_models_pytorch as smp
    import torch, torch.nn as nn
    DEV = [f"cuda:{g}" for g in range(torch.cuda.device_count())] or ["cpu"]; AMP = torch.float16; TILE, OVERLAP = 1024, 32; print("device", DEV, [torch.cuda.get_device_name(g) for g in range(torch.cuda.device_count())], flush=True)
    def robust_norm(x):                                                # E7 [S7], unchanged
        f = x.float().flatten(2); med = f.median(dim=2, keepdim=True).values; mad = (f - med).abs().median(dim=2, keepdim=True).values
        return (0.5 + ((f - med) / (1.4826 * mad).clamp_min(0.1)).clamp(-10, 10) / 20).view_as(x)
    class SegNet(nn.Module):                                           # E7 / E15 network; weights come from unet.pt, so no pretrained download
        def __init__(s, ch):
            super().__init__(); s.m = smp.Unet("tu-tf_efficientnetv2_s", encoder_weights=None, in_channels=3, classes=ch)
            s.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); s.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        def forward(s, x): return s.m(((robust_norm(x) - s.mean) / s.std).contiguous())
    def net(part, ch):
        sd = torch.load(path("unet.pt", part), map_location="cpu", weights_only=False); sd = sd["model"] if "model" in sd else sd; n = SegNet(ch); n.load_state_dict(sd); n.eval(); return [copy.deepcopy(n).to(d) for d in DEV]
    @torch.no_grad()
    def predict(image, m, d, emb):                                     # E15 predict(), unchanged maths (flip TTA for the map, un-flipped embedding)
        H, W, _ = image.shape; out = np.zeros((H, W), np.uint8); side = TILE + 2 * OVERLAP; EY, EX, EE = [], [], []; tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]
        for b in range(0, len(tiles), 4):
            sel = tiles[b:b + 4]; batch = np.full((len(sel), side, side, 3), 255, np.uint8); origin = []
            for j, (y, x) in enumerate(sel):
                y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP); crop = image[y0:min(H, y + TILE + OVERLAP), x0:min(W, x + TILE + OVERLAP)]; batch[j, :crop.shape[0], :crop.shape[1]] = crop; origin.append((y - y0, x - x0))
            t = torch.from_numpy(batch).to(d).permute(0, 3, 1, 2).float() / 255
            with torch.autocast("cuda", dtype=AMP, enabled=d != "cpu"):
                t = t.contiguous(); o1 = m(t).float(); o2 = m(t.flip(3)).float(); p = ((torch.sigmoid(o1[:, :1]) + torch.sigmoid(o2[:, :1]).flip(3)) / 2 * 255).round().byte().cpu().numpy()[:, 0]; em = o1[:, 1:].half().cpu().numpy() if emb else None
            for j, (y, x) in enumerate(sel):
                hh, ww = min(TILE, H - y), min(TILE, W - x); oy, ox = origin[j]; q = p[j, oy:oy + hh, ox:ox + ww]; out[y:y + hh, x:x + ww] = q
                if emb: ty, tx = np.nonzero(q >= 77); EY.append(ty + y); EX.append(tx + x); EE.append(em[j][:, oy + ty, ox + tx].T)
        return (out, np.concatenate(EY).astype(np.int32), np.concatenate(EX).astype(np.int32), np.concatenate(EE)) if emb else out
    from skimage.morphology import skeletonize
    def skel_emb(prob, y, x, e):                                       # E15 save_emb(): skeleton pixels of prob >= 0.4, int8 = 16 x embedding
        sk = skeletonize(prob >= 102); k = sk[y, x]; return dict(y=y[k], x=x[k], e=np.clip(np.rint(e[k].astype(np.float32) * 16), -127, 127).astype(np.int8))
    def net11():                                                       # E11 infer notebook cell 9: donor network, best.pth, logit of its sigmoid output
        import shutil; shutil.copytree(os.path.dirname(os.path.dirname(path("stage2_net.py", "e11-infer"))), "/tmp/donor11", dirs_exist_ok=True); sys.path.insert(0, "/tmp/donor11"); from configs.stage2 import Stage2ConvNeXtV2Config_4352x1696; from models.stage2_net import Stage2ConvNeXtV2
        cfg = Stage2ConvNeXtV2Config_4352x1696(); cfg.num_output_channels = 1; cfg.pretrained = False; n = Stage2ConvNeXtV2(cfg); n.load_state_dict(torch.load(path("best.pth", "e11-train/checkpoints"), map_location="cpu", weights_only=False)["state_dict"], strict=True)
        class Wrap(nn.Module):
            def __init__(s, m): super().__init__(); s.m = m; s.m.output_type = ["infer"]
            def forward(s, x): return torch.logit(s.m({"image": x * 255})["pixel"].float(), eps=1e-6)
        return [copy.deepcopy(Wrap(n)).to(d_).eval() for d_ in DEV]
    for k in ("e7", "e15", "e11"): os.makedirs(f"{OUT}/maps/{k}", exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    L = []
    for nm, part, ch, emb in [q for q in (("e11", "e11-infer", 1, False), ("e7", "e7-full", 1, False), ("e15", "e12-full", 9, True)) if q[0] in os.environ.get("E23_NETS", "e11,e7,e15").split(",")]:
        nets = net(part, ch) if nm != "e11" else net11()
        def one(a):
            i, w = a; t = time.time(); im = np.asarray(Image.open(TIF[w]).convert("RGB")); t1 = time.time(); r = predict(im, nets[i % len(DEV)], DEV[i % len(DEV)], emb); t2 = time.time()
            np.savez_compressed(f"{OUT}/maps/{nm}/{w}.npz", **(dict(prob=r) if not emb else dict(prob=r[0], **skel_emb(*r)))); o = dict(net=nm, id=w, H=im.shape[0], W=im.shape[1], read_s=round(t1 - t, 2), net_s=round(t2 - t1, 2), device=DEV[i % len(DEV)], same=-1.0, maxdiff=-1)
            if w in CONTROL:
                z = np.load(path(w + ".npz", f"{part}/val_prob" + ("_best" if nm == "e11" else ""))); q = z["prob"]; y0, x0 = (int(v) for v in z["offset"]) if "offset" in z.files else (0, 0); a_ = (r if not emb else r[0])[y0:y0 + q.shape[0], x0:x0 + q.shape[1]]; dd = np.abs(a_.astype(int) - q.astype(int)); o.update(same=float((dd == 0).mean()), maxdiff=int(dd.max()))
            return o
        jobs = list(enumerate(CONTROL + IDS)); ex = [ThreadPoolExecutor(1) for _ in DEV]; fu = [ex[i % len(DEV)].submit(one, (i, w)) for i, w in jobs]
        for f in fu: o = f.result(); L.append(o); print(o, f"| {(time.time() - T0) / 60:.1f} min", flush=True)
        del nets; torch.cuda.empty_cache() if DEV[0] != "cpu" else None
    T = pd.DataFrame(L); T.to_csv(f"{OUT}/maps_timing.csv", index=False); g = T.groupby("net"); print(pd.DataFrame(dict(wells=g.size(), net_s=g.net_s.sum(), s_per_10k_rows=g.net_s.sum() / g.H.sum() * 1e4)).round(2).to_string()); print("control wells:\n", T[T.same >= 0][["net", "id", "same", "maxdiff"]].to_string(index=False), flush=True)
    print(f"maps done, total {(time.time() - T0) / 60:.1f} min", flush=True)
    if not os.environ.get("E23_MAPS_ONLY"): subprocess.run([sys.executable, "-u", os.path.abspath(__file__)], env=dict(os.environ, E23_STAGE="curves", OMP_NUM_THREADS="1"), check=True)
else:
    MD = f"{OUT}/maps" if os.path.isdir(f"{OUT}/maps/e7") else os.path.dirname(os.path.dirname(path(IDS[0] + ".npz", "maps/e7")))   # maps made here, or by the GPU kernel
    import colour_rows, curve_feats, e5_decoder as E5, lightgbm as lgb, multiprocessing as mp
    CR_THR = int(round(0.4 * 255)); CR_KW = dict(merge_px=10, merge_px_far=5); EMB_KW = dict(emb_w=40, emb_veto=1.0, emb_r=2); FINAL = dict(MIN_TRACK=1200, ACCEPT=12.0, DX_BASE=90.0)      # as in E22
    E5.curves_from_prob(np.zeros((50, 50), np.uint8) + 200, np.zeros((50, 50, 3), np.uint8)); BF = {k: path(f"filter_B_{k}.txt") for k in ("CR", "CRR", "CRE")}; os.makedirs(f"{OUT}/ours", exist_ok=True); _B = {}
    from scipy.spatial import cKDTree
    WIN = 1600; MODE_C = {"RGB": 0, "RGBA": 0, "P": 1, "1": 2, "L": 3}; FCOLS = ["pos", "H", "W", "mode_c", "n_FIN", "n_CRB", "pts_FIN", "pts_CRB", "rows_FIN", "rows_CRB", "p_FIN", "p_CRB", "p10_FIN", "p10_CRB", "pb_mean", "pb_min", "agree_FIN", "agree_CRB", "dn", "drows"]
    def dense(c, step=4.0):                                              # e10_sel_src.py, unchanged
        out = []
        for a, b in zip(c[:-1], c[1:]):
            if a is None or b is None: continue
            n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // step))
            t = np.arange(n)[:, None] / n; out.append(np.array(a) + t * (np.array(b) - np.array(a)))
        pts = [q for q in c if q is not None][-1:]
        return np.concatenate(out + [np.array(pts, float)]) if out else np.array(pts, float).reshape(-1, 2)

    def win_feats(SRC, pk, pm3, H, W, mode):                             # e10_seltest_src.py, unchanged
        D = {k: [dense(c) for c in v] for k, v in SRC.items()}; rows = []
        for ya in np.arange(0, H, WIN, dtype=float):
            f = dict(ya=ya, pos=ya / H, H=H, W=W, mode_c=MODE_C.get(mode, 4)); pts = {}
            for k in ("FIN", "CRB"):
                sel = [d[(d[:, 1] >= ya) & (d[:, 1] < ya + WIN)] for d in D[k]]
                keep = [i for i, s in enumerate(sel) if len(s) >= 2]
                P = np.concatenate([sel[i] for i in keep]) if keep else np.zeros((0, 2)); pts[k] = P
                f[f"n_{k}"] = len(keep); f[f"pts_{k}"] = len(P); f[f"rows_{k}"] = sum(np.ptp(sel[i][:, 1]) for i in keep) / WIN
                if len(P):
                    xi = np.clip(np.rint(P[:, 0]).astype(int), 0, W - 1); yi = np.clip(np.rint(P[:, 1]).astype(int), 0, H - 1)
                    v = pm3[yi, xi] / 255.0; f[f"p_{k}"] = v.mean(); f[f"p10_{k}"] = np.percentile(v, 10)
                else: f[f"p_{k}"] = f[f"p10_{k}"] = np.nan
                if k == "CRB":
                    pb = [pk[i] for i in keep]; f["pb_mean"] = np.mean(pb) if pb else np.nan; f["pb_min"] = np.min(pb) if pb else np.nan
            for a, b in (("FIN", "CRB"), ("CRB", "FIN")):
                if len(pts[a]) and len(pts[b]):
                    dd, _ = cKDTree(pts[b]).query(pts[a], distance_upper_bound=4.0); f[f"agree_{a}"] = float(np.isfinite(dd).mean())
                else: f[f"agree_{a}"] = np.nan
            f["dn"] = f["n_FIN"] - f["n_CRB"]; f["drows"] = f["rows_FIN"] - f["rows_CRB"]; rows.append(f)
        return pd.DataFrame(rows)
    def job(w):
        t = time.time()
        try:
            if not _B: _B.update({"S" + k: lgb.Booster(model_file=path(f"selector_{k}.txt", "e22-test-k1")) for k in ("CR", "CRR", "CRE")}); _B["SMIX"] = lgb.Booster(model_file=f"{OUT}/selector_MIX.txt")
            if "CR" not in _B: _B.update({k: lgb.Booster(model_file=f) for k, f in BF.items()})
            prob = np.load(f"{MD}/e7/{w}.npz")["prob"]; rgb = np.asarray(Image.open(TIF[w]).convert("RGB")); m = prob >= CR_THR; has15, has11 = os.path.exists(f"{MD}/e15/{w}.npz"), os.path.exists(f"{MD}/e11/{w}.npz")   # E23-trn: E7 only
            S = dict(CR=colour_rows.colour_row_curves(m, rgb, **CR_KW), CRR=colour_rows.colour_row_curves(m, rgb, extra=colour_rows.ridge(prob, CR_THR), **CR_KW))
            if has15: z = np.load(f"{MD}/e15/{w}.npz"); S["CRE"] = colour_rows.colour_row_curves(m, rgb, emb=(z["y"], z["x"], z["e"].astype(np.float32) / 16), **CR_KW, **EMB_KW)
            P = {k: (_B[k].predict(curve_feats.feats(c, prob, rgb)) if c else np.zeros(0)) for k, c in S.items()}; S["FIN"] = E5.curves_from_prob(prob, rgb, **FINAL); P["FIN"] = np.ones(len(S["FIN"]))
            if has11: p11 = np.load(f"{MD}/e11/{w}.npz")["prob"]; S["FIN11"] = E5.curves_from_prob(p11, rgb, **FINAL); P["FIN11"] = np.ones(len(S["FIN11"]))
            H, W = prob.shape; mode = Image.open(TIF[w]).mode; K7 = np.ones((7, 7), np.uint8); sel = {}
            for nm, fin, k, pm in [q for q in (("CR", "FIN", "CR", prob), ("CRR", "FIN", "CRR", prob), ("CRE", "FIN", "CRE", None), ("MIX", "FIN11", "CR", None)) if q[2] in S and q[1] in S]:
                pm = pm if pm is not None else (prob if nm == "CRE" else p11)   # predicted S_FIN - S_source per window, as in E22 / E14 mix
                kp = [c for c, q in zip(S[k], P[k]) if q >= 0.15]; pk = P[k][P[k] >= 0.15]; sel[nm] = _B["S" + nm].predict(win_feats(dict(FIN=S[fin], CRB=kp), pk, cv2.dilate(pm, K7), H, W, mode)[FCOLS].values.astype(float)).astype(np.float32)
            pickle.dump(dict(id=w, H=H, W=W, mode=mode, curves=S, p=P, sel=sel), open(f"{OUT}/ours/{w}.pkl", "wb"), protocol=4); return dict(id=w, sec=round(time.time() - t, 1), err="", **{k: len(v) for k, v in S.items()}, **{k + "_kept": int((P[k] >= 0.15).sum()) for k in S})
        except Exception: return dict(id=w, sec=round(time.time() - t, 1), err=traceback.format_exc()[-700:])
    with mp.get_context("fork").Pool(4, maxtasksperchild=4) as Q: R = list(Q.imap_unordered(job, sorted(IDS + CONTROL, key=lambda w: -os.path.getsize(TIF[w]))))
    pd.DataFrame(R).to_csv(f"{OUT}/ours_log.csv", index=False); print(pd.DataFrame(R).drop(columns="err").to_string()); print("failed", sum(bool(r["err"]) for r in R), [r for r in R if r["err"]][:1], f"| total {(time.time() - T0) / 60:.1f} min")
