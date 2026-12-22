# E23 Phase 5: image-conditioned edit ranker.
# E23_STAGE=prep  (CPU): wells -> img/<id>.pkl.gz (5 base channels per window, member polylines, moves, table features, labels if labelled)
# E23_STAGE=train (GPU): 2 well folds on 2 T4s; model r trains on fold r, predicts the other fold (OOF), dev32 and any test wells present
# E23_STAGE=infer (GPU): saved models -> test predictions
# E23_STAGE=apply (CPU): test predictions + policy -> deltas/<id>.json (applied to the baseline file outside Kaggle)
import os, sys, json, csv, time, pickle, gzip, traceback, glob
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np, pandas as pd
ROOT, OUT, T0 = os.environ.get("E23_IN", "/kaggle/input"), os.environ.get("E23_OUT", "/kaggle/working"), time.time(); sys.path.insert(0, OUT); STAGE = os.environ.get("E23_STAGE", "prep")
IDX, IMG = {}, {}
for d, sub, fs in os.walk(ROOT):
    b = os.path.basename(d)
    if b.startswith(("train_images", "test_images")): IMG.update({f[:-4]: os.path.join(d, f) for f in fs if f.endswith(".tif")}); sub[:] = []; continue
    sub[:] = [s for s in sub if not s.startswith(("train_masks",))]
    for f in fs: IDX.setdefault(f, []).append(os.path.join(d, f))
def find(f, part):
    q = [p for p in IDX.get(f, []) if part in p.replace(os.sep, "/")]; assert len(q) <= 1, (f, part, q); return q[0] if q else None
def log(*a): print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)
SMOKE = os.environ.get("E23_SMOKE") == "1"

if STAGE in ("prep", "apply"):
    import cv2, zipfile, io, multiprocessing as mp
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    sys.path.insert(0, os.path.dirname(IDX["metric.py"][0])); import metric, e23_eval as E, e23_editor as ED, e23_img as IM
    TEST = os.environ.get("E23_TEST") == "1"; k, n = map(int, os.environ.get("E23_SHARD", "0/1").split("/")); csv.field_size_limit(2**31 - 1)
    if TEST: ids = sorted(f[:-4] for f in IDX if f.endswith(".pkl") and find(f, "/ours/"))
    else: ids = list(pd.read_csv(f"{OUT}/" + os.environ["E23_WELLS"], dtype={"id": str}).id)
    ids = ids[k::n][: int(os.environ.get("E23_LIMIT", 10**9))]; GT, FINAL = {}, {}
    if TEST:
        with zipfile.ZipFile(find("submission.csv.zip", "e23-pub8545")) as z, z.open("submission.csv") as b, io.TextIOWrapper(b, encoding="utf-8", newline="") as t:
            for r in csv.DictReader(t):
                if r["id"] in set(ids): FINAL[r["id"]] = r["curves"]
    else:
        with open(IDX["train_curves_b12.csv"][0], newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["id"] in set(ids): GT[r["id"]] = r
    def load_map(w):
        if not TEST: return np.load(find(w + ".npz", "/maps/e7/"))["prob"]
        z = np.load(find(w + ".npz", "e7-full/test_prob")); p = z["prob"]
        if "shape" in z.files and p.shape != tuple(int(a) for a in z["shape"]):
            x0, y0 = (int(a) for a in z["offset"]); h, w_ = (int(a) for a in z["shape"]); f = np.zeros((h, w_), np.uint8); f[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; p = f
        return p
    def inputs(w):
        d = pickle.load(open(find(w + ".pkl", "/ours/"), "rb")); ours = {q: (d["curves"][q], np.asarray(d["p"][q])) for q in d["curves"]}; prob = load_map(w); ymap = cv2.dilate(prob, np.ones((3, 3), np.uint8))
        if TEST:
            B = dict(np.load(find(w + ".npz", "/bank/"), allow_pickle=False)); a = np.r_[0, np.cumsum(B["n"])]; cap = {f"{i}_grid": B["grid"][a[i]:a[i + 1]] for i in range(len(B["tops"]))}; sets = B; final = json.loads(FINAL[w])
        else:
            cap, sets, final = dict(np.load(find(w + ".npz", "/cap/"), allow_pickle=False)), dict(np.load(find(w + "_sets.npz", "/final/"), allow_pickle=False)), json.load(open(find(w + ".json", "/final/")))
        return d, ours, prob, ymap, cap, sets, final
    def table(w, d, ours, ymap, cap, sets, final):
        W_ = ED.NoLabels(metric, d["H"]) if TEST else E.Well(metric, json.loads(GT[w]["curves"]), json.loads(GT[w]["zone"]))
        return ED.windows(metric, W_, W_.win, final, cap, sets, ours, ymap, d["mode"], refs=True)

if STAGE == "prep":
    os.makedirs(f"{OUT}/img", exist_ok=True)
    def job(w):
        t = time.time()
        try:
            d, ours, prob, ymap, cap, sets, final = inputs(w); T = table(w, d, ours, ymap, cap, sets, final); OF = ED.filter_ours(ours)
            with Image.open(IMG[w]) as im: rgb = np.asarray(im.convert("RGB"))
            assert rgb.shape[:2] == prob.shape, (rgb.shape, prob.shape)
            win = [IM.prep_window(x, rgb, prob, final, OF, prob.shape[1], not TEST) for x in T]; del rgb
            with gzip.open(f"{OUT}/img/{w}.pkl.gz", "wb", 1) as f: pickle.dump(dict(id=w, mode=d["mode"], H=d["H"], W=prob.shape[1], win=win), f, protocol=4)
            return dict(id=w, windows=len(win), moves=sum(len(x["t"]) for x in win), sec=round(time.time() - t, 1), err="")
        except Exception: return dict(id=w, err=traceback.format_exc()[-800:])
    with mp.get_context("fork").Pool(int(os.environ.get("E23_PROCS", 4)), maxtasksperchild=2) as P: R = list(P.imap_unordered(job, ids))
    R = pd.DataFrame(R); R.to_csv(f"{OUT}/prep_log.csv", index=False); bad = R[R.err != ""]; print(R.drop(columns="err").describe().round(1).to_string()); log("wells", len(R), "failed", len(bad), bad.err.head(2).tolist())

if STAGE in ("train", "infer"):
    import torch, torch.nn as nn, torch.nn.functional as F, multiprocessing as mp
    import e23_img as IM, e23_editor as ED
    CMAP = ED.COLS.index("c_map"); HR, WR = IM.HR, IM.WR; NGPU = int(os.environ.get("E23_NGPU", 2))   # set by the builder; CUDA is not touched before the fork
    def files(tag): return sorted(p for q in IDX.values() for p in q if "/img/" in p.replace(os.sep, "/") and p.endswith(".pkl.gz") and tag in p)
    def load1(f):
        """one prep file; member polylines -> rasterised pixels (y, x) on the 512 x 384 grid (the edit masks are drawn on the GPU from these)"""
        w = pickle.load(gzip.open(f)); cv = np.zeros((HR, WR), np.uint8)
        for x in w["win"]:
            x["Xt"] = IM.tab(x["X"]); P = []
            for q in x["polys"]:
                cv[:] = 0; IM.draw(cv, q, 1); yy, xx = np.nonzero(cv); P.append(np.stack([yy, xx], 1).astype(np.int16))
            x["pts"] = P; del x["polys"]
        return w
    def load(tag): return [load1(f) for f in files(tag)]
    class Net(nn.Module):
        def __init__(s, nx):
            super().__init__(); import torchvision
            try:
                assert os.environ.get("E23_NOPRE") != "1", "pretrained weights switched off"; m = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1); s.pre = True
            except Exception as e: print("no pretrained weights:", type(e).__name__, flush=True); m = torchvision.models.efficientnet_b0(weights=None); s.pre = False
            c = m.features[0][0]; n = nn.Conv2d(8, c.out_channels, c.kernel_size, c.stride, c.padding, bias=False)
            with torch.no_grad(): n.weight[:, :3] = c.weight; n.weight[:, 3:] = c.weight.mean(1, keepdim=True).repeat(1, 5, 1, 1) * 0.5
            m.features[0][0] = n; s.cnn = m.features
            s.tab = nn.Sequential(nn.Linear(nx, 128), nn.ReLU(), nn.Dropout(0.2)); s.head = nn.Sequential(nn.Linear(1280 + 128 + 3, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 2))
        def forward(s, x, xt, t):
            f = s.cnn(x).mean((2, 3)); o = s.head(torch.cat([f.float(), s.tab(xt), F.one_hot(t.long(), 3).float()], 1)); return o[:, 0], o[:, 1]
    def to_gpu(wins, dev):
        out = torch.empty((len(wins), 5, HR, WR), dtype=torch.uint8, device=dev)
        for a in range(0, len(wins), 64): out[a:a + 64] = torch.from_numpy(np.stack([x["img"] for x in wins[a:a + 64]])).to(dev)
        return out
    def points(pairs):
        """pairs [(window dict, move index)] -> removed / added pixels as (b, y, x) long tensors"""
        R, A = [], []
        for b, (x, j) in enumerate(pairs):
            t = int(x["t"][j]); bi, ci = (int(v) for v in x["bc"][j])
            if t in (0, 2) and bi >= 0: p = x["pts"][bi]; R.append(np.c_[np.full(len(p), b), p])
            if t in (1, 2) and ci >= 0: p = x["pts"][ci]; A.append(np.c_[np.full(len(p), b), p])
        cat = lambda L: torch.from_numpy(np.concatenate(L).astype(np.int64)) if L else torch.zeros((0, 3), dtype=torch.int64)
        return cat(R), cat(A)
    def build(imgs, slots, rem, add, dev):
        """GPU: base channels of the chosen windows + removed / added masks (3 px) + changed region (11 px) -> B x 8 x H x W"""
        dt = torch.float16 if dev.type == "cuda" else torch.float32; B = len(slots); base = imgs[slots].to(dt) / 255
        mu = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=dt).view(1, 3, 1, 1); sd = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=dt).view(1, 3, 1, 1)
        e = torch.zeros(B, 2, HR, WR, device=dev, dtype=dt); rem, add = rem.to(dev), add.to(dev)
        if len(rem): e[rem[:, 0], 0, rem[:, 1], rem[:, 2]] = 1
        if len(add): e[add[:, 0], 1, add[:, 1], add[:, 2]] = 1
        ch = F.max_pool2d(e.amax(1, keepdim=True), 11, 1, 5); e = F.max_pool2d(e, 3, 1, 1)
        return torch.cat([(base[:, :3] - mu) / sd, base[:, 3:], e, ch], 1).contiguous(memory_format=torch.channels_last)
    def pick(x, rng, m):
        y = x["y"]; pos = rng.permutation(np.flatnonzero(y > 1e-9))[:6]; neg = np.flatnonzero((y < -1e-9) & (x["t"] > 0))
        hard = neg[np.argsort(-np.nan_to_num(x["X"][neg, CMAP], nan=-1))][:4]; sel = list(dict.fromkeys(list(pos) + list(hard)))
        for j in rng.permutation(len(y)):
            if len(sel) >= m: break
            if j not in sel: sel.append(j)
        return sel[:m]
    def predict(net, dev, wells, types=(0, 1, 2), bs=256):
        """-> {well id: n x 2 (gain, harm probability)} in table order; moves of other types get gain -1e9, harm 1"""
        net.eval(); R, n, t = {}, 0, time.time()
        for w in wells:
            ok = np.concatenate([np.isin(x["t"], types) for x in w["win"]]) if w["win"] else np.zeros(0, bool); Q = np.tile(np.array([-1e9, 1.0], np.float32), (len(ok), 1))
            items = [(k, j) for k, x in enumerate(w["win"]) for j in range(len(x["t"])) if x["t"][j] in types]
            if items:
                imgs = to_gpu(w["win"], dev); P = []
                for a in range(0, len(items), bs):
                    it = items[a:a + bs]; m = len(it); it = it + [it[-1]] * (bs - m)                         # fixed batch shape
                    rem, add = points([(w["win"][k], j) for k, j in it]); xt = torch.from_numpy(np.stack([w["win"][k]["Xt"][j] for k, j in it])).to(dev); ty = torch.tensor([int(w["win"][k]["t"][j]) for k, j in it], device=dev)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                        g, h = net(build(imgs, torch.tensor([k for k, _ in it], device=dev), rem, add, dev), xt, ty)
                    P.append(torch.stack([g.float() / 10, torch.sigmoid(h.float())], 1)[:m].cpu().numpy())
                Q[ok] = np.concatenate(P); n += len(items); del imgs
            R[w["id"]] = Q
        return R, n / max(time.time() - t, 1e-6)
    def run_fold(r, TR, OTHER, budget_min):
        torch.manual_seed(r); rng = np.random.default_rng(r); dev = torch.device(f"cuda:{r % NGPU}" if torch.cuda.is_available() else "cpu"); cu = dev.type == "cuda"
        if cu: torch.cuda.set_device(dev); torch.backends.cudnn.benchmark = True; print(f"fold {r} on {torch.cuda.get_device_name(dev)}", flush=True)
        wins = [x for w in TR for x in w["win"]]; wt = np.concatenate([np.full(len(w["win"]), 1.0 / len(w["win"])) for w in TR]); wt /= wt.sum(); imgs = to_gpu(wins, dev)
        net = Net(len(ED.COLS)).to(dev).to(memory_format=torch.channels_last); opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4); scaler = torch.cuda.amp.GradScaler(enabled=cu)
        step, t0, hist = 0, time.time(), []
        print(f"fold {r}: train wells {len(TR)} windows {len(wins)} | pretrained {net.pre}", flush=True); net.train()
        while True:
            el = time.time() - t0; frac = min(el / (budget_min * 60), 1.0)                   # schedule and stop by wall clock (v1 fixed the step count from the slow first 40 steps)
            if step in (40, 400): print(f"fold {r}: step {step}, {step * 64 / el:.0f} samples/s so far", flush=True)
            sl, it, G = [], [], []
            for g_, k in enumerate(rng.choice(len(wins), 12, p=wt)):
                for j in pick(wins[k], rng, 16): sl.append(k); it.append((wins[k], j)); G.append(g_)
                if len(it) >= 64: break
            sl, it, G = sl[:64], it[:64], G[:64]
            while len(it) < 64: sl.append(sl[-1]); it.append(it[-1]); G.append(G[-1])
            rem, add = points(it); xt = torch.from_numpy(np.stack([x["Xt"][j] for x, j in it])).to(dev); ty = torch.tensor([int(x["t"][j]) for x, j in it], device=dev)
            y = torch.tensor([float(x["y"][j]) for x, j in it], device=dev); g = torch.tensor(G, device=dev)
            lr = 3e-4 * min(1.0, (step + 1) / 100) * (0.5 * (1 + np.cos(np.pi * frac)) if step >= 100 else 1.0)
            for q in opt.param_groups: q["lr"] = lr
            with torch.autocast("cuda", dtype=torch.float16, enabled=cu): p, h = net(build(imgs, torch.tensor(sl, device=dev), rem, add, dev), xt, ty)
            p, h = p.float(), h.float(); hub = F.smooth_l1_loss(p, 10 * y); bce = F.binary_cross_entropy_with_logits(h, (y < -1e-9).float())
            D = p[:, None] - p[None]; M = ((y[:, None] - y[None]) > 1e-3) & (g[:, None] == g[None]); rk = F.softplus(-D[M]).mean() if M.any() else p.sum() * 0
            loss = hub + 0.5 * bce + 0.25 * rk; opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 2.0); scaler.step(opt); scaler.update()
            hist.append((hub.item(), bce.item(), rk.item())); step += 1
            if step % 200 == 0: a = np.mean(hist[-200:], 0); print(f"fold {r} step {step} ({frac:.0%}) | huber {a[0]:.4f} bce {a[1]:.4f} rank {a[2]:.4f} | lr {lr:.2e} | {(time.time() - t0) / 60:.1f} min", flush=True)
            if frac >= 1.0 or (SMOKE and step >= int(os.environ.get("E23_SMOKE_STEPS", 60))): break
        del imgs; torch.save(net.state_dict(), f"{OUT}/model_r{r}.pt"); print(f"fold {r}: trained {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)
        R = {}
        for name, wells in OTHER.items():
            P, sp = predict(net, dev, wells); R.update(P); print(f"fold {r}: predicted {name} {len(wells)} wells, {sum(len(v) for v in P.values())} moves at {sp:.0f}/s | {(time.time() - t0) / 60:.1f} min", flush=True)
        pickle.dump(R, open(f"{OUT}/pred_r{r}.pkl", "wb"))

def gpu_ok():
    """a CUDA kernel runs on this GPU (checked in a child process, so the parent stays CUDA-free for the fork)"""
    def chk():
        import torch, torch.nn.functional as F
        x = torch.randn(2, 8, 64, 64, device="cuda").half(); y = F.conv2d(x, torch.randn(4, 8, 3, 3, device="cuda").half()); print("GPU check:", torch.cuda.get_device_name(0), torch.__version__, float(y.float().abs().sum()) > 0, flush=True)
    q = mp.get_context("fork").Process(target=chk); q.start(); q.join(); return q.exitcode == 0

if STAGE == "train":
    if os.environ.get("E23_NGPU") and not gpu_ok(): raise SystemExit("GPU check failed: stop before loading data")
    lim = (8, 2, 2) if SMOKE else (10**9,) * 3; TRN, DEV, TST = ([load1(f) for f in files(t)[:n]] for t, n in zip(("img-trn", "img-dev", "img-test"), lim))
    fold = {w["id"]: int(w["id"], 16) % 2 for w in TRN}; assert not set(fold) & {w["id"] for w in DEV}, "train / dev overlap"
    log("train wells", len(TRN), "dev", len(DEV), "test", len(TST), "| windows", sum(len(w["win"]) for w in TRN), "| moves", sum(len(x["t"]) for w in TRN for x in w["win"]))
    Net(len(ED.COLS))                                                    # weights download once, before the fold processes fork
    B = float(os.environ.get("E23_TRAIN_MIN", 30)); ctx = mp.get_context("fork"); PS = []
    for r in range(2):
        tr = [w for w in TRN if fold[w["id"]] == r]; oth = dict(oof=[w for w in TRN if fold[w["id"]] != r], dev=DEV, **(dict(test=TST) if TST else {}))
        p = ctx.Process(target=run_fold, args=(r, tr, oth, B)); p.start(); PS.append(p)
        if NGPU == 1: p.join()                                            # one GPU: folds one after the other
    for p in PS: p.join()
    assert all(p.exitcode == 0 for p in PS), [p.exitcode for p in PS]
    A, Bp = pickle.load(open(f"{OUT}/pred_r0.pkl", "rb")), pickle.load(open(f"{OUT}/pred_r1.pkl", "rb")); oof = {w: (A if fold[w] == 1 else Bp)[w] for w in fold}
    dv = {w["id"]: (A[w["id"]] + Bp[w["id"]]) / 2 for w in DEV}; ts = {w["id"]: (A[w["id"]] + Bp[w["id"]]) / 2 for w in TST}
    pickle.dump(dict(oof=oof, dev=dv, test=ts), open(f"{OUT}/preds.pkl", "wb"))
    def auc(s, y):
        r = pd.Series(s).rank().to_numpy(); p = y.sum(); n = len(y) - p; return (r[y].sum() - p * (p + 1) / 2) / (p * n) if p and n else np.nan
    for name, P, L in (("oof", oof, TRN), ("dev", dv, DEV)):
        y = np.concatenate([x["y"] for w in L for x in w["win"]]); t = np.concatenate([x["t"] for w in L for x in w["win"]]); p = np.concatenate([P[w["id"]] for w in L])
        log(name, "AUC gain>0 by type (DEL, ADD, REP):", [round(auc(p[t == q, 0], y[t == q] > 1e-9), 3) for q in range(3)], "| AUC harm:", [round(auc(p[t == q, 1], y[t == q] < -1e-9), 3) for q in range(3)])

if STAGE == "infer":
    FS = files("img-test"); ctx = mp.get_context("fork"); TY = tuple(int(q) for q in os.environ.get("E23_TYPES", "0,1,2").split(",")); log("test wells", len(FS), "| move types", TY)
    if SMOKE: FS = FS[:4]
    def inf(r):
        dev = torch.device(f"cuda:{r % NGPU}" if torch.cuda.is_available() else "cpu"); torch.cuda.set_device(dev) if dev.type == "cuda" else None; nets = []
        for q in range(2):
            net = Net(len(ED.COLS)); net.load_state_dict(torch.load(find(f"model_r{q}.pt", "img-train"), map_location="cpu")); nets.append(net.to(dev).to(memory_format=torch.channels_last))
        R, mine, t = {}, FS[r::2], time.time()
        for c in range(0, len(mine), 40):
            wells = [load1(f) for f in mine[c:c + 40]]; P = [predict(n, dev, wells, TY)[0] for n in nets]
            for w in wells: R[w["id"]] = (P[0][w["id"]] + P[1][w["id"]]) / 2
            print(f"GPU {r}: {len(R)}/{len(mine)} wells | {(time.time() - t) / 60:.1f} min", flush=True)
        pickle.dump(R, open(f"{OUT}/test_r{r}.pkl", "wb"))
    PS = [ctx.Process(target=inf, args=(r,)) for r in range(2)]
    for p in PS:
        p.start()
        if NGPU == 1: p.join()
    [p.join() for p in PS]; assert all(p.exitcode == 0 for p in PS)
    A = pickle.load(open(f"{OUT}/test_r0.pkl", "rb")); A.update(pickle.load(open(f"{OUT}/test_r1.pkl", "rb"))); pickle.dump(A, open(f"{OUT}/test_preds.pkl", "wb")); log("done", len(A), "wells")

if STAGE == "apply":
    pol = json.load(open(f"{OUT}/img_policy.json")); PR = pickle.load(open(find("test_preds.pkl", "img-infer"), "rb"))
    os.makedirs(f"{OUT}/deltas", exist_ok=True); log("wells", len(ids), "| with predictions", sum(w in PR for w in ids), "| policy", pol)
    def job(w):
        t = time.time()
        try:
            d, ours, prob, ymap, cap, sets, final = inputs(w); P = np.asarray(PR[w], float); at = [0]
            def pred(X):
                q = P[at[0]:at[0] + len(X)]; at[0] += len(X); g = q[:, 0].copy(); g[q[:, 1] > pol["harm"]] = -1e9; return g
            dels, adds, nmv = ED.well_delta(metric, d["H"], final, cap, sets, ours, ymap, d["mode"], pred, pol)
            assert at[0] == len(P), ("prediction count", at[0], len(P))
            new = ED.apply_delta(final, dels, adds); metric._parse_curves(json.dumps(new), metric.ParticipantVisibleError, w)
            if len(new) > metric.MAX_CURVES: dels, adds, nmv = [], [], [0, 0, 0]
            json.dump(dict(dels=dels, adds=adds), open(f"{OUT}/deltas/{w}.json", "w")); return dict(id=w, sec=round(time.time() - t, 1), dels=nmv[0], adds=nmv[1], reps=nmv[2], curves=len(new), err="")
        except Exception: return dict(id=w, err=traceback.format_exc()[-600:])
    with mp.get_context("fork").Pool(4, maxtasksperchild=8) as Q: R = list(Q.imap_unordered(job, ids))
    R = pd.DataFrame(R); R.to_csv(f"{OUT}/apply_log.csv", index=False); print(R.drop(columns="err").describe().round(2).to_string()); log("wells", len(R), "failed", int((R.err != "").sum()), R[R.err != ""].err.head(2).tolist())
