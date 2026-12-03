# Experiment 6 builder: every screen notebook is generated from the current E4 notebook (E4b).
#   1. [E6] common screen protocol -> S0 (TRAIN_WELLS 200, EPOCHS 6, seed, 60 b12 + 30 b11 validation with the E5 DEV/CONFIRM split,
#      b11 validation wells removed from training, no test inference, per-well CSVs + summary json, RAM per epoch)
#   2. one tagged change per variant ([E6-S1] ... [E6-S8]); S12 = S1 + S2
#   3. every variant is diffed against S0a: each changed line must carry the variant's tag or sit inside its fenced block
# Usage: python build_e6.py            (writes <slug>/<slug>.ipynb + kernel-metadata.json, diffs/<run>.diff)
import json, copy, ast, os, re, difflib, sys
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
R = "D:/Machine Learning 1 Year Challenge/Kaggle/ROGII Wellbore curves recognition/Experiments/"
BASE = R + "Experiment 4 - Pretrained encoder U-Net/Experiment Notebooks/Claude Notebooks/e4-pretrained-encoder.ipynb"
base = json.load(open(BASE, encoding="utf8"))
AUG = open(HERE + "e6_aug.py", encoding="utf8").read()
_tree = ast.parse(AUG)
FUNCS = {n.name: ast.get_source_segment(AUG, n) for n in _tree.body if isinstance(n, ast.FunctionDef)}


def src(cells, i): return "".join(cells[i]["source"])
def setsrc(cells, i, s): cells[i]["source"] = s
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:120], s.count(a)); return s.replace(a, b)
def fence(tag, body):
    return f"# [E6-{tag}] begin\n" + body.rstrip("\n") + f"\n# [E6-{tag}] end\n"
def funcs(*names): return "\n\n".join(FUNCS[n] for n in names) + "\n"
def edit(cells, i, a, b, n=1): setsrc(cells, i, rep(src(cells, i), a, b, n))


# =============================== [E6] common screen protocol (S0) ===============================
def make_s0(run, seed):
    cells = copy.deepcopy(base["cells"])
    # ---- cell 2: run tag, seed, 200 wells, 6 epochs, RAM list
    s = src(cells, 2)
    s = "# [E6] Experiment 6 training screen: run tag and seed (the only line that differs between S0a and S0b)\n" \
        f'E6_RUN, E6_SEED = "{run}", {seed}\n' + s
    s = rep(s, "SEED = 0\n", "SEED = E6_SEED   # [E6] screen seed\n")
    s = rep(s, 'TRAIN_WELLS, CROPS, POSITIVE = int(os.environ.get("TRAIN_WELLS", 500)), 64, 46',
            'TRAIN_WELLS, CROPS, POSITIVE = int(os.environ.get("TRAIN_WELLS", 200)), 64, 46   # [E6] screen: 200 wells per epoch')
    s = rep(s, 'EPOCHS = int(os.environ.get("EPOCHS", 26))', 'EPOCHS = int(os.environ.get("EPOCHS", 6))   # [E6] screen: 6 epochs, the final epoch is compared\n#')
    s += "E6_RAM, E6_EPOCH_T, E6_LOSS = [], [], []   # [E6] cgroup RAM, wall time and loss of every epoch\n"
    setsrc(cells, 2, s)
    # ---- cell 6: validation wells (E2/E5 sampling) out of the training pool; seed in the crop RNG; host linking per split
    s = src(cells, 6)
    s = rep(s, "# [E1v3-zone] zone of every training well", '''# [E6] validation wells = the E2/E5 sampling: train_curves_b12 .sample(60, random_state=0) + train_curves_b11 .sample(30, random_state=0);
# DEV = first 30 b12 + first 15 b11, CONFIRM = the rest (Experiment 5). The 30 b11 validation wells are removed from the training pool.
def _val_ids(p, n): return list(pd.read_csv(find(f"train_curves_{p}.csv"), usecols=["id"], dtype={"id": str}).sample(n, random_state=0)["id"])
E6_VAL = pd.DataFrame([(i, p, k) for p, n in (("b12", 60), ("b11", 30)) for k, i in enumerate(_val_ids(p, n))], columns=["id", "part", "rank"])
E6_VAL["split"] = np.where(E6_VAL["rank"] < np.where(E6_VAL["part"] == "b12", 30, 15), "DEV", "CONFIRM")
_n0 = len(PART_OF); PART_OF = {i: p for i, p in PART_OF.items() if i not in set(E6_VAL["id"])}
print(f"[E6] validation wells {E6_VAL.groupby(['part', 'split']).size().to_dict()} | training pool {len(PART_OF)} wells ({_n0 - len(PART_OF)} b11 validation wells removed)", flush=True)
# [E1v3-zone] zone of every training well''')
    s = rep(s, 'rng = np.random.default_rng(zlib.crc32(f"{wid}-{ep}".encode()))', 'rng = np.random.default_rng(zlib.crc32(f"{wid}-{ep}-s{SEED}".encode()))   # [E6] + seed')
    s = rep(s, "    t = time.time(); host = json.dumps(curves_from_mask(prob >= int(THRESHOLD * 255), image), separators=(\",\", \":\")); t_host = time.time() - t",
            "    t = time.time(); host = json.dumps(curves_from_mask(prob >= int(THRESHOLD * 255), image), separators=(\",\", \":\")) if ex.get(\"host\", True) else \"[]\"; t_host = time.time() - t   # [E6] host linking can be skipped per split")
    s = rep(s, "    nbytes, mode = save_val_prob(prob, ex[\"id\"], ex[\"bbox\"], ex[\"n\"])",
            "    t = time.time(); e3f = json.dumps(E3.curves_from_prob(prob, image, **E6_FINAL), separators=(\",\", \":\")); t_e3f = time.time() - t   # [E6] final decoder\n"
            "    nbytes, mode = save_val_prob(prob, ex[\"id\"], ex[\"bbox\"], ex[\"n\"])")
    s = rep(s, "    return dict(e3=e3, host=host, t_e3=t_e3, t_host=t_host, nbytes=nbytes, mode=mode, rows=prob.shape[0])",
            "    return dict(e3=e3, host=host, e3final=e3f, t_e3=t_e3, t_host=t_host, t_e3f=t_e3f, nbytes=nbytes, mode=mode, rows=prob.shape[0])   # [E6] + final decoder")
    s = rep(s, "def post(args):", "E6_FINAL = dict(MIN_TRACK=1200, ACCEPT=12.0, DX_BASE=90.0)   # [E6] final decoder = E3 with these params (E5 result); E3 defaults are scored too\ndef post(args):")
    setsrc(cells, 6, s)
    # ---- cell 10: no per-epoch checkpoints, RAM / time / loss lists, RAM slope
    s = src(cells, 10)
    s = rep(s, '    os.makedirs("checkpoints", exist_ok=True); torch.save(net.state_dict(), f"checkpoints/unet_ep{ep + 1:02d}.pt")',
            '    # [E6] screen: only the final weights (unet.pt) are kept\n    #')
    s = rep(s, "    print(f\"  [E4] epoch {ep + 1} time {ep_time:.0f} s | cgroup RAM {cgroup_mem():.2f} GB\", flush=True)\n",
            "    print(f\"  [E4] epoch {ep + 1} time {ep_time:.0f} s | cgroup RAM {cgroup_mem():.2f} GB\", flush=True)\n"
            "    E6_RAM.append(cgroup_mem()); E6_EPOCH_T.append(ep_time); E6_LOSS.append(total / max(1, steps // 50))   # [E6]\n")
    s = rep(s, "if nxt is not None: nxt.wait()", '''E6_TRAIN_H = (time.time() - T_START) / 3600   # [E6] wall time up to the end of training (incl. setup)
_sl = np.polyfit(np.arange(len(E6_RAM)), E6_RAM, 1)[0] if len(E6_RAM) > 1 else float("nan")
print(f"[E6] cgroup RAM per epoch (GB): {[round(r, 2) for r in E6_RAM]} | slope {_sl:+.3f} GB/epoch{'  <-- RISING' if _sl > 0.3 else ''}", flush=True)
if nxt is not None: nxt.wait()''')
    setsrc(cells, 10, s)
    # ---- cell 14: validation on 90 wells, DEV/CONFIRM/b12/b11, E3 + host, per-well CSVs, summary
    setsrc(cells, 14, '''# [E6] validation: 60 b12 + 30 b11 wells (E2/E5 sampling, random_state 0), DEV/CONFIRM split as Experiment 5.
# E3 decoder (E3 defaults) and host linking (THRESHOLD 0.35, dx base 60) on the same flip-TTA prob maps; every map is saved to
# /kaggle/working/val_prob/<id>.npz. Per-well CSVs val_per_well_{e3,host}.csv; e6_summary.json with all numbers.
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
E6_HOST_SPLITS = set(os.environ.get("E6_HOST_SPLITS", "DEV,CONFIRM").split(","))
def _val_rows(p, n, n_dev):
    df = pd.read_csv(find(f"train_curves_{p}.csv"), dtype={"id": str})
    df = df.sample(min(n, len(df)), random_state=0).reset_index(drop=True); df["part"] = p
    df["split"] = np.where(np.arange(len(df)) < n_dev, "DEV", "CONFIRM"); return df
val = pd.concat([_val_rows("b12", 60, 30), _val_rows("b11", 30, 15)], ignore_index=True); val["Usage"] = "Public"
assert list(val["id"]) == list(E6_VAL["id"]) and list(val["split"]) == list(E6_VAL["split"]), "validation sample differs from E6_VAL"
t0 = time.time()
def _bbox(z):
    z = np.asarray(json.loads(z), float).reshape(-1, 4)
    return (z[:, 0].min(), z[:, 1].min(), z[:, 2].max(), z[:, 3].max()) if len(z) else None
vpaths = [f"{find('train_images_' + p)}/{i}.tif" for i, p in zip(val["id"], val["part"])]
res = trace_many(vpaths, {pa: dict(id=i, bbox=_bbox(z), n=len(val), host=(sp in E6_HOST_SPLITS)) for pa, i, z, sp in zip(vpaths, val["id"], val["zone"], val["split"])})
res = [r if isinstance(r, dict) else dict(e3=r, host="[]", e3final="[]", t_e3=0.0, t_host=0.0, t_e3f=0.0, nbytes=0, mode="failed", rows=0) for r in res]
E6_VAL_H = (time.time() - t0) / 3600
print(f"[E6] {len(val)} validation wells traced in {time.time() - t0:.0f} s ({(time.time() - t0) / len(val):.1f} s/well)", flush=True)
SUMMARY = dict(run=E6_RUN, seed=SEED, train_wells=TRAIN_WELLS, epochs=EPOCHS, crops=CROPS, bs=BS, ram_gb=[round(r, 3) for r in E6_RAM],
               ram_slope_gb_per_epoch=float(_sl), epoch_s=[round(t, 1) for t in E6_EPOCH_T], loss=[round(l, 4) for l in E6_LOSS],
               train_h=E6_TRAIN_H, val_h=E6_VAL_H, host_splits=sorted(E6_HOST_SPLITS))
def _stats(q):
    return dict(n=len(q), score=q["score"].mean(), median=q["score"].median(), p10=q["score"].quantile(0.1),
                pairs=q["pairs"].mean(), missed=q["missed"].mean(), spurious=q["spurious"].mean())
for name in ("e3", "e3final", "host"):   # e3 = E3 defaults, e3final = the final decoder (E6_FINAL), host = host linking
    sel = val if name != "host" else val[val["split"].isin(E6_HOST_SPLITS)]
    sub = pd.DataFrame({"id": val["id"], "curves": [r[name] for r in res]}); sub = sub[sub["id"].isin(sel["id"])].reset_index(drop=True)
    try:
        det = metric.score_per_well(sel[["id", "curves", "zone", "Usage"]].reset_index(drop=True), sub, "id", details=True)
    except Exception as e:
        print(f"[E6] scoring {name} failed:", repr(e)[:300], flush=True); continue
    d = pd.DataFrame([(w, p, sp) + tuple(det[w]) for w, p, sp in zip(sel["id"], sel["part"], sel["split"]) if det.get(w) is not None],
                     columns=["id", "part", "split", "score", "pairs", "missed", "spurious"])
    d.to_csv(f"val_per_well_{name}.csv", index=False)
    st = {"all": _stats(d)}
    for tag, q in (("DEV", d[d["split"] == "DEV"]), ("CONFIRM", d[d["split"] == "CONFIRM"]), ("b12", d[d["part"] == "b12"]), ("b11", d[d["part"] == "b11"])):
        if len(q): st[tag] = _stats(q)
    SUMMARY[name] = st
    print(f"[E6] {E6_RUN} {name:4s} | " + " | ".join(f"{k} {v['score']:.4f} (n {v['n']})" for k, v in st.items())
          + f" | median {st['all']['median']:.4f} | pairs {st['all']['pairs']:.2f} missed {st['all']['missed']:.2f} spurious {st['all']['spurious']:.2f}", flush=True)
_ok = [r for r in res if r["mode"] != "failed"]
SUMMARY.update(failed_wells=len(res) - len(_ok), dec_s_e3=float(np.mean([r["t_e3"] for r in _ok] or [0])), dec_s_host=float(np.mean([r["t_host"] for r in _ok] or [0])),
               val_prob_mb=sum(r["nbytes"] for r in res) / 1e6)
print(f"[E6] decode CPU s/well: E3 {SUMMARY['dec_s_e3']:.1f}, host {SUMMARY['dec_s_host']:.1f} | failed wells {SUMMARY['failed_wells']} | "
      f"val prob maps {SUMMARY['val_prob_mb']:.0f} MB in {VAL_PROB_DIR}", flush=True)
''')
    # ---- cell 16: no test inference
    setsrc(cells, 16, '''# [E6] screen run: no test inference, no submission
SUMMARY["total_h"] = (time.time() - T_START) / 3600; SUMMARY["cgroup_ram_end_gb"] = cgroup_mem()
json.dump(SUMMARY, open("e6_summary.json", "w"), indent=1, default=float)
print(f"[E6] {E6_RUN} done: train {SUMMARY['train_h']:.2f} h, validation {SUMMARY['val_h']:.2f} h, total {SUMMARY['total_h']:.2f} h", flush=True)
''')
    cells[15]["source"] = "## 5. (Experiment 6) no test inference in a screen run\n"
    cells[0]["source"] = (f"# Experiment 6 training screen, run {run}\n"
                          "Base: Experiment 4 notebook (E4b). `[E6]` = the common screen protocol (TRAIN_WELLS 200, EPOCHS 6, fixed seed, "
                          "validation on 60 b12 + 30 b11 wells with the Experiment 5 DEV/CONFIRM split, b11 validation wells removed from training, "
                          "no test inference). `[E6-Sx]` = this run's single change.\n\n" + src(cells, 0))
    for c in cells:
        if c["cell_type"] == "code": c["outputs"] = []; c["execution_count"] = None
    return cells


# =============================== variants ===============================
GT_CACHE = '''import pickle, cv2
from multiprocessing import Value
E6_GT_DIR = "/kaggle/temp/e6_gt" if os.path.isdir("/kaggle") else "e6_gt"
def _gt_cache(args):
    """GT polylines of the given wells of one batch -> E6_GT_DIR/<id>.pkl (gt_rows{hard})"""
    p, want = args; want = set(want); os.makedirs(E6_GT_DIR, exist_ok=True); n = 0
    for ch in pd.read_csv(find(f"train_curves_{p}.csv"), usecols=["id", "curves"], dtype={"id": str}, chunksize=100):
        for i, s in zip(ch["id"], ch["curves"]):
            if i not in want: continue
            rows = gt_rows(json.loads(s)){hard_line}
            pickle.dump(dict(rows=rows, hard=hard), open(f"{E6_GT_DIR}/{i}.pkl", "wb")); n += 1
    return n
def _gt_load(wid):
    try: return pickle.load(open(f"{E6_GT_DIR}/{wid}.pkl", "rb"))
    except (OSError, EOFError, pickle.UnpicklingError): return dict(rows=[], hard=np.zeros((0, 2), np.float32))
'''
def gt_cache_block(tag, hard):
    return fence(tag, "# GT polylines of every training well of the run, read once from the train CSVs (workers load them per well)\n"
                 + funcs("gt_rows", *(["pair_stats"] if hard else []))
                 + GT_CACHE.replace("{hard}", " + hard points" if hard else "")
                           .replace("{hard_line}", "; hard = pair_stats(rows, want_pts=True)[2]" if hard else "; hard = np.zeros((0, 2), np.float32)"))
def gt_cache_build(tag):
    return fence(tag, '''_need = sorted(set(sum(EPOCH_IDS, []))); _t = time.time()
with Pool(PROCS) as _p:
    _n = sum(_p.map(_gt_cache, [(p, [i for i in _need if PART_OF[i] == p]) for p in sorted(set(PART_OF[i] for i in _need))]))
print(f"[E6-''' + tag + '''] GT polylines of {_n} / {len(_need)} training wells cached in {time.time() - _t:.0f} s", flush=True)
''')

CROP_LINE = "        xs_[t, :h, :w_] = X[y0:y0 + h, x0:x0 + w_]; ys_[t, :h, :w_] = M[y0:y0 + h, x0:x0 + w_]\n"
EPOCH_LINE = "EPOCH_IDS = [list(_r.choice(_all, TRAIN_WELLS, replace=False, p=_w)) for e in range(EPOCHS)]\n"
LOOP_SCAN = "        x = scan_aug(x).contiguous()                                                      # [E4] binary / palette / grayscale\n"


def v_s1(c):   # parallel decoy
    edit(c, 6, "def crops_of(wid, ep=0):", gt_cache_block("S1", False) + fence("S1", "# parallel decoy (8th + 23rd place), counters shared with the workers\n"
         + funcs("_vis_rows", "add_decoy") + "E6_DECOY = (Value('i', 0), Value('i', 0))   # (crops tried, decoys applied)\n") + "def crops_of(wid, ep=0):")
    edit(c, 6, "    lo, hi = int(yy.min()), int(yy.max())\n", "    lo, hi = int(yy.min()), int(yy.max())\n"
         "    G = _gt_load(wid)[\"rows\"]; drng = np.random.default_rng(zlib.crc32(f\"{wid}-{ep}-s{SEED}-decoy\".encode()))   # [E6-S1] own RNG: crop positions unchanged\n")
    edit(c, 6, CROP_LINE, CROP_LINE + fence("S1", '''        if drng.random() < 0.25:   # p = 0.25 per crop; applied before every GPU augmentation (binary / palette); label unchanged
            with E6_DECOY[0].get_lock(): E6_DECOY[0].value += 1
            if add_decoy(xs_[t, :h, :w_], ys_[t, :h, :w_], y0, x0, G, drng) is not None:
                with E6_DECOY[1].get_lock(): E6_DECOY[1].value += 1'''))
    edit(c, 8, "ids = EPOCH_IDS[0]\n", gt_cache_build("S1") + "ids = EPOCH_IDS[0]\n")
    edit(c, 10, "    E6_RAM.append(cgroup_mem());", "    print(f\"  [E6-S1] decoys applied {E6_DECOY[1].value} of {E6_DECOY[0].value} crops drawn for a decoy so far\", flush=True)\n    E6_RAM.append(cgroup_mem());")


def v_s2(c):   # hard-well oversampling
    edit(c, 6, "def crops_of(wid, ep=0):", fence("S2", "# hard-well oversampling (23rd place): hardness = GT crossings + near-parallel pairs, from the train CSV curves\n"
         + funcs("gt_rows", "pair_stats") + '''def _hardness(p):
    out = {}
    for ch in pd.read_csv(find(f"train_curves_{p}.csv"), usecols=["id", "curves"], dtype={"id": str}, chunksize=100):
        for i, s in zip(ch["id"], ch["curves"]):
            if i in PART_OF:
                nc, npar, _ = pair_stats(gt_rows(json.loads(s)), stride=2); out[i] = nc + npar
    return out
''') + "def crops_of(wid, ep=0):")
    edit(c, 8, EPOCH_LINE, fence("S2", '''_t = time.time()
with Pool(PROCS) as _p: E6_HARD = {k: v for d in _p.map(_hardness, sorted(set(PART_OF.values()))) for k, v in d.items()}
_h = np.array([E6_HARD.get(i, 0) for i in _all], float); _thr = np.quantile(_h, 0.8)
_wh = _w * np.where(_h >= _thr, 2.0, 1.0); _wh = _wh / _wh.sum()      # factor 2 above the q0.8 threshold, times the mode weights
print(f"[E6-S2] hardness of {len(E6_HARD)} wells in {time.time() - _t:.0f} s | mean {_h.mean():.2f}, q0.5 {np.quantile(_h, 0.5):.0f}, q0.8 {_thr:.0f}, max {_h.max():.0f} | "
      f"{int((_h >= _thr).sum())} hard wells", flush=True)
def _draw():
    """1/3 of the epoch's wells plain mode-weighted, 2/3 with the hardness factor (without replacement over both parts)"""
    a = list(_r.choice(_all, TRAIN_WELLS // 3, replace=False, p=_w))
    p2 = _wh * ~np.isin(_all, a); p2 = p2 / p2.sum()
    return a + list(_r.choice(_all, TRAIN_WELLS - len(a), replace=False, p=p2))
EPOCH_IDS = [_draw() for e in range(EPOCHS)]
print(f"[E6-S2] epoch-1 share of hard wells: {np.mean([E6_HARD.get(i, 0) >= _thr for i in EPOCH_IDS[0]]):.3f} (pool {np.mean(_h >= _thr):.3f})", flush=True)'''))


def v_s3(c):   # row blanking
    edit(c, 10, "rng = np.random.default_rng(SEED); t0 = time.time()", fence("S3", "# row blanking with labels kept (23rd place); own RNG so the base randomness is unchanged\n"
         + funcs("row_blank") + "E6_ARNG = np.random.default_rng(SEED + 303)\n") + "rng = np.random.default_rng(SEED); t0 = time.time()")
    edit(c, 10, LOOP_SCAN, "        x = row_blank(x, E6_ARNG)                                                         # [E6-S3] p 0.5: 1-3 row bands -> crop median colour, label kept\n" + LOOP_SCAN)


def v_s4(c):   # tall crops 512 x 256, same pixels per batch
    edit(c, 2, 'int(os.environ.get("TRAIN_WELLS", 200)), 64, 46   # [E6] screen: 200 wells per epoch',
         'int(os.environ.get("TRAIN_WELLS", 200)), 32, 23   # [E6] screen: 200 wells per epoch  [E6-S4] tall crops: half the crops per well')
    s = src(c, 6)
    s = rep(s, "C = 256\n", "C = 256\nCH, CW = 512, 256   # [E6-S4] tall crops (H x W)\n")
    s = rep(s, "    xs_, ys_ = np.zeros((CROPS, C, C, 3), np.uint8) + 255, np.zeros((CROPS, C, C), np.uint8)\n",
            "    xs_, ys_ = np.zeros((CROPS, CH, CW, 3), np.uint8) + 255, np.zeros((CROPS, CH, CW), np.uint8)   # [E6-S4]\n")
    s = rep(s, "j = rng.integers(len(yy)); y0 = int(yy[j]) - int(rng.integers(32, C - 32)); x0 = int(xx[j]) - int(rng.integers(32, C - 32))",
            "j = rng.integers(len(yy)); y0 = int(yy[j]) - int(rng.integers(32, CH - 32)); x0 = int(xx[j]) - int(rng.integers(32, CW - 32))   # [E6-S4]")
    s = rep(s, "y0 = int(rng.uniform(y0_, y1_)) - C // 2; x0 = int(rng.uniform(x0_, x1_)) - C // 2",
            "y0 = int(rng.uniform(y0_, y1_)) - CH // 2; x0 = int(rng.uniform(x0_, x1_)) - CW // 2   # [E6-S4]")
    s = rep(s, "y0 = int(rng.integers(lo, max(lo + 1, hi - C))); x0 = int(rng.integers(0, max(1, W - C + 1)))",
            "y0 = int(rng.integers(lo, max(lo + 1, hi - CH))); x0 = int(rng.integers(0, max(1, W - CW + 1)))   # [E6-S4]")
    s = rep(s, "y0 = max(0, min(y0, H - C)) if H >= C else 0; x0 = max(0, min(x0, W - C)) if W >= C else 0",
            "y0 = max(0, min(y0, H - CH)) if H >= CH else 0; x0 = max(0, min(x0, W - CW)) if W >= CW else 0   # [E6-S4]")
    s = rep(s, "h, w_ = min(C, H - y0), min(C, W - x0)", "h, w_ = min(CH, H - y0), min(CW, W - x0)   # [E6-S4]")
    s = rep(s, "return np.memmap(fx, np.uint8, mode, shape=(n * CROPS, C, C, 3)), np.memmap(fy, np.uint8, mode, shape=(n * CROPS, C, C))",
            "return np.memmap(fx, np.uint8, mode, shape=(n * CROPS, CH, CW, 3)), np.memmap(fy, np.uint8, mode, shape=(n * CROPS, CH, CW))   # [E6-S4]")
    s = rep(s, "xs_, ys_ = np.full((CROPS, C, C, 3), 255, np.uint8), np.zeros((CROPS, C, C), np.uint8)",
            "xs_, ys_ = np.full((CROPS, CH, CW, 3), 255, np.uint8), np.zeros((CROPS, CH, CW), np.uint8)   # [E6-S4]")
    setsrc(c, 6, s)
    edit(c, 10, 'BS = int(os.environ.get("BS", 48)); steps = len(Xtr) // BS', 'BS = int(os.environ.get("BS", 24)); steps = len(Xtr) // BS   # [E6-S4] half batch: same pixels per step')


def v_s5(c):   # thin GT
    edit(c, 6, "def crops_of(wid, ep=0):", gt_cache_block("S5", False) + fence("S5", "# thin GT (ECG 2nd/3rd/14th): 1-px line mask rasterised from the GT polylines\n" + funcs("thin_mask")) + "def crops_of(wid, ep=0):")
    edit(c, 6, "    lo, hi = int(yy.min()), int(yy.max())\n", "    lo, hi = int(yy.min()), int(yy.max())\n    G = _gt_load(wid)[\"rows\"]   # [E6-S5]\n")
    edit(c, 6, CROP_LINE, "        xs_[t, :h, :w_] = X[y0:y0 + h, x0:x0 + w_]; ys_[t, :h, :w_] = thin_mask(G, y0, x0, h, w_)   # [E6-S5] 1-px GT line instead of the mask PNG (crop positions unchanged)\n")
    edit(c, 8, "ids = EPOCH_IDS[0]\n", gt_cache_build("S5") + "ids = EPOCH_IDS[0]\n")
    edit(c, 10, "pos_weight = torch.tensor(4.0, device=dev)", fence("S5", '''# pos_weight for the thinner positives: keep the total positive weight of the base (4 x mask-PNG share 0.039 of the E4 crops),
# i.e. 4 * 0.039 / (thin share of this run's epoch-1 crops), clipped to [4, 20]. Dice is unchanged.
E6_THIN = float(np.mean(Ytr)); E6_PW = float(np.clip(4.0 * 0.039 / max(E6_THIN, 1e-4), 4.0, 20.0))
print(f"[E6-S5] thin-GT positive share {E6_THIN:.4f} (mask PNG ~0.039) -> pos_weight {E6_PW:.2f}", flush=True)''') + "pos_weight = torch.tensor(E6_PW, device=dev)   # [E6-S5]")


def v_s6(c):   # crossing-weighted loss
    edit(c, 6, "def crops_of(wid, ep=0):", gt_cache_block("S6", True) + fence("S6", "# crossing-weighted loss (23rd place): label bit 1 = within 6 px of a GT crossing / near-parallel pair\n" + funcs("hard_mask")) + "def crops_of(wid, ep=0):")
    edit(c, 6, "    lo, hi = int(yy.min()), int(yy.max())\n", "    lo, hi = int(yy.min()), int(yy.max())\n    GH = _gt_load(wid)[\"hard\"]   # [E6-S6]\n")
    edit(c, 6, CROP_LINE, CROP_LINE + "        ys_[t, :h, :w_] |= hard_mask(GH, y0, x0, h, w_, 6) << 1   # [E6-S6] bit 1: hard region\n")
    edit(c, 8, "ids = EPOCH_IDS[0]\n", gt_cache_build("S6") + "ids = EPOCH_IDS[0]\n")
    edit(c, 8, 'print(f"{len(Xtr)} crops from {len(ids)} wells in {time.time() - t0:.0f} s | curve pixels: {float(np.mean(Ytr)):.3f}")',
         'print(f"{len(Xtr)} crops from {len(ids)} wells in {time.time() - t0:.0f} s | curve pixels: {float(np.mean(Ytr & 1)):.3f} | [E6-S6] hard-region pixels: {float(np.mean(Ytr >> 1)):.4f}")')
    s = src(c, 10)
    s = rep(s, "def loss_fn(logits, y):", "def loss_fn(logits, y, wt=None):   # [E6-S6] per-pixel BCE weight")
    s = rep(s, "F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + dice.mean()", "F.binary_cross_entropy_with_logits(logits, y, weight=wt, pos_weight=pos_weight) + dice.mean()   # [E6-S6]")
    s = rep(s, "        y = torch.from_numpy(Ytr[idx]).to(dev).float().unsqueeze(1)\n",
            "        yb = torch.from_numpy(Ytr[idx]).to(dev).unsqueeze(1)                              # [E6-S6] bit 0 label, bit 1 hard region\n"
            "        y = (yb & 1).float(); wt = 1.0 + 2.0 * ((yb >> 1) & 1).float()                  # [E6-S6] weight 1 + alpha (alpha 2)\n")
    s = rep(s, "        if rng.random() < .5: x, y = x.flip(3), y.flip(3)                       # augmentation: flips and brightness\n        if rng.random() < .5: x, y = x.flip(2), y.flip(2)\n",
            "        if rng.random() < .5: x, y, wt = x.flip(3), y.flip(3), wt.flip(3)       # [E6-S6] weight flipped with the label\n        if rng.random() < .5: x, y, wt = x.flip(2), y.flip(2), wt.flip(2)       # [E6-S6]\n")
    s = rep(s, "        loss = loss_fn(logits, y)\n", "        loss = loss_fn(logits, y, wt)   # [E6-S6]\n")
    setsrc(c, 10, s)


def v_s7(c):   # photometric + robust normalisation
    edit(c, 10, "class SegNet(nn.Module):", fence("S7", "# photometric augmentation (23rd/8th place) and per-image robust median/MAD normalisation (in the model: train and inference)\n"
         + funcs("photometric", "robust_norm")) + "class SegNet(nn.Module):")
    edit(c, 10, "    def forward(s, x): return s.m(((x - s.mean) / s.std).contiguous())", "    def forward(s, x): return s.m(((robust_norm(x) - s.mean) / s.std).contiguous())   # [E6-S7] robust median/MAD normalisation first")
    edit(c, 10, "rng = np.random.default_rng(SEED); t0 = time.time()", "E6_GEN = torch.Generator(device=dev); E6_GEN.manual_seed(SEED + 707)   # [E6-S7] own RNG\nrng = np.random.default_rng(SEED); t0 = time.time()")
    edit(c, 10, LOOP_SCAN, "        x = photometric(x, E6_GEN)                                                        # [E6-S7] gain drift, correlated noise, gain\n" + LOOP_SCAN)


def v_s8(c):   # zero-init head + grad clipping
    edit(c, 10, 'print(f"[E4] encoder {net.encoder}', fence("S8", '''# zero-init segmentation head: weight 0, bias = logit of the foreground prior (share of label pixels in the epoch-1 crops)
_prior = float(np.clip(np.mean(Ytr), 1e-3, 0.5)); _head = net.m.segmentation_head[0]
with torch.no_grad(): _head.weight.zero_(); _head.bias.fill_(float(np.log(_prior / (1 - _prior))))
print(f"[E6-S8] head {tuple(_head.weight.shape)} zero-initialised, bias {float(_head.bias[0]):.3f} (prior {_prior:.4f}); grad clip 5", flush=True)''') + 'print(f"[E4] encoder {net.encoder}')
    edit(c, 10, "opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()",
         "opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step()   # [E6-S8] clip 5 (unscaled)")


def v_e5maps(c):   # S0a only: TTA views for Experiment 5 (approved addition; not a training change)
    s = src(c, 14) + fence("E5maps", r"""# Experiment 5 uses these maps instead of its own CPU maps. 30 wells = E5's 'all views' set (20 DEV + 10 CONFIRM):
# b12 ranks 0-14 and 30-34, b11 ranks 0-4 and 15-19. Saved to /kaggle/working/val_views/<id>_v<k>.npz (key "p", uint8 full map), manifest.csv/json.
# All single passes (no flip averaging): v0 original | v1 h-flip, flipped back | v2 binary input (gray, Otsu, black on white) |
# v3..v6 mask views: 2 horizontal bands of height U[8,32] rows blanked ONCE per image to the image median,
# seed = int(id, 16) ^ (0x9E3779B9 * (v + 1)) & 0xFFFFFFFF (Python precedence: & before ^), v = view number.
# val_prob/<id>.npz (flip average, all 90 wells) is kept unchanged.
def _otsu(gray):
    h = np.bincount(gray.ravel(), minlength=256).astype(np.float64); p = h / h.sum(); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"): s_ = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return int(np.nanargmax(s_))
def _id_hash(wid):
    try: return int(wid, 16)
    except ValueError: return zlib.crc32(wid.encode())
def _view_image(img, wid, v):
    if v == 2:
        g = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.uint8); t = _otsu(g)
        return np.repeat(np.where(g <= t, 0, 255).astype(np.uint8)[..., None], 3, 2)
    r_ = np.random.default_rng(_id_hash(wid) ^ (0x9E3779B9 * (v + 1)) & 0xFFFFFFFF)
    med = np.median(img[::7, ::7].reshape(-1, 3), 0).astype(np.uint8); out = img.copy(); H = img.shape[0]
    for _ in range(2):
        h = int(r_.integers(8, 33)); a = int(r_.integers(0, H)); out[a:min(H, a + h)] = med
    return out
@torch.no_grad()
def _predict1(image, k):
    # single pass (no flip TTA), same tiling as predict()
    d, m = devices[k], nets[k]; H, W, _ = image.shape; out = np.zeros((H, W), np.uint8); side = TILE + 2 * OVERLAP
    tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]
    for b in range(0, len(tiles), 4):
        sel = tiles[b:b + 4]; batch = np.full((len(sel), side, side, 3), 255, np.uint8); origin = []
        for j, (y, x) in enumerate(sel):
            y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP); crop = image[y0:min(H, y + TILE + OVERLAP), x0:min(W, x + TILE + OVERLAP)]
            batch[j, :crop.shape[0], :crop.shape[1]] = crop; origin.append((y - y0, x - x0))
        t = torch.from_numpy(batch).to(d).permute(0, 3, 1, 2).float().contiguous() / 255
        with torch.autocast("cuda", dtype=amp, enabled=(d != "cpu")):
            p = (torch.sigmoid(m(t).float()) * 255).round().byte().cpu().numpy()[:, 0]
        for j, (y, x) in enumerate(sel):
            hh, ww = min(TILE, H - y), min(TILE, W - x); oy, ox = origin[j]; out[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]
    return out
def _e5_well(args):
    k, wid, part, split, rank = args; t = time.time()
    img = np.asarray(Image.open(f"{find('train_images_' + part)}/{wid}.tif").convert("RGB")); rows = []
    for v in range(7):
        if v == 0: p = _predict1(img, k)
        elif v == 1: p = np.ascontiguousarray(_predict1(np.ascontiguousarray(img[:, ::-1]), k)[:, ::-1])
        else: p = _predict1(_view_image(img, wid, v), k)
        np.savez_compressed(f"{E5_MAPS}/{wid}_v{v}.npz", p=p)
        rows.append(dict(id=wid, part=part, split=split, rank=rank, view=v, H=p.shape[0], W=p.shape[1], mean=float(p.mean())))
    return rows, time.time() - t
E5_MAPS = "/kaggle/working/val_views"; os.makedirs(E5_MAPS, exist_ok=True); _t = time.time()
_rk = np.arange(len(val)) - np.where(val["part"] == "b12", 0, 60)
_sel = val[((val["part"] == "b12") & ((_rk < 15) | ((_rk >= 30) & (_rk < 35)))) | ((val["part"] == "b11") & ((_rk < 5) | ((_rk >= 15) & (_rk < 20))))]
assert len(_sel) == 30 and (_sel["split"] == "DEV").sum() == 20
_man = []
_futs = [GPU_THREADS[n % len(devices)].submit(_e5_well, (n % len(devices), r_["id"], r_["part"], r_["split"], int(_rk[i]))) for n, (i, r_) in enumerate(_sel.iterrows())]
for f in _futs:
    try: rows_, sec = f.result(); _man += rows_
    except Exception as e: print("[E6-E5maps] well failed:", repr(e)[:200], flush=True)
pd.DataFrame(_man).to_csv("manifest.csv", index=False)
json.dump(dict(source="rogii2-e6-s0a final epoch", v0="single pass original (no flip averaging)", val_prob="flip-TTA mean, all 90 wells",
               views_wells=list(_sel["id"]), hours=(time.time() - _t) / 3600), open("manifest.json", "w"), indent=1)
print(f"[E6-E5maps] {len(_man)} maps in {E5_MAPS}, {(time.time() - _t) / 60:.1f} min", flush=True)
""")
    setsrc(c, 14, s)


RUNS = {  # run: (seed, [variant edits], allowed tags)
    "S0a": (0, [v_e5maps], ["E5maps"]), "S0b": (1, [], []),
    "S1": (0, [v_s1], ["S1"]), "S2": (0, [v_s2], ["S2"]), "S3": (0, [v_s3], ["S3"]), "S4": (0, [v_s4], ["S4"]),
    "S5": (0, [v_s5], ["S5"]), "S6": (0, [v_s6], ["S6"]), "S7": (0, [v_s7], ["S7"]), "S8": (0, [v_s8], ["S8"]),
    "S12": (0, [v_s1, v_s2], ["S1", "S2"]),
    "S1b": (1, [v_s1], ["S1"]),          # S1 (decoy) with seed 1: confirms S1 (the only promising change)
}


def code_lines(cells):
    out = []
    for k, c in enumerate(cells):
        if c["cell_type"] != "code": continue
        out += [f"## cell {k}"] + "".join(c["source"]).split("\n")
    return out


def check_single_change(run, ref, var, tags):
    """every line of var that is not in ref (difflib) must carry one of the tags or sit inside a fenced block of one of them;
    lines of ref may only disappear when they are replaced by such lines; the E6_RUN line is the only allowed exception"""
    ok_line = []; inside = None
    for ln in var:
        m = re.search(r"# \[E6-(\w+)\] (begin|end)", ln)
        if m and m.group(2) == "begin": inside = m.group(1); ok_line.append(inside in tags); continue
        if m and m.group(2) == "end": ok_line.append(inside in tags); inside = None; continue
        ok_line.append(inside in tags if inside else any(f"[E6-{t}]" in ln for t in tags))
    sm = difflib.SequenceMatcher(None, ref, var, autojunk=False); bad = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal": continue
        for j in range(j1, j2):
            if not ok_line[j] and not var[j].startswith("E6_RUN, E6_SEED"): bad.append(("+", var[j]))
        if op == "delete" or (op == "replace" and j2 == j1):
            bad += [("-", ref[i]) for i in range(i1, i2)]
    assert not bad, f"{run}: untagged change(s): {bad[:6]}"
    return "\n".join(difflib.unified_diff(ref, var, "S0a", run, lineterm="", n=1))


def write(cells, run, d):
    nb = copy.deepcopy(base); nb["cells"] = cells
    for c in cells:
        if c["cell_type"] == "code": ast.parse("".join(c["source"]))
    slug = f"rogii2-e6-{run.lower()}"
    os.makedirs(d + slug, exist_ok=True)
    txt = json.dumps(nb, indent=1, ensure_ascii=False); json.loads(txt)
    open(d + f"{slug}/{slug}.ipynb", "w", encoding="utf8").write(txt)
    md = {"id": f"foysalemonshanto/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
          "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
          "dataset_sources": ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"], "competition_sources": [], "kernel_sources": []}
    open(d + f"{slug}/kernel-metadata.json", "w").write(json.dumps(md, indent=1))
    return slug


if __name__ == "__main__":
    os.makedirs(HERE + "diffs", exist_ok=True)
    ref = code_lines(make_s0("S0a", 0))   # reference = the protocol without the S0a-only E5 maps block
    for run, (seed, edits, tags) in RUNS.items():
        cells = make_s0(run, seed)
        for e in edits: e(cells)
        var = code_lines(cells)
        diff = check_single_change(run, ref, var, tags)
        open(HERE + f"diffs/{run}.diff", "w", encoding="utf8").write(diff + "\n")
        slug = write(cells, run, HERE)
        print(f"{run:4s} -> {slug}: {sum(1 for l in diff.splitlines() if l.startswith('+') and not l.startswith('+++'))} added / "
              f"{sum(1 for l in diff.splitlines() if l.startswith('-') and not l.startswith('---'))} removed lines vs S0a, all tagged {tags or '(seed only)'}")
    print("ok: all notebooks parse, every variant differs from S0a only in its tagged change")
