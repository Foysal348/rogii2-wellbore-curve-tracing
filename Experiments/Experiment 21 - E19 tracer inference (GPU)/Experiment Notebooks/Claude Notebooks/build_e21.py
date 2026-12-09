# E21 build: E19 tracer inference notebook.
# Host = the generated E19 training notebook (rogii2-e19-train.ipynb): cells 2, 4, 6 verbatim and cell 10 up to the net
# (donor files, cfg, E19 5-ch / 2-out net, CoordConv dim=0), so model and preprocessing are exactly the trained ones.
# New cells: weights + NET_FN, e21_tracer.py (steps 1, 3, 4, 6), validation on split_v1 DEV / CONFIRM, test + submission.
# Usage: python build_e21.py            -> rogii2-e21-infer (GPU, checkpoint from kernel rogii2-e19-train)
#        python build_e21.py cpu-smoke  -> rogii2-e21-cpu-smoke (CPU, ImageNet-start net, 2 DEV wells, no test)
import os, sys, json, copy
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
E19NB = os.path.normpath(HERE + "../../../Experiment 19 - Conditioned per-curve tracer (GPU)/Experiment Notebooks/Claude Notebooks/rogii2-e19-train/rogii2-e19-train.ipynb")
MODE = sys.argv[1] if len(sys.argv) > 1 else "infer"          # sel | infer | cpu-smoke
assert MODE in ("sel", "sel-dry", "infer", "cpu-smoke"), MODE
DRY = MODE == "sel-dry"   # [E21] GPU dry-run: 3 SEL wells, 0.25 h guard, measures s/well
CPU = MODE == "cpu-smoke"
SLUG = {"sel": "rogii2-e21-sel", "sel-dry": "rogii2-e21-sel-dry", "infer": "rogii2-e21-infer", "cpu-smoke": "rogii2-e21-cpu-smoke"}[MODE]

src = json.load(open(E19NB, encoding="utf-8")); C0 = src["cells"]
def S(i): return "".join(C0[i]["source"])
def R(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90]); return s.replace(a, b)
def code(s): return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
def md(s): return dict(cell_type="markdown", metadata={}, source=s)

# ---- cell 10 of E19, only up to the net (training parts dropped)
t10 = S(10).split("\n")
cut = [j for j, l in enumerate(t10) if l.startswith('print(f"[DONOR] Stage2ConvNeXtV2:')][0]
net_cell = "\n".join(t10[:cut + 1]) + "\n"
net_cell = R(net_cell, 'dev = "cuda:0";', 'dev = "cuda:0" if torch.cuda.is_available() else "cpu";')   # [E21] CPU smoke runs the same cell

ENV = f'''# [E21] run settings
E21_CKPT = os.environ.get("E21_CKPT", "{'none' if CPU else 'best_w2_ema.pth'}")   # checkpoint of kernel rogii2-e19-train ('none' = ImageNet start, path test only)
E21_VAL_N = int(os.environ.get("E21_VAL_N", {2 if CPU else 0}))                   # 0 = all 304 DEV + CONFIRM wells
E21_TEST = int(os.environ.get("E21_TEST", 1))                            # write the test submission
{'TEST_LIMIT = 1   # [E21] CPU smoke: one test well checks the submission path' if CPU else ''}
E21_SEL_N = int(os.environ.get("E21_SEL_N", {2 if CPU else (3 if DRY else 0)}))                   # 0 = all 200 SEL wells
E21_GUARD_H = float(os.environ.get("E21_GUARD_H", {0.25 if DRY else 11.3}))                 # no new well after this (DEADLINE 11 h 50 min)
'''

WEIGHTS = '''# [E21] weights + NET_FN (one net copy per GPU, the batch split over the GPUs in threads)
import glob as _glob, copy
from concurrent.futures import ThreadPoolExecutor
if E21_CKPT != "none":
    _p = sorted(_glob.glob(f"{os.environ.get('ROGII_INPUT', '/kaggle/input')}/**/checkpoints/{E21_CKPT}", recursive=True))
    assert _p, f"checkpoint {E21_CKPT} not found"
    _ck = torch.load(_p[0], map_location="cpu"); net.load_state_dict(_ck["state_dict"], strict=True)
    print(f"[E21] weights {_p[0]} (epoch {_ck.get('epoch', -1) + 1}, w2 {_ck.get('w2', float('nan')):.4f})", flush=True)
else: print("[E21] ImageNet-start net (path test only, scores mean nothing)", flush=True)
net.eval()
devices = [f"cuda:{g}" for g in range(torch.cuda.device_count())] or ["cpu"]
E21_NETS = [copy.deepcopy(net).to(d).eval() for d in devices]
E21_WRAPS = [e21_infer_wrap(m) for m in E21_NETS]
_E21_TP = ThreadPoolExecutor(len(devices))
def NET_FN(batch, metas):
    parts = np.array_split(np.arange(len(batch)), len(devices))
    def run(k):
        if len(parts[k]) == 0: return np.zeros((0, 2, C, C), np.float32)
        x = torch.from_numpy(np.ascontiguousarray(batch[parts[k]])).to(devices[k])
        return E21_WRAPS[k](x).cpu().numpy()
    return np.concatenate(list(_E21_TP.map(run, range(len(devices)))), 0)
'''

VAL = '''# [E21] validation on split_v1 DEV + CONFIRM with the SEL choice (e21_choice.json of rogii2-e21-sel): baseline = chosen E3 guides,
# tracer = chosen readout (the gate number); the other readouts are reported for information only, never chosen here.
if "CHOICE" not in globals():
    CHOICE = json.load(open(sorted(_glob.glob(f"{os.environ.get('ROGII_INPUT', '/kaggle/input')}/**/e21_choice.json", recursive=True))[0]))
DEC, READ = CHOICE["decoder"], CHOICE["readout"]; KINDS = tuple(dict.fromkeys([READ, "top5", "argmax", "top5_cut"]))
print(f"[E21] SEL choice: decoder {DEC} readout {READ} (SEL baseline {CHOICE['sel_baseline']:.4f} tracer {CHOICE['sel_readout']:.4f})", flush=True)
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
def _img(path):
    X = cv2.imread(path, cv2.IMREAD_COLOR)                                   # [E19-io] same reader as training
    return cv2.cvtColor(X, cv2.COLOR_BGR2RGB) if X is not None else np.asarray(Image.open(path).convert("RGB"))
def _kind(path):
    m = _mode_of(path); return "bin" if m == "1" else ("pal" if m == "P" else "colour")
def run_well(path):
    t = time.time(); image = _img(path)
    prob = ink_map(image, NET_FN); t1 = time.time()
    chains = E3.curves_from_prob(prob, image, **DEC); t2 = time.time()
    tr = trace_well(image, chains, NET_FN, kinds=KINDS); t3 = time.time()
    return dict(baseline=chains, tracer=tr[READ], **tr, n=len(chains), t_ink=t1 - t, t_dec=t2 - t1, t_tr=t3 - t2)
GT = {}
for _p in sorted(set(E6_VAL["part"])):
    _d = pd.read_csv(find(f"train_curves_{_p}.csv"), dtype={"id": str}); _d = _d[_d.id.isin(set(E6_VAL["id"]))]
    for r in _d.itertuples(): GT[r.id] = (r.curves, r.zone)
VAL = E6_VAL[E6_VAL.id.isin(GT)].reset_index(drop=True)
if E21_VAL_N: VAL = pd.concat([VAL[VAL.split == "DEV"].head((E21_VAL_N + 1) // 2), VAL[VAL.split == "CONFIRM"].head(E21_VAL_N // 2)]).reset_index(drop=True)
OUTS, ROWS = {}, []
t0 = time.time()
for n, w in enumerate(VAL.itertuples()):
    if time.time() - T_START > E21_GUARD_H * 3600 * (0.5 if E21_TEST else 1.0):
        print(f"WARNING [E21] validation guard: stopped after {n} wells", flush=True); break
    path = f"{find('train_images_' + w.part)}/{w.id}.tif"
    try: o = run_well(path)
    except Exception as e:
        import traceback; print(f"  {w.id} FAILED {repr(e)[:200]}\\n{traceback.format_exc()[-800:]}", flush=True); continue
    sol = pd.DataFrame({"id": [w.id], "curves": [GT[w.id][0]], "zone": [GT[w.id][1]], "Usage": ["Public"]})
    row = dict(id=w.id, part=w.part, split=w.split, kind=_kind(path), n_chains=o["n"], t_ink=o["t_ink"], t_dec=o["t_dec"], t_tr=o["t_tr"])
    for k in ("baseline", "tracer") + KINDS:
        try:
            d = metric.score_per_well(sol, pd.DataFrame({"id": [w.id], "curves": [json.dumps(o[k][:300])]}), "id", details=True)[w.id]
            row[k] = d[0]; row[k + "_missed"] = d[2]; row[k + "_spurious"] = d[3]
        except Exception as e: row[k] = float("nan"); print(f"  {w.id} scoring {k} failed: {repr(e)[:200]}", flush=True)
    ROWS.append(row)
    if n % 10 == 0 or n < 5:
        print(f"  {n + 1}/{len(VAL)} {w.id} {row['kind']} chains {o['n']} | base {row['baseline']:.4f} tracer({READ}) {row['tracer']:.4f} | "
              f"s ink {o['t_ink']:.0f} dec {o['t_dec']:.0f} trace {o['t_tr']:.0f} | {(time.time() - t0) / 60:.1f} min", flush=True)
        pd.DataFrame(ROWS).to_csv("e21_val_per_well.csv", index=False)
D = pd.DataFrame(ROWS); D.to_csv("e21_val_per_well.csv", index=False)
SUMMARY = dict(choice=CHOICE, ckpt=E21_CKPT, wells=len(D), s_per_well=float((D.t_ink + D.t_dec + D.t_tr).mean()) if len(D) else None)
if len(D):
    for k in ("baseline", "tracer") + KINDS:
        SUMMARY[k] = {sp: float(D[D.split == sp][k].mean()) for sp in ("DEV", "CONFIRM")}
        SUMMARY[k].update({kd: float(D[D.kind == kd][k].mean()) for kd in ("colour", "bin", "pal")})
    print("[E21] Curve-PQ by split and kind:\\n", D.groupby("split")[["baseline", "tracer"] + list(KINDS)].mean().round(4).to_string(), "\\n",
          D.groupby("kind")[["baseline", "tracer"] + list(KINDS)].mean().round(4).to_string(), flush=True)
    print(f"[E21] seconds per well: ink {D.t_ink.mean():.1f} decoder {D.t_dec.mean():.1f} tracer {D.t_tr.mean():.1f} | chains {D.n_chains.mean():.1f}", flush=True)
    for sp in ("DEV", "CONFIRM"):
        q = D[D.split == sp]
        if len(q): print(f"[E21] GATE step 5 {sp}: tracer({READ}) - baseline = {q.tracer.mean() - q.baseline.mean():+.4f} (needs >= +0.03)", flush=True)
json.dump(SUMMARY, open("e21_summary.json", "w"), indent=1, default=float)
'''

TEST = '''# [E21] test + submission (readout E21_READ; wells after the guard are written as [])
E21_READ = os.environ.get("E21_READ", "tracer")   # tracer = the SEL-chosen readout
if E21_TEST:
    paths = sorted(f"{d}/{f}" for d in (find("test_images_01"), find("test_images_02")) for f in os.listdir(d) if f.endswith(".tif"))
    if TEST_LIMIT: paths = paths[:TEST_LIMIT]
    got = {}; t0 = time.time()
    for n, p in enumerate(paths):
        if time.time() - T_START > E21_GUARD_H * 3600:
            print(f"WARNING [E21] test guard: {n} of {len(paths)} wells done, the rest are []", flush=True); break
        try: o = run_well(p); got[os.path.basename(p)[:-4]] = json.dumps((o[E21_READ] if E21_READ != "baseline" else o["baseline"])[:300])
        except Exception as e: print(f"  {p} FAILED {repr(e)[:200]}", flush=True)
        if n % 50 == 0: print(f"  test {n + 1}/{len(paths)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    sample = pd.read_csv(find("sample_submission.csv"), dtype={"id": str})
    out = pd.DataFrame({"id": sample["id"], "curves": [got.get(i, "[]") for i in sample["id"]]})
    with zipfile.ZipFile("submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z: z.writestr("submission.csv", out.to_csv(index=False))
    print(f"[E21] submission.csv.zip {os.path.getsize('submission.csv.zip') / 1e6:.0f} MB, {len(got)} / {len(sample)} wells, readout {E21_READ} | "
          f"total {(time.time() - T_START) / 3600:.2f} h", flush=True)
'''

SEL = r"""# [E21-sel] decoder choice on split_v1 SEL (200 wells, never trained on, not DEV / CONFIRM): no old tuning is used.
# A) guide decoder: E3 on the E19 aux map, grid of the E5 #15 knobs (E5 README: the only lever > +0.005; MIN_TRACK, ACCEPT, DX_BASE),
#    E3 defaults and the old E6_FINAL are grid points. Decoding runs in a spawn pool on CPU while the GPU makes the next maps.
# B) readout: tracer on SEL with the chosen guides; top5 / argmax, each without and with a peak-probability cut (E20 lowconf rule).
# Choice = best mean SEL Curve-PQ -> e21_choice.json (read by rogii2-e21-infer). DEV / CONFIRM are not touched here.
import multiprocessing as _mp
sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
open("e21_selwork.py", "w").write('''
import sys, json, numpy as np, pandas as pd, cv2
def work(a):
    sys.path[:0] = a["paths"]; import e3_decoder as E3, metric
    prob = cv2.imread(a["prob"], cv2.IMREAD_GRAYSCALE); img = cv2.cvtColor(cv2.imread(a["img"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    sol = pd.DataFrame({"id": [a["id"]], "curves": [a["gt"]], "zone": [a["zone"]], "Usage": ["Public"]}); rows = []
    for g, P in enumerate(a["grid"]):
        try:
            ch = E3.curves_from_prob(prob, img, **P)
            d = metric.score_per_well(sol, pd.DataFrame({"id": [a["id"]], "curves": [json.dumps(ch[:300])]}), "id", details=True)[a["id"]]
            rows.append(dict(id=a["id"], g=g, score=d[0], missed=d[2], spurious=d[3], n=len(ch)))
        except Exception as e: rows.append(dict(id=a["id"], g=g, score=float("nan"), err=repr(e)[:200]))
    return rows
''')
GRID = [dict(MIN_TRACK=mt, ACCEPT=ac, DX_BASE=dx) for mt in (400, 800, 1200, 1600) for ac in (8.0, 12.0) for dx in (15.0, 40.0, 60.0, 90.0, 120.0)]
GT_READS = ("top5", "argmax", "top5@0.08")                              # [E21-gtg] GT-guide check: E20 best readout, ECG 5th argmax, E20 cut
READS = [r + c + d for r in ("top5", "top10", "argmax") for c in ("", "@0.02", "@0.04", "@0.06", "@0.08", "@0.12", "@0.16") for d in ("", "~8", "~16", "~32")]   # [E21-dev] D guess grid
def _gt_of(ids):
    G = {}
    for _p in sorted(set(E19_SPLIT[E19_SPLIT.id.isin(ids)].part)):
        _d = pd.read_csv(find(f"train_curves_{_p}.csv"), dtype={"id": str}); _d = _d[_d.id.isin(ids)]
        for r in _d.itertuples(): G[r.id] = (r.curves, r.zone)
    return G
def _img(path):
    X = cv2.imread(path, cv2.IMREAD_COLOR)                                   # [E19-io] same reader as training
    return cv2.cvtColor(X, cv2.COLOR_BGR2RGB) if X is not None else np.asarray(Image.open(path).convert("RGB"))
SELW = E19_SPLIT[E19_SPLIT.split == "SEL"].sort_values("id").reset_index(drop=True)
if E21_SEL_N: SELW = SELW.head(E21_SEL_N)
SGT = _gt_of(set(SELW.id)); SELW = SELW[SELW.id.isin(SGT)].reset_index(drop=True)
os.makedirs("selmaps", exist_ok=True)
_pool = _mp.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1)); _jobs = []; t0 = time.time()
_paths = [os.getcwd(), os.path.dirname(find("metric.py")), os.path.dirname(os.path.abspath(E3.__file__))]
for n, w in enumerate(SELW.itertuples()):                               # A) maps on GPU, grid decode in the pool
    if time.time() - T_START > E21_GUARD_H * 3600 * 0.45: print(f"WARNING [E21-sel] map guard after {n} wells", flush=True); break
    path = f"{find('train_images_' + w.part)}/{w.id}.tif"
    try: prob = ink_map(_img(path), NET_FN)
    except Exception as e: print(f"  {w.id} map FAILED {repr(e)[:200]}", flush=True); continue
    cv2.imwrite(f"selmaps/{w.id}.png", prob)
    _jobs.append(_pool.apply_async(__import__("e21_selwork").work,
                 (dict(id=w.id, prob=f"selmaps/{w.id}.png", img=path, gt=SGT[w.id][0], zone=SGT[w.id][1], grid=GRID, paths=_paths),)))
    if n % 20 == 0: print(f"  sel map {n + 1}/{len(SELW)} | {(time.time() - t0) / 60:.1f} min", flush=True)
GR = []
for j in _jobs:
    try: GR += j.get(timeout=max(60, E21_GUARD_H * 3600 * 0.6 - (time.time() - T_START)))
    except Exception as e: print(f"  decode job failed {repr(e)[:200]}", flush=True)
_pool.terminate()
GR = pd.DataFrame(GR); GR.to_csv("e21_sel_grid.csv", index=False)
_w = GR.groupby("id").score.apply(lambda s: s.notna().all()); _ok = set(_w[_w].index)     # same wells for every grid point
GM = GR[GR.id.isin(_ok)].groupby("g").score.mean()
for g in GM.sort_values(ascending=False).index[:8]: print(f"  [E21-sel] grid {g} {GRID[g]}: SEL {GM[g]:.4f}", flush=True)
_e3d = GRID.index(dict(MIN_TRACK=400, ACCEPT=8.0, DX_BASE=15.0)); _e6 = GRID.index(dict(MIN_TRACK=1200, ACCEPT=12.0, DX_BASE=90.0))
BEST = GRID[int(GM.idxmax())]
print(f"[E21-sel] A) guide decoder on {len(_ok)} SEL wells: best {BEST} {GM.max():.4f} | E3 default {GM[_e3d]:.4f} | old E6_FINAL {GM[_e6]:.4f}", flush=True)
RR = []; t0 = time.time()                                                # B) tracer readouts on the chosen guides
for n, w in enumerate(SELW[SELW.id.isin(_ok)].itertuples()):
    if time.time() - T_START > E21_GUARD_H * 3600: print(f"WARNING [E21-sel] readout guard after {n} wells", flush=True); break
    path = f"{find('train_images_' + w.part)}/{w.id}.tif"
    try:
        image = _img(path); prob = cv2.imread(f"selmaps/{w.id}.png", cv2.IMREAD_GRAYSCALE)
        tr = trace_well(image, E3.curves_from_prob(prob, image, **BEST), NET_FN, kinds=tuple(READS))
        trg = trace_well(image, json.loads(SGT[w.id][0]), NET_FN, kinds=GT_READS)   # [E21-gtg] same tracer, GT guides: cost of E3 guides
    except Exception as e: print(f"  {w.id} trace FAILED {repr(e)[:200]}", flush=True); continue
    sol = pd.DataFrame({"id": [w.id], "curves": [SGT[w.id][0]], "zone": [SGT[w.id][1]], "Usage": ["Public"]}); row = dict(id=w.id)
    for k in READS:
        try: row[k] = metric.score_per_well(sol, pd.DataFrame({"id": [w.id], "curves": [json.dumps(tr[k][:300])]}), "id", details=True)[w.id][0]
        except Exception as e: row[k] = float("nan")
    for k in GT_READS:
        try: row["gtguide_" + k] = metric.score_per_well(sol, pd.DataFrame({"id": [w.id], "curves": [json.dumps(trg[k][:300])]}), "id", details=True)[w.id][0]
        except Exception as e: row["gtguide_" + k] = float("nan")
    RR.append(row)
    if n % 20 == 0: print(f"  sel trace {n + 1} | {(time.time() - t0) / 60:.1f} min", flush=True); pd.DataFrame(RR).to_csv("e21_sel_readout.csv", index=False)
RR = pd.DataFrame(RR).dropna(subset=READS); RR.to_csv("e21_sel_readout.csv", index=False)
RM = RR[READS].mean().sort_values(ascending=False); READ = RM.index[0]
print("[E21-sel] B) readouts on", len(RR), "SEL wells:\n", RM.round(4).to_string(), flush=True)
for k in GT_READS:                                                       # [E21-gtg] gap = guide loss of E3 (same wells, same tracer)
    print(f"[E21-gtg] {k}: E3 guides {RR[k].mean():.4f} | GT guides {RR['gtguide_' + k].mean():.4f} | gap {RR['gtguide_' + k].mean() - RR[k].mean():+.4f}", flush=True)
_base = float(GR[GR.id.isin(set(RR.id)) & (GR.g == GRID.index(BEST))].score.mean())
CHOICE = dict(decoder=BEST, readout=READ, sel_wells_A=len(_ok), sel_wells_B=len(RR), sel_baseline=_base, sel_readout=float(RM.iloc[0]), sel_gtguide={k: float(RR["gtguide_" + k].mean()) for k in GT_READS}, ckpt=E21_CKPT)
json.dump(CHOICE, open("e21_choice.json", "w"), indent=1, default=float)
print(f"[E21-sel] CHOICE {CHOICE} | SEL tracer - baseline {RM.iloc[0] - _base:+.4f}", flush=True)
"""

TR = open(HERE + "e21_tracer.py", encoding="utf-8").read()
cells = [md(f"# E21 E19 tracer inference{' (CPU smoke)' if CPU else ''}: aux ink map -> E3 guides (baseline) -> per-curve tracer -> Curve-PQ on DEV / CONFIRM -> test\n"),
         code(S(2)), code(S(4)), code(S(6)), code(net_cell), code(ENV), code("import cv2\n" + TR), code(WEIGHTS)]
cells += {"sel": [code(SEL)], "sel-dry": [code(SEL)], "infer": [code(VAL), code(TEST)], "cpu-smoke": [code(SEL), code(VAL), code(TEST)]}[MODE]
nb = dict(src); nb["cells"] = cells
os.makedirs(HERE + SLUG, exist_ok=True)
json.dump(nb, open(HERE + f"{SLUG}/{SLUG}.ipynb", "w", encoding="utf-8"), indent=1)
md_ = dict(id=f"foysalemonshanto/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", language="python", kernel_type="notebook", is_private=True,
           enable_gpu=not CPU, enable_internet=True, dataset_sources=["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"],
           competition_sources=[], kernel_sources={"sel": ["foysalemonshanto/rogii2-e19-train"], "sel-dry": ["foysalemonshanto/rogii2-e19-train"], "infer": ["foysalemonshanto/rogii2-e19-train", "foysalemonshanto/rogii2-e21-sel"], "cpu-smoke": []}[MODE])
if not CPU: md_["machine_shape"] = "NvidiaTeslaT4"
json.dump(md_, open(HERE + f"{SLUG}/kernel-metadata.json", "w"), indent=1)
print("built", SLUG, len(cells), "cells")
