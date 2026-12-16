"""E23 chain: TIFF -> capture NPZ (part A) -> final curves (part B), for test or training wells. The author's modules run unchanged.

Part A  stages 1-9 of work/pub8545/STAGE_MAP.md section 5, one process per stage (several stages use the same module names)
        -> cap/<id>.npz in the format of x_editors/infer.py. Profile columns 66-120 and links are 0 (no released code), missing83 = 1.
Part B  finish(capture, fill=None): fill hook -> Ensemble.decide() -> stage 11 on its FIRST return value -> geometry -> join_interruptions.
Verify  (test wells only) every stage is also fed with the published inputs, so an adapter error is not confused with an upstream difference:
        tf = published rows in, pubgraph = published graph + our views in, tiff = everything from the TIFF.

Env: E23_IDS (comma list or a file with ids), E23_DEVICE cpu|cuda, E23_PROCS (parallel processes of the CPU stages), E23_VERIFY 1|0, E23_SKIP (stages),
     E23_SECOND=fp16 (verification: a second pass that emulates the author's T4 float16 autocast on the CPU, output in fp16/)
Output: cap/ final/ cache/maps cache/views cache/graphs timing.csv, and with E23_VERIFY=1 e23_chain_check.csv + e23_chain_final.csv
"""
import os, sys, json, time, gzip, zipfile, hashlib, subprocess
from pathlib import Path
ROOT, OUT = Path(os.environ.get("E23_IN", "/kaggle/input")), Path(os.environ.get("E23_OUT", "/kaggle/working"))
T, ME, CORES, WIN = Path(os.environ.get("E23_TMP", "/tmp/e23")), Path(__file__).resolve(), os.cpu_count() or 1, 1600
DET, CK, ENG, LIB, WT = T / "det", T / "ck", T / "engine", T / "libs", T / "det" / "weights"
MAPS, VIEWS, GRAPHS, CAP, FIN = OUT / "cache/maps", OUT / "cache/views", OUT / "cache/graphs", OUT / "cap", OUT / "final"
CELL_SHA = "415457c6a7b0a25e73157ecad7f2e12f0c107d49c92e4000b9f141c572df8e64"      # Makumi's graph cell, pinned by the author
#        stage: (module folder, uses the network device)
STAGES = {"maps": ("01_graph", True), "fields": ("02_fields", False), "seeds": ("03_seeds", False), "sector": ("04_sector", True), "views": ("05_detectors", True),
          "rows": ("06_features", False), "strips": ("07_strips", False), "reader": ("08_reader", True), "search": ("09_search", True), "density": ("10_density", False),
          "pack": (None, False), "finish": ("engine", False), "check": (None, False)}
sha = lambda b: hashlib.sha256(b).hexdigest()
dumps = lambda c: json.dumps(c, separators=(",", ":"), allow_nan=False).encode()
def put(w, tag, curves): (GRAPHS / f"{w}_{tag}.json.gz").write_bytes(gzip.compress(dumps(curves), 2, mtime=0))
def get(w, tag): return json.loads(gzip.decompress((GRAPHS / f"{w}_{tag}.json.gz").read_bytes()))
def pub(w):
    import numpy as np
    with np.load(T / "pub" / f"{w}.npz", allow_pickle=False) as z: return dict(z)

# ================================================================ driver
def locate(ids):
    """files by name and image folders, without listing the large image folders"""
    names = {"metric.py", "model.pt", "editors.bin", "checkpoints.bin", "detectors.bin", "runtime.bin"}; f, dirs = {}, []
    for d, sub, fs in os.walk(ROOT):
        for n in names.intersection(fs): f.setdefault(n, []).append(Path(d) / n)
        dirs += [Path(d) / s for s in sub if s.startswith(("test_images_", "train_images_"))]
        sub[:] = [s for s in sub if not s.startswith(("test_images_", "train_images_", "train_masks_")) and s != "valdump"]
    for n in names - {"metric.py"}: assert len(f.get(n, [])) == 1, (n, f.get(n))
    assert len({sha(p.read_bytes()) for p in f["metric.py"]}) == 1, f["metric.py"]
    img = {}
    for w in ids:
        h = [d / f"{w}.tif" for d in dirs if (d / f"{w}.tif").exists()]; assert len(h) == 1, (w, h); img[w] = h[0]
    return {n: str(p[0]) for n, p in f.items()}, img
def unpack(f, d):
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(f) as z:
        for e in z.namelist(): assert (d / e).resolve().is_relative_to(d.resolve()), e
        z.extractall(d)
def driver():
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; t0 = time.time(); s = os.environ["E23_IDS"]; s = Path(s).read_text() if os.path.exists(s) else s; ids = [w for w in s.replace(",", " ").split() if w]
    dev, procs, verify = os.environ.get("E23_DEVICE", "cpu"), int(os.environ.get("E23_PROCS", 1)), os.environ.get("E23_VERIFY", "0") == "1"
    F, img = locate(ids); data = Path(F["editors.bin"]).parent
    for d in (MAPS, VIEWS, GRAPHS, CAP, FIN, T / "rows", T / "strips", T / "q", T / "pub", T / "timing", T / "fin"): d.mkdir(parents=True, exist_ok=True)
    unpack(F["detectors.bin"], DET); unpack(F["checkpoints.bin"], CK); unpack(F["editors.bin"], ENG); unpack(F["runtime.bin"], T / "pk")
    if sys.version_info[:2] == (3, 13): subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile", "--target", str(LIB), *map(str, sorted((T / "pk").glob("*.whl")))], check=True)
    cell = (ME.parent / "graph_cell.txt").read_text(encoding="utf-8"); assert sha(cell.encode()) == CELL_SHA, "graph cell"
    for d in ("01_graph", "02_fields", "03_seeds"): (DET / d / "graph.ipynb").write_text(json.dumps({"cells": [{"cell_type": "code", "source": cell}]}))
    (DET / "01_graph" / "protocol.json").write_text('{"dev_ids": []}')                # read at import by network.py, only used by its main()
    wells = {}
    for w in ids:
        with Image.open(img[w]) as im: wells[w] = dict(path=str(img[w]), W=im.width, H=im.height, mode=im.mode, windows=len(range(0, im.height, WIN)))
        print(w, wells[w], flush=True)
    if verify:
        idx, ref = json.loads((data / "index.json").read_text()), json.loads((ENG / "reference.json").read_text()); need = set(ids)
        for p in sorted(data.glob("features-*.bin")):
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if Path(n).stem in need: b = z.read(n); assert sha(b) == idx[Path(n).stem]; (T / "pub" / f"{Path(n).stem}.npz").write_bytes(b); need.discard(Path(n).stem)
        assert not need, need
        for w in ids: assert (ref[w]["mode"], ref[w]["width"], ref[w]["height"]) == (wells[w]["mode"], wells[w]["W"], wells[w]["H"]); wells[w]["expected"] = ref[w]["expected"]
    (T / "job.json").write_text(json.dumps(dict(ids=ids, wells=wells, files=F, data=str(data), device=dev, procs=procs, verify=verify)))
    n_gpu = 0
    if dev == "cuda":
        import torch
        n_gpu = torch.cuda.device_count(); assert n_gpu, "no GPU"
    skip = set(os.environ.get("E23_SKIP", "").split(","))
    for name, (_, net) in STAGES.items():
        if name in skip or (name == "check" and not verify): continue
        n = min(len(ids), n_gpu if (net and n_gpu) else (1 if name in ("pack", "finish", "check") else procs)); t = time.time(); P = []
        for k in range(n):
            e = dict(os.environ, E23_THREADS=str(max(1, CORES // n)))
            if net and n_gpu: e["CUDA_VISIBLE_DEVICES"] = str(k)
            if name == "finish": e.update(PYTHONPATH=str(LIB), E23_THREADS="1"); e.update({v: "1" for v in ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
            P.append(subprocess.Popen([sys.executable, "-u", str(ME), "stage", name, str(k), str(n)], env=e))
        rc = [p.wait() for p in P]; print(f"== {name}: {time.time() - t:.0f} s, {n} process(es), exit {rc} | total {(time.time() - t0) / 60:.1f} min", flush=True); assert not any(rc), name
    import csv
    R = [json.loads(l) for p in sorted((T / "timing").glob("*.jsonl")) for l in p.read_text().splitlines()]; order = {s: i for i, s in enumerate(STAGES)}
    with open(OUT / "timing.csv", "w", newline="") as f: q = csv.DictWriter(f, list(R[0])); q.writeheader(); q.writerows(sorted(R, key=lambda r: (r["id"], order[r["stage"]], r["step"])))
    print(f"DONE {len(ids)} wells, {(time.time() - t0) / 60:.1f} min", flush=True)
    if os.environ.get("E23_SECOND") == "fp16": print("\n######## second pass: float16 autocast emulated on the CPU", flush=True); subprocess.run([sys.executable, "-u", str(ME)], env=dict(os.environ, E23_SECOND="", E23_FP16="1", E23_OUT=str(OUT / "fp16"), E23_TMP=str(T) + "_fp16"), check=True)

# ================================================================ stages (children)
class Clock:
    def __init__(s, J, name, k, dev): s.J, s.name, s.f, s.dev = J, name, T / "timing" / f"{name}-{k}.jsonl", dev
    def __call__(s, w, step, t, **kw):
        m = s.J["wells"][w]; r = dict(id=w, stage=s.name, step=step, sec=round(time.time() - t, 2), device=s.dev, threads=int(os.environ.get("E23_THREADS", CORES)), width=m["W"], height=m["H"], mode=m["mode"], windows=m["windows"], cands=kw.get("cands", ""))
        with open(s.f, "a") as f: f.write(json.dumps(r) + "\n")
        print(f"  {s.name}/{step} {w} {r['sec']} s", flush=True)
def threads():
    import torch
    torch.set_num_threads(int(os.environ.get("E23_THREADS", CORES))); return torch
def params(): return json.loads((DET / "parameters.json").read_text())
def amp(net):
    """Verification only (E23_FP16=1): CUDA float16 autocast on a CPU. Tensors get the dtypes CUDA autocast gives them; a float16 result is computed in float32 and rounded once."""
    if os.environ.get("E23_FP16") != "1": return net
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_map, tree_leaves
    ROUND = {"conv1d", "conv2d", "convolution", "_convolution", "mkldnn_convolution", "mm", "bmm", "addmm", "baddbmm", "matmul", "linear", "scaled_dot_product_attention", "_scaled_dot_product_flash_attention_for_cpu", "batch_norm", "native_batch_norm", "_batch_norm_impl_index"}
    FULL = ("upsample_", "layer_norm", "native_layer_norm", "group_norm", "native_group_norm", "softmax", "_softmax", "log_softmax", "_log_softmax")       # CUDA autocast runs these in float32
    half = lambda t: isinstance(t, torch.Tensor) and t.dtype == torch.float16; up = lambda t: t.float() if half(t) else t; dn = lambda t: t.half() if isinstance(t, torch.Tensor) and t.dtype == torch.float32 else t
    class Mode(TorchDispatchMode):
        def __torch_dispatch__(s, f, types, a=(), k=None):
            k = k or {}; n = f._schema.name.split("::")[1]
            if not any(half(t) for t in tree_leaves((a, k))): return f(*a, **k)
            if n in ROUND: return tree_map(dn, f(*tree_map(up, a), **tree_map(up, k)))
            if n.startswith(FULL): return f(*tree_map(up, a), **tree_map(up, k))
            try: return f(*a, **k)
            except RuntimeError: return tree_map(dn, f(*tree_map(up, a), **tree_map(up, k)))      # op without a float16 CPU kernel
    class Net(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, *a):
            with torch.autocast("cpu", dtype=torch.float16), Mode(): return s.m(*a)
    return Net(net).eval()
def opened(m):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; return Image.open(m["path"])

def s_maps(J, ids, dev, clock):
    import numpy as np; threads()
    from network import fields
    from research.embedding_inference import load_embedding_checkpoint
    net = load_embedding_checkpoint(J["files"]["model.pt"], dev, json.loads((DET / "01_graph/research/embedding_validity.json").read_text()))     # checks the SHA of model.pt
    net = amp(net)
    for w in ids:
        t = time.time()
        with opened(J["wells"][w]) as im: prob, (y, x, e) = fields(net, im, dev)
        clock(w, "encoder", t); np.savez_compressed(MAPS / f"{w}.npz", prob=prob, y=y, x=x, e=e)

def scales():
    import numpy as np
    s = params()["scale"]; return np.array(s["mean"], np.float32), np.array(s["scale"], np.float32)
def s_fields(J, ids, dev, clock):
    import joblib, metric, large
    large.STATE["paths"] = {"fields.pt": WT / "fields.pt"}; large.init(); threads()
    from decoder import slab_curves
    from field_inference import trace
    from research.embedding_graph import load_embedding_graph
    H = DET / "02_fields"; graph = load_embedding_graph(H / "graph.ipynb", parallel_guard=True); rk, wm = (json.loads((H / "research" / n).read_text()) for n in ("embedding_validity.json", "window_validity.json"))
    sel, ed = joblib.load(WT / "selector.joblib"), joblib.load(WT / "field-edits.joblib"); assert tuple(ed["policy"]) == (.03, 1) and ed["field_checkpoint"] == large.CHECK; mean, scale = scales()
    for w in ids:
        t = time.time(); nat = large.NativeFields(MAPS / f"{w}.npz"); put(w, "1slab", slab_curves(nat.prob, (nat.y, nat.x, nat.embedding), graph, metric, rk, wm)); clock(w, "slab", t)
        t = time.time()
        with opened(J["wells"][w]) as im: old, new, _ = trace(im, nat, get(w, "1slab"), metric, sel, ed, mean, scale, graph=graph)
        put(w, "1select", old); put(w, "2fields", new); clock(w, "select+edits", t)

def s_seeds(J, ids, dev, clock):
    import joblib, metric, fit_selection as engine, seed_evaluate
    engine.STATE["paths"] = {"head.pt": WT / "head.pt"}; engine.large.STATE["paths"] = {"fields.pt": WT / "fields.pt"}; engine.initializer(); threads()
    rk = joblib.load(WT / "seed-ranker.joblib"); assert tuple(rk["policy"]) == (.03, 3) and rk["seed_sha256"] == engine.WEIGHT; mean, scale = scales()
    for w in ids:
        t = time.time(); nat = engine.large.NativeFields(MAPS / f"{w}.npz")
        with opened(J["wells"][w]) as im: res, _ = seed_evaluate.trace(im, nat, get(w, "2fields"), metric, rk, mean, scale)
        put(w, "3seeds", res); clock(w, "seeds", t)

def s_sector(J, ids, dev, clock):
    import metric; threads()
    from evaluate import load_model
    from inference import detect, sensor_paths, replace
    net = amp(load_model(CK / "sensor.pt", dev)); pol = params()["04_sector"]["policy"]
    for w in ids:
        t = time.time(); m = J["wells"][w]
        with opened(m) as im: data = detect(net, im)
        g = sensor_paths(data, m["W"], m["H"], *pol); old = get(w, "3seeds"); put(w, "4combined", replace(old, g, metric)[0] if g else old); clock(w, "sector", t)

PARTS = ("x", "meta", "count", "ink")
def s_views(J, ids, dev, clock):
    import numpy as np; torch = threads()
    from view_cache import collect, load_model
    from trajectory import WholeTracer
    from model import MultiTrace
    d = torch.device(dev); full, local = amp(load_model(WholeTracer, CK / "chart.pt", d)), amp(load_model(MultiTrace, CK / "local.pt", d))
    for k, w in enumerate(ids):
        t = time.time()
        with opened(J["wells"][w]) as im: r = collect(full, local, im, d, check=k == 0)
        clock(w, "detectors", t); np.savez_compressed(VIEWS / f"{w}.npz", tops=np.array(list(r), np.int32), **{f"{y}_{f}_{n}": a for y, v in r.items() for f in (0, 1) for n, a in zip(PARTS, v[f])})
def load_views(w):
    import numpy as np
    with np.load(VIEWS / f"{w}.npz", allow_pickle=False) as z: return {int(y): tuple(tuple(z[f"{int(y)}_{f}_{n}"] for n in PARTS) for f in (0, 1)) for y in z["tops"]}

def s_rows(J, ids, dev, clock):
    import joblib, metric, numpy as np, lightgbm as lgb
    from joint import windows
    from residual import existing
    from utility import revise
    from observations import evidence, describe_print
    from export_queries import export_queries, restore_queries
    from line_choice import features
    from trim_predict import Forest
    dual = joblib.load(CK / "dual-model.joblib"); P = params(); assert list(dual["choice"]) == P["dual"], dual["choice"]
    trim, pay = Forest(WT / "trim-model.npz"), [lgb.Booster(model_file=str(ENG / "weights/payoff" / f"{k}.txt")) for k in ("gain", "risk")]
    vote = lambda b: existing(b, dual["model"], dual["choice"], trim, P["trim"])
    def build(original, views, m, im):
        _, blocks = windows(original, views, metric, m["W"], m["H"], m["mode"]); v = vote(blocks); keep = revise(blocks, v, pay)
        return export_queries([evidence(*r, im) for r in zip(blocks, v, keep, strict=True)], blocks, v)
    for w in ids:
        t = time.time(); m = J["wells"][w]; views = load_views(w)
        with opened(m) as im:
            L = build(get(w, "4combined"), views, m, im); joblib.dump(L, T / "rows" / f"own_{w}.joblib"); clock(w, "table+print", t, cands=sum(len(r["grid"]) for r in L))
            if not J["verify"]: continue
            C = pub(w); joblib.dump(build(json.loads(C["graph"].tobytes()), views, m, im), T / "rows" / f"pubgraph_{w}.joblib")
            Q = [dict(top=int(y), base=C[f"{i}_base"].tolist(), grid=C[f"{i}_grid"], overlap=C[f"{i}_overlap"].astype(np.float16), query=dict({k: C[f"{i}_{k}"] for k in ("x", "actions", "overlap", "forecast", "rejection")}, global_ids=C[f"{i}_global_ids"].tolist())) for i, y in enumerate(C["tops"])]
            blocks, states = restore_queries(Q); again = vote(blocks)                  # forecast, rejection and base recomputed from the published x
            for r, b, (_, q, rej), v in zip(Q, blocks, states, again, strict=True):
                a, d = np.asarray(b["actions"], int).T; n = len(r["grid"]); best, vic = np.full(n, -1.), np.full(n, -1.); np.maximum.at(best, a[a >= 0], q[a >= 0]); np.maximum.at(vic, d[d >= 0], q[d >= 0])
                r["nodes"] = np.column_stack((features(b), q[(a < 0) | (d < 0)], best, vic, rej)).astype(np.float32)                    # = observations.evidence
                r["print"] = describe_print(np.asarray(im.crop((0, r["top"], im.width, min(r["top"] + WIN, im.height))).convert("RGB")), r["grid"]).astype(np.float16); r["again"] = v
            joblib.dump(Q, T / "rows" / f"tf_{w}.joblib")

def tags(J): return ("own", "tf") if J["verify"] else ("own",)
def s_strips(J, ids, dev, clock):
    import joblib, numpy as np
    from strips import combine
    for w in ids:
        for tag in tags(J):
            t = time.time()
            with opened(J["wells"][w]) as im: d = combine(im, joblib.load(T / "rows" / f"{tag}_{w}.joblib"))
            np.savez(T / "strips" / f"{tag}_{w}.npz", **d)
            if tag == "own": clock(w, "strips", t, cands=len(d["rgb"]))
def quality(J, ids, dev, clock, nets, name, step, dtype):
    import numpy as np, torch
    from inference import estimate
    for w in ids:
        for tag in tags(J):
            with np.load(T / "strips" / f"{tag}_{w}.npz") as z: rgb, geom = z["rgb"], z["geom"]
            t = time.time(); q = estimate(nets, rgb, geom, torch.device(dev)); np.save(T / "q" / f"{name}_{tag}_{w}.npy", q.astype(dtype))
            if tag == "own": clock(w, step, t, cands=len(rgb))
            elif name == "reader": np.save(T / "q" / f"reader1_{tag}_{w}.npy", np.stack([estimate([n], rgb, geom, torch.device(dev)) for n in nets]))     # single nets: which ones did the author average?
def s_reader(J, ids, dev, clock):
    import numpy as np; torch = threads()
    from net import Reader
    N = []
    for k in range(4): n = Reader(); n.load_state_dict(torch.load(CK / f"reader-{k}.pt", map_location="cpu", weights_only=True)); N.append(n.to(dev).eval())
    quality(J, ids, dev, clock, N, "reader", "4 readers", np.float16)
def s_search(J, ids, dev, clock):
    import numpy as np; torch = threads()
    from modules import ModularReader
    N = []
    for k in range(2): n = ModularReader(params()["reader"]); n.load_state_dict(torch.load(CK / f"check{k}-candidate.pt", map_location="cpu", weights_only=True)); N.append(n.to(dev).eval().requires_grad_(False))
    quality(J, ids, dev, clock, N, "fast", "2 tuned readers", np.float32)
def s_density(J, ids, dev, clock):
    import joblib, cv2, numpy as np; torch = threads(); cv2.setNumThreads(1)
    from density import LineDensity
    from inference import fields
    net = LineDensity(); net.load_state_dict(torch.load(CK / "density.pt", weights_only=True, map_location="cpu")); net = net.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    for w in ids:
        m = J["wells"][w]
        for tag in tags(J):
            t = time.time()
            with opened(m) as im: d = fields(im, joblib.load(T / "rows" / f"{tag}_{w}.joblib"), dict(width=m["W"], height=m["H"], mode=m["mode"]), net)
            np.savez(T / "q" / f"mass_{tag}_{w}.npz", x=d["x"], values=d["values"])
            if tag == "own": clock(w, "density", t, cands=len(d["x"]))

def s_pack(J, ids, dev, clock):
    import joblib, numpy as np
    for w in ids:
        L = joblib.load(T / "rows" / f"own_{w}.joblib"); m = J["wells"][w]; c = dict(graph=np.frombuffer(dumps(get(w, "4combined")), np.uint8), tops=np.array([r["top"] for r in L], np.int32))
        for i, r in enumerate(L):
            q, n = r["query"], len(r["grid"])
            c.update({f"{i}_{k}": np.asarray(q[k]) for k in ("actions", "overlap", "x", "forecast", "rejection")}); c[f"{i}_global_ids"] = np.asarray(q["global_ids"], np.int32); c[f"{i}_base"] = np.asarray(r["base"], np.int32); c[f"{i}_grid"] = r["grid"]
            c[f"{i}_profile"] = np.concatenate((r["print"], np.zeros((n, 55), r["print"].dtype)), 1); c[f"{i}_links"] = np.zeros((n, 28), np.float32)
        z = np.load(T / "q" / f"mass_own_{w}.npz"); c.update(reader_quality=np.load(T / "q" / f"reader_own_{w}.npy"), fast_quality=np.load(T / "q" / f"fast_own_{w}.npy"), mass_x=z["x"], mass_values=z["values"])
        c.update(missing83=np.array(1), well=np.array(w), mode=np.array(m["mode"]), size=np.array([m["W"], m["H"]])); np.savez_compressed(CAP / f"{w}.npz", **c)

def per_curve(x, actions):
    """81 descriptor columns of every candidate (column 0 = source -1 / 0 / 1, column 1 = depth direction), as line_choice.features reads them"""
    import numpy as np
    a = np.asarray(actions, int); one = (a[:, 0] < 0) | (a[:, 1] < 0); v = x[one]; return np.where((a[one, 0] >= 0)[:, None], v[:, 103:184], v[:, 22:103])

# ================================================================ part B
class Finisher:
    """finish(capture, fill=None). capture: dict of cap/<id>.npz (or of a published capture plus well / mode / size)."""
    def __init__(s, J):
        for p in (str(DET / "11_detail"), str(ENG)):
            if p not in sys.path: sys.path.insert(0, p)
        import infer, pipeline, geometry, metric, torch, dispatch, patches, refine                                   # x_editors + stage 11: no name clash
        s.i, s.p, s.g, s.m, s.d, s.x, s.J = infer, pipeline, geometry, metric, dispatch, patches, J; s.ens = infer.Ensemble()
        s.head = refine.CurveHead(True).eval(); s.head.load_state_dict(torch.load(CK / "native-2000.pt", map_location="cpu", weights_only=True))
    def __call__(s, cap, fill=None, use_detail=False):
        c = fill(dict(cap)) if fill else cap; w, mode, size = str(c["well"]), str(c["mode"]), tuple(int(v) for v in c["size"]); parent = json.loads(c["graph"].tobytes()); parsed = s.m._parse_curves(parent, ValueError, w); raw, prof, links = [], {}, {}
        for i, top in enumerate(c["tops"]):                                                                          # = infer.decode
            g = lambda n: c[f"{i}_{n}"]; y = int(top); q = {k: g(k) for k in ("actions", "overlap", "x", "forecast", "rejection")}; q["global_ids"] = g("global_ids").tolist()
            raw.append(dict(top=y, base=g("base").tolist(), grid=g("grid"), query=q)); prof[y] = g("profile"); links[y] = c.get(f"{i}_links")
        blocks, states = s.p.restore_queries(raw); rows = s.p.build_records(blocks, states, s.ens.payoff)
        for r, q in zip(rows, raw, strict=True): r["grid"] = q["grid"]
        first, final = s.ens.decide(w, mode, rows, prof, links, s.i.Observations(c, rows)); t = time.time()
        if use_detail: f = {k: c["detail_" + k] for k in ("shift", "support")}
        else:
            with opened(s.J["wells"][w]) as im: rec = [s.x.extract(im, r, ids) for r, ids in zip(rows, first, strict=True) if ids]
            dx, sup, _ = s.d.inference(rec, s.head); f = dict(shift=dx, support=sup)
        td = time.time() - t; out = s.g.reconstruct(parent, parsed, rows, blocks, first, final, size, s.ens.align, s.m, s.p.paths, 52, f, "half"); curves, _ = s.g.join_interruptions(out, 28, 9., 2.8)
        return dict(curves=curves, sha=sha(dumps(curves)), first=first, final=final, detail=f, detail_sec=td)
def fill_published(w, log):
    """verification only: the 83 columns of the published capture, row by row when the window is the same, else from the closest row of the same source"""
    import numpy as np
    P = pub(w); at = {int(y): i for i, y in enumerate(P["tops"])}
    def fill(c):
        for i, y in enumerate(c["tops"]):
            j = at.get(int(y)); G = c[f"{i}_grid"]; n = len(G); A, B = c[f"{i}_profile"].copy(), c[f"{i}_links"].copy()
            if j is not None and np.array_equal(P[f"{j}_grid"], G): A[:, 66:] = P[f"{j}_profile"][:, 66:]; B = P[f"{j}_links"].copy() if f"{j}_links" in P else B; log["same"] += 1
            elif j is not None and len(P[f"{j}_grid"]):
                H = P[f"{j}_grid"].astype(np.int32); D = np.where((G[:, None] >= 0) & (H[None] >= 0), np.minimum(np.abs(G[:, None].astype(np.int32) - H[None]), 50), np.where((G[:, None] >= 0) | (H[None] >= 0), 50, 0)).mean(2)
                a, b = per_curve(c[f"{i}_x"], c[f"{i}_actions"])[:, :2], per_curve(P[f"{j}_x"], P[f"{j}_actions"])[:, :2]; k = (D + 1000 * (a[:, None] != b[None]).any(2)).argmin(1)
                A[:, 66:] = P[f"{j}_profile"][k, 66:]; B = P[f"{j}_links"][k].copy() if f"{j}_links" in P else B; log["nearest"] += 1
            c[f"{i}_profile"], c[f"{i}_links"] = A, B
        return c
    return fill
def s_finish(J, ids, dev, clock):
    import numpy as np, csv
    fin = Finisher(J); R = []
    for w in ids:
        with np.load(CAP / f"{w}.npz", allow_pickle=False) as z: own = dict(z)
        t = time.time(); r = fin(own); clock(w, "editors+geometry", t); (FIN / f"{w}.json.gz").write_bytes(gzip.compress(dumps(r["curves"]), 2, mtime=0)); np.savez_compressed(FIN / f"{w}_sets.npz", first=np.array(json.dumps(r["first"])), final=np.array(json.dumps(r["final"])), shift=r["detail"]["shift"], support=r["detail"]["support"])
        if not J["verify"]: continue
        P = dict(pub(w), well=np.array(w), mode=np.array(J["wells"][w]["mode"]), size=np.array([J["wells"][w]["W"], J["wells"][w]["H"]])); exp = J["wells"][w]["expected"]; log = dict(same=0, nearest=0)
        a = fin(P, use_detail=True); b = fin(P); c = fin(own, fill=fill_published(w, log)); np.savez(T / "q" / f"detail_tf_{w}.npz", **b["detail"])
        for j, (n, q) in enumerate((("published capture, published detail", a), ("published capture, our stage 11", b), ("our capture (TIFF), published 83 columns", c), ("our capture (TIFF), 83 columns = 0", r))):
            (T / "fin" / f"{w}_{j}.json").write_bytes(dumps(q["curves"])); R.append(dict(id=w, run=n, hash_ok=int(q["sha"] == exp), curves=len(q["curves"]), kept=sum(map(len, q["final"])), windows_83_same=log["same"] if j == 2 else "", windows_83_nearest=log["nearest"] if j == 2 else "", file=f"{w}_{j}.json"))
    if R:
        with open(T / "fin" / "runs.csv", "w", newline="") as f: q = csv.DictWriter(f, list(R[0])); q.writeheader(); q.writerows(R)

# ================================================================ verification table
XG = {"global": (0, 20), "flags": (20, 22), "relation": (184, 193), "prevalence": (193, 217), "continuity": (217, 257)}
CG = {"source": (0, 1), "meta": (1, 10), "geometry": (10, 25), "ink whole": (25, 32), "ink local": (32, 39), "consensus": (39, 81)}
def s_check(J, ids, dev, clock):
    import joblib, metric, csv, itertools, numpy as np, pandas as pd
    R = []
    def add(w, test, key, pairs, note=""):
        """pairs = [(ours, published)] over the windows; exact share over the elements of the pairs with equal shape, after casting ours to the published dtype"""
        n = ok = bad = 0; mx = 0.0; s = 0.0; da, db = set(), set()
        for a, b in pairs:
            a, b = np.asarray(a), np.asarray(b); da.add(str(a.dtype)); db.add(str(b.dtype))
            if a.shape != b.shape: bad += 1; continue
            if not a.size: continue
            c = a.astype(b.dtype); d = np.abs(c.astype(np.float64) - b.astype(np.float64)); n += a.size; ok += int((c == b).sum()); mx = max(mx, float(np.nanmax(d))); s += float(np.nansum(d))
        R.append(dict(id=w, test=test, key=key, elements=n, exact_share=round(ok / n, 6) if n else "", max_abs=mx if n else "", mean_abs=s / n if n else "", arrays=len(pairs), shape_mismatch=bad, dtype_ours="/".join(sorted(da)), dtype_published="/".join(sorted(db)), note=note))
    for w in ids:
        m = J["wells"][w]; P = pub(w); I = range(len(P["tops"])); p = lambda k: [P[f"{i}_{k}"] for i in I]; off = np.cumsum([0] + [len(g) for g in p("grid")])
        # ---- tf: published rows in
        Q = joblib.load(T / "rows" / f"tf_{w}.joblib"); add(w, "tf", "{i}_forecast", [(r["again"][1], a) for r, a in zip(Q, p("forecast"))], "from published x"); add(w, "tf", "{i}_rejection", [(r["again"][2], a) for r, a in zip(Q, p("rejection"))], "from published x"); add(w, "tf", "{i}_base", [(r["again"][0], a) for r, a in zip(Q, p("base"))], "from published x")
        add(w, "tf", "{i}_profile 0-65", [(r["print"], a[:, :66]) for r, a in zip(Q, p("profile"))], "from published grid"); add(w, "tf", "reader_quality", [(np.load(T / "q" / f"reader_tf_{w}.npy"), P["reader_quality"])], "mean of 4 readers"); add(w, "tf", "fast_quality", [(np.load(T / "q" / f"fast_tf_{w}.npy"), P["fast_quality"])])
        z = np.load(T / "q" / f"mass_tf_{w}.npz"); add(w, "tf", "mass_x", [(z["x"], P["mass_x"])]); add(w, "tf", "mass_values", [(z["values"], P["mass_values"])]); z = np.load(T / "q" / f"detail_tf_{w}.npz"); add(w, "tf", "detail_shift", [(z["shift"], P["detail_shift"])], "our decide() on the published capture"); add(w, "tf", "detail_support", [(z["support"], P["detail_support"])])
        S = np.load(T / "q" / f"reader1_tf_{w}.npy").astype(np.float64); B = P["reader_quality"].astype(np.float64); sub = [c for k in range(1, 5) for c in itertools.combinations(range(4), k)]; e = [np.abs(S[list(c)].mean(0) - B).max() for c in sub]; k = int(np.argmin(e)); print(w, "reader subset with the smallest max difference:", sub[k], e[k], "| all four:", e[-1], flush=True)
        # ---- pubgraph: published graph + our views in;  tiff: everything from the TIFF
        G0 = json.loads(P["graph"].tobytes()); V0 = vertices(G0); g = dumps(get(w, "4combined")); full = json.dumps([[0, 0, m["W"], m["H"]]])
        for k in ("1slab", "1select", "2fields", "3seeds", "4combined"):                                             # vertex overlap with the published graph after every stage
            c = get(w, k); v = vertices(c); same, every = sum((v & V0).values()), sum((v | V0).values()); ag = metric.score_per_well(pd.DataFrame([dict(id=w, curves=dumps(G0).decode(), zone=full)]), pd.DataFrame([dict(id=w, curves=dumps(c).decode())]), "id", n_jobs=1)[w]
            R.append(dict(id=w, test="tiff", key=f"graph vertices after {k}", elements=sum(V0.values()), exact_share=round(same / every, 6), max_abs="", mean_abs="", arrays=1, shape_mismatch="", dtype_ours="json", dtype_published="json", note=f"curves {len(c)} vs {len(G0)}; vertices {sum(v.values())} vs {sum(V0.values())}; Curve-PQ agreement {ag:.6f}"))
        R.append(dict(id=w, test="tiff", key="graph", elements=len(P["graph"]), exact_share=int(g == P["graph"].tobytes()), max_abs="", mean_abs="", arrays=1, shape_mismatch=int(len(g) != len(P["graph"])), dtype_ours="json", dtype_published="json", note=graph_note(get(w, "4combined"), json.loads(P["graph"].tobytes()), m["H"])))
        for test in ("pubgraph", "own"):
            L = joblib.load(T / "rows" / f"{test}_{w}.joblib"); name = "tiff" if test == "own" else test; at = {r["top"]: r for r in L}; tp = [int(y) for y in P["tops"]]; add(w, name, "tops", [([r["top"] for r in L], P["tops"])]); J2 = [(at[y], i) for i, y in enumerate(tp) if y in at]
            for k in ("actions", "overlap", "forecast", "rejection", "global_ids"): add(w, name, "{i}_" + k, [(np.asarray(r["query"][k]), P[f"{i}_{k}"]) for r, i in J2])
            add(w, name, "{i}_base", [(np.asarray(r["base"]), P[f"{i}_base"]) for r, i in J2]); add(w, name, "{i}_grid", [(r["grid"], P[f"{i}_grid"]) for r, i in J2]); add(w, name, "{i}_profile 0-65", [(r["print"], P[f"{i}_profile"][:, :66]) for r, i in J2]); add(w, name, "{i}_x", [(r["query"]["x"], P[f"{i}_x"]) for r, i in J2])
            for n, (a, b) in XG.items(): add(w, name, f"x: {n}", [(r["query"]["x"][:, a:b], P[f"{i}_x"][:, a:b]) for r, i in J2])
            for n, (a, b) in CG.items(): add(w, name, f"x: curve {n}", [(np.concatenate((r["query"]["x"][:, 22 + a:22 + b], r["query"]["x"][:, 103 + a:103 + b]), 1), np.concatenate((P[f"{i}_x"][:, 22 + a:22 + b], P[f"{i}_x"][:, 103 + a:103 + b]), 1)) for r, i in J2])
            if test == "own":
                with np.load(CAP / f"{w}.npz") as c:
                    for k in ("reader_quality", "fast_quality", "mass_x", "mass_values"): add(w, name, k, [(c[k], P[k])])
        # ---- the detector proposals alone (coordinates, meta, counts), window by window, independent of the graph
        V = load_views(w); C, M, N, cnt, diff = [], [], [], 0, 0
        for i, y in enumerate(P["tops"]):
            x = P[f"{i}_x"]; d = per_curve(x, P[f"{i}_actions"]); N.append((np.concatenate([V[int(y)][f][2] for f in (0, 1)]), x[0, 9:17]))
            for f in (0, 1): s = d[:, 0] == f; C.append((V[int(y)][f][0], P[f"{i}_grid"][s])); M.append((V[int(y)][f][1], d[s, 1:10])); cnt += 1; diff += len(V[int(y)][f][0]) != s.sum()
        add(w, "views", "coordinates", C, f"{diff} of {cnt} window x detector lists have another length"); add(w, "views", "meta", M); add(w, "views", "counts", N)
    pd.DataFrame(R).to_csv(OUT / "e23_chain_check.csv", index=False)
    F = pd.read_csv(T / "fin" / "runs.csv", dtype={"id": str}); full = lambda w: json.dumps([[0, 0, J["wells"][w]["W"], J["wells"][w]["H"]]]); sc = []
    for w, f in zip(F.id, F.file):                                                                                    # agreement with the author's final curves, by the official metric
        ref = (T / "fin" / F.file[(F.id == w) & F.run.str.startswith("published capture, published")].iloc[0]).read_text(); s = metric.score_per_well(pd.DataFrame([dict(id=w, curves=ref, zone=full(w))]), pd.DataFrame([dict(id=w, curves=(T / "fin" / f).read_text())]), "id", n_jobs=1)[w]; sc.append(s)
    F["agreement_with_author_final"] = sc; F.drop(columns="file").to_csv(OUT / "e23_chain_final.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 20, "display.max_colwidth", 110)
    for r in R:
        for k in ("max_abs", "mean_abs"): r[k] = f"{r[k]:.3g}" if r[k] != "" else ""
    A = pd.DataFrame(R); print(A[["id", "test", "key", "elements", "exact_share", "max_abs", "mean_abs", "arrays", "shape_mismatch", "dtype_ours", "dtype_published", "note"]].to_string(index=False)); print(F.drop(columns="file").to_string(index=False), flush=True)
def vertices(c):
    from collections import Counter
    return Counter((float(p[0]), float(p[1])) for l in c for p in l if p is not None)
def graph_note(a, b, H):
    """share of identical curve pieces per 1600-row window (Jaccard), and how many windows are fully identical"""
    def pieces(C):
        o = {}
        for c in C:
            for p in c:
                if p is not None: o.setdefault(int(p[1] // WIN), {}).setdefault(id(c), []).append((float(p[0]), float(p[1])))
        return {k: sorted(tuple(v) for v in d.values()) for k, d in o.items()}
    A, B = pieces(a), pieces(b); same = sum(A.get(k) == B.get(k) for k in set(A) | set(B)); I = U = 0
    for k in set(A) | set(B): x, y = set(A.get(k, [])), set(B.get(k, [])); I += len(x & y); U += len(x | y)
    return f"curves {len(a)} vs {len(b)}; identical windows {same} of {len(set(A) | set(B))}; identical pieces {I} of {U}"

def child(name, k, n):
    J = json.loads((T / "job.json").read_text()); ids = J["ids"][k::n]; folder, net = STAGES[name]; dev = J["device"] if net else "cpu"
    if folder and folder != "engine": sys.path.insert(0, str(DET / folder))
    sys.path.append(str(Path(J["files"]["metric.py"]).parent)); globals()["s_" + name](J, ids, dev, Clock(J, name, k, dev))
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stage": child(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else: driver()
