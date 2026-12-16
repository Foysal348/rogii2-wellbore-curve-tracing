# E23 export (CPU): (A) inventory of the released weights, (B) candidate bank + the kept set after every decision stage, 1,000 test wells.
# Uses the author's infer.py unchanged as a module. The trace repeats Ensemble.decide line by line; every well is checked against the
# author's final row hash, so a wrong trace cannot pass silently.
import os
for v in ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, zipfile, subprocess, tempfile, traceback
from pathlib import Path
ROOT, OUT = Path(os.environ.get("E23_IN", "/kaggle/input")), Path(os.environ.get("E23_OUT", "/kaggle/working")); T0 = time.time(); LIMIT = int(os.environ.get("E23_LIMIT", 0)) or None
def one(n): f = list(ROOT.rglob(n)); assert len(f) == 1, (n, len(f)); return f[0]
W = Path(tempfile.mkdtemp(prefix="e23-"))
def unpack(f, d):
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(f) as z:
        for e in z.namelist(): assert (d / e).resolve().is_relative_to(d.resolve()), e
        z.extractall(d)
    return d
DATA = one("editors.bin").parent; ENG = unpack(DATA / "editors.bin", W / "engine")
if os.environ.get("E23_STAGE") != "child":
    # ---- (A) inventory
    inv = {}
    for nm, f in (("checkpoints.bin", DATA / "checkpoints.bin"), ("detectors.bin", one("detectors.bin")), ("runtime.bin", DATA / "runtime.bin")):
        if not f.exists(): continue
        with zipfile.ZipFile(f) as z: inv[nm] = [(i.filename, i.file_size) for i in z.infolist() if nm != "detectors.bin" or i.filename.startswith("weights/")]
    ck = unpack(DATA / "checkpoints.bin", W / "ck") if (DATA / "checkpoints.bin").exists() else None
    if ck:
        import torch, hashlib
        for p in sorted(x for x in ck.rglob("*") if x.is_file()):
            r = dict(size=p.stat().st_size, sha=hashlib.sha256(p.read_bytes()).hexdigest())
            try:
                s = torch.load(p, map_location="cpu", weights_only=True)
                if isinstance(s, dict):
                    r["top_keys"] = [str(k) for k in list(s)[:12]]; t = s
                    for k in ("state", "model", "state_dict", "net", "weights", "ema"):
                        if isinstance(s.get(k), dict): t = s[k]; r["state_under"] = k; break
                    te = {k: tuple(v.shape) for k, v in t.items() if hasattr(v, "shape")}; r["tensors"] = len(te); r["params"] = int(sum(v.numel() for v in t.values() if hasattr(v, "numel"))); r["first"] = [(k, te[k]) for k in list(te)[:3]]; r["last"] = [(k, te[k]) for k in list(te)[-3:]]
                    r["meta"] = {str(k): (v if isinstance(v, (int, float, str, bool)) else str(type(v))) for k, v in s.items() if k != r.get("state_under") and not hasattr(v, "shape")} if r.get("state_under") else {}
            except Exception as e: r["load"] = f"{type(e).__name__}: {str(e)[:160]}"
            inv.setdefault("checkpoint_detail", {})[str(p.relative_to(ck))] = r; print(p.relative_to(ck), json.dumps(r, default=str)[:700], flush=True)
    json.dump(inv, open(OUT / "inventory.json", "w"), indent=1, default=str)
    # ---- (B) in a child process with the author's package versions
    env = dict(os.environ, E23_STAGE="child")
    if sys.version_info[:2] == (3, 13) and (DATA / "runtime.bin").exists():
        wh = sorted(unpack(DATA / "runtime.bin", W / "pk").glob("*.whl")); lib = W / "libs"
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile", "--target", str(lib), *map(str, wh)], check=True); env["PYTHONPATH"] = str(lib)
    subprocess.run([sys.executable, "-u", os.path.abspath(__file__)], env=env, check=True)
else:
    import numpy as np, multiprocessing as mp
    from types import SimpleNamespace
    sys.path.insert(0, str(ENG)); MP = one("metric.py"); sys.path.insert(0, str(MP.parent))
    import infer, pipeline, field, editor, pricing, rank, geometry, metric
    S = infer.STATE; index = json.loads((DATA / "index.json").read_text()); mem = {}
    for p in DATA.glob("features-*.bin"):
        with zipfile.ZipFile(p) as z: mem.update({Path(k).stem: p.name for k in z.namelist()})
    S.update(model=infer.Ensemble(), source=DATA, metric=metric, index=index, members=mem)
    def trace(m, w, mode, rows, profiles, links, inputs):              # = Ensemble.decide, plus the intermediate sets
        crew = SimpleNamespace(images=m.images, profiles=profiles, chains=links, linker=m.linker)
        after, choices = editor.opinion(crew, w, rows, mode); first = pricing.first_decisions(after, choices, choices, mode, m.models[-1], m)
        initial = editor.prefix(after, choices, first); optical = field.measures(inputs, w, after)
        refined = field.update(SimpleNamespace(reader=inputs.old, net=m.head), w, after, optical); selected = initial
        if first:
            ft = {"optical": optical, "adjusted": refined}; costs = {k: editor.price(after, field.supplement(after, choices, f), first, m.second[k]) for k, f in ft.items()}
            selected = editor.solve(initial, choices, costs, "pictures")
        pr = [dict(r, keep=i, visual=np.column_stack((optical[r["top"]], refined[r["top"]][:, :6])), print=profiles[r["top"]]) for r, i in zip(rows, selected, strict=True)]
        pref = rank.predict_pairs(pr, m.pair, "guarded"); alt = editor.choices(SimpleNamespace(base=m, experts=crew), w, rows, selected, mode); fb = editor.apply(alt, selected, "swap_confirmed")
        final = [a if a != c else b for a, b, c in zip(pref, fb, selected, strict=True)]
        return dict(payoff=[r["keep"] for r in rows], optical=[r["keep"] for r in after], first=initial, second=selected, final=final), optical
    STG = ("base", "payoff", "optical", "first", "second", "final")
    def job(w):
        try:
            t = time.time(); meta = infer.REFERENCE[w]; d = infer.read_capture(w); parent = json.loads(d["graph"].tobytes()); parsed = metric._parse_curves(parent, ValueError, w); raw, prof, links = [], {}, {}
            for i, top in enumerate(d["tops"]):
                g = lambda n: d[f"{i}_{n}"]; y = int(top); q = {k: g(k) for k in ("actions", "overlap", "x", "forecast", "rejection")}; q["global_ids"] = g("global_ids").tolist()
                raw.append(dict(top=y, base=g("base").tolist(), grid=g("grid"), query=q)); prof[y] = g("profile"); links[y] = d.get(f"{i}_links")
            blocks, states = pipeline.restore_queries(raw); rows = pipeline.build_records(blocks, states, S["model"].payoff)
            for r, s in zip(rows, raw, strict=True): r["grid"] = s["grid"]
            sets, opt = trace(S["model"], w, meta["mode"], rows, prof, links, infer.Observations(d, rows)); sets["base"] = [r["base"] for r in rows]
            res = geometry.reconstruct(parent, parsed, rows, blocks, sets["second"], sets["final"], (meta["width"], meta["height"]), S["model"].align, metric, pipeline.paths, 52, {k: d["detail_" + k] for k in ("shift", "support")}, "half")
            fin, _ = geometry.join_interruptions(res, 28, 9., 2.8); ok = infer.digest(infer.compact(fin)) == meta["expected"]
            n = [len(r["grid"]) for r in rows]; src = [np.where(r["nodes"][:, 20] < 0, 0, 1 + 2 * r["nodes"][:, 20] + r["nodes"][:, 21]).astype(np.int8) for r in rows]
            mk = {k: np.concatenate([np.isin(np.arange(m_), s) for m_, s in zip(n, sets[k])]) if n else np.zeros(0, bool) for k in STG}
            cat = lambda a, e: np.concatenate(a) if a else e
            np.savez_compressed(OUT / "bank" / f"{w}.npz", tops=np.array([r["top"] for r in rows], np.int32), n=np.array(n, np.int32), old_n=np.array([b["old_n"] for b in blocks], np.int32), source=cat(src, np.zeros(0, np.int8)), conf=cat([r["nodes"][:, 22] for r in rows], np.zeros(0)).astype(np.float16),
                                quality=cat([opt[r["top"]][:, [1, 4]] for r in rows], np.zeros((0, 2))).astype(np.float16), grid=cat([r["grid"] for r in rows], np.zeros((0, 400), np.int16)).astype(np.int16), **{"keep_" + k: v for k, v in mk.items()})
            sc = cat(src, np.zeros(0, np.int8)); o = dict(id=w, mode=meta["mode"], W=meta["width"], H=meta["height"], windows=len(rows), cands=int(sum(n)), hash_ok=ok, curves_final=len(fin), sec=round(time.time() - t, 1), err="")
            o.update({f"src{k}": int((sc == k).sum()) for k in range(5)}); o.update({"n_" + k: int(v.sum()) for k, v in mk.items()}); o.update({f"final_src{k}": int((mk["final"] & (sc == k)).sum()) for k in range(5)}); return o
        except Exception: return dict(id=w, hash_ok=False, err=traceback.format_exc()[-600:])
    import csv as _c
    (OUT / "bank").mkdir(exist_ok=True); ids = list(infer.REFERENCE)[:LIMIT]; R = []
    with mp.get_context("fork").Pool(4, maxtasksperchild=50) as P:
        for k, o in enumerate(P.imap_unordered(job, ids), 1):
            R.append(o)
            if o["err"]: print("FAILED", o["id"], o["err"], flush=True)
            if k % 50 == 0 or k == len(ids): print(f"{k}/{len(ids)} hash ok {sum(r['hash_ok'] for r in R)} | {(time.time() - T0) / 60:.1f} min", flush=True)
    keys = list(max(R, key=len)); 
    with open(OUT / "bank_summary.csv", "w", newline="") as f: q = _c.DictWriter(f, keys); q.writeheader(); q.writerows(sorted(R, key=lambda r: r["id"]))
    g = [r for r in R if not r["err"]]; print("DONE wells", len(g), "failed", len(R) - len(g), "hash ok", sum(r["hash_ok"] for r in R)); tot = lambda k: sum(r[k] for r in g)
    print("candidates per source (0 graph, 1-2 detector A, 3-4 detector B):", [tot(f"src{k}") for k in range(5)]); print("kept per stage:", {k: tot("n_" + k) for k in STG}); print("final curves per source:", [tot(f"final_src{k}") for k in range(5)])
