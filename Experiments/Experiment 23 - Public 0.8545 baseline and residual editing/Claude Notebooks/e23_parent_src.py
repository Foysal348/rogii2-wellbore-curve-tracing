"""E23 parent check (CPU, test well 006edb3a). Which stage-01 candidate is the parent of the published graph, "slab" or "ranked" (gate in 01_graph/network.py:184-185,
its result is not published)? Same cached encoder maps (rogii2-e23-chain-smoke: float32 and emulated float16), stages 2-4 from each parent, compared with the published
graph row after every stage, for the whole well and per 1600-row window. No labels exist for this well."""
import os, sys, json, gzip, subprocess, zipfile, numpy as np, pandas as pd
from pathlib import Path
HERE, ROOT, OUT, W = Path(__file__).resolve().parent, Path("/kaggle/input"), Path("/kaggle/working"), "006edb3a"
sys.path.insert(0, str(HERE)); import e23_chain_src as C
M, cap, met = {}, None, None
for d, sub, fs in os.walk(ROOT):
    sub[:] = [s for s in sub if not s.startswith(("test_images_", "train_images_", "train_masks_")) and s != "valdump"]; d = Path(d)
    if d.name == "maps" and f"{W}.npz" in fs: M["f16" if d.parent.parent.name == "fp16" else "f32"] = d / f"{W}.npz"
    if "metric.py" in fs: met = d
    for n in fs:
        if n.startswith("features-") and n.endswith(".bin"):
            with zipfile.ZipFile(d / n) as z:
                h = [x for x in z.namelist() if Path(x).stem == W]
                if h: (Path("/tmp") / "cap.npz").write_bytes(z.read(h[0])); cap = Path("/tmp/cap.npz")
print("maps", M, "| capture", cap, "| metric", met, flush=True); assert len(M) == 2 and cap and met
sys.path.insert(0, str(met)); import metric
RUNS = [(p, q) for p in ("slab", "ranked") for q in ("f32", "f16")]
for p, q in RUNS:
    o = OUT / f"{p}_{q}"; (o / "cache/maps").mkdir(parents=True); (o / "cache/maps" / f"{W}.npz").symlink_to(M[q]); print("########", p, q, flush=True)
    subprocess.run([sys.executable, "-u", str(HERE / "e23_chain_src.py")], env=dict(os.environ, E23_IDS=W, E23_PARENT=p, E23_STAGES="fields,seeds,sector", E23_OUT=str(o), E23_TMP=f"/tmp/e23_{p}_{q}"), check=True)
G0 = json.loads(np.load(cap)["graph"].tobytes()); TAGS = ("1slab", "1select", "2fields", "3seeds", "4combined"); js = lambda c: C.dumps(c).decode()
G = {(p, q, k): json.loads(gzip.decompress((OUT / f"{p}_{q}" / "cache/graphs" / f"{W}_{k}.json.gz").read_bytes())) for p, q in RUNS for k in TAGS}
with np.load(M["f32"]) as z: H, WD = z["prob"].shape
full, vert = json.dumps([[0, 0, WD, H]]), C.vertices
def sc(a, b): return metric.score_per_well(pd.DataFrame([dict(id=W, curves=js(a), zone=full)]), pd.DataFrame([dict(id=W, curves=js(b))]), "id", n_jobs=1)[W]
def jac(a, b): return round(sum((a & b).values()) / max(1, sum((a | b).values())), 4)
def win(v): return [C_(v, y) for y in range(0, H, 1600)]
def C_(v, y): return type(v)({k: n for k, n in v.items() if y <= k[1] < y + 1600})
v0 = vert(G0); w0 = win(v0); R = []
for (p, q, k), g in G.items(): v = vert(g); R.append(dict(parent=p, maps=q, after=k, curves=len(g), published=len(G0), vertices=sum(v.values()), published_vertices=sum(v0.values()), jaccard=jac(v, v0), agreement=round(sc(G0, g), 4), per_window=[jac(a, b) for a, b in zip(win(v), w0)]))
for p in ("slab", "ranked"):
    for k in TAGS: a, b = G[p, "f32", k], G[p, "f16", k]; R.append(dict(parent=p, maps="f32 vs f16", after=k, curves=len(a), published=len(b), vertices=sum(vert(a).values()), published_vertices=sum(vert(b).values()), jaccard=jac(vert(a), vert(b)), agreement=round(sc(a, b), 4), per_window=[jac(x, y) for x, y in zip(win(vert(a)), win(vert(b)))]))
pd.set_option("display.width", 260, "display.max_colwidth", 120, "display.max_columns", 20); D = pd.DataFrame(R); D.to_csv(OUT / "parent.csv", index=False); print(D.to_string(index=False))
for p in OUT.rglob("cache/maps/*.npz"):
    if p.is_symlink(): p.unlink()
