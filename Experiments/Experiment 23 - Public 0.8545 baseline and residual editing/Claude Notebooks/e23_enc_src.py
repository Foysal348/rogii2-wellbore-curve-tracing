"""E23 encoder check (CPU). Why does our parent graph differ from the published one? Stages 1-4 on public valdump wells (b12), three ways:
t4 = encoder maps written by the public notebook on a T4 (float16 autocast, same network and tiles), cpu32 = our maps, cpu16 = our maps with emulated float16.
Everything after the maps is the same code, so any difference between the graphs comes from the maps. Curve-PQ against the labels shows whether it matters."""
import os, sys, json, subprocess, numpy as np, pandas as pd
from pathlib import Path
HERE, ROOT, OUT = Path(__file__).resolve().parent, Path("/kaggle/input"), Path("/kaggle/working"); IDS = os.environ["E23_IDS"].replace(",", " ").split()
RUNS = {"t4": dict(E23_MAPS_FROM="valdump", E23_STAGES="fields,seeds,sector"), "cpu32": dict(E23_STAGES="maps,fields,seeds,sector"), "cpu16": dict(E23_STAGES="maps,fields,seeds,sector", E23_FP16="1"),
        **{f"n{k}": dict(E23_MAPS_FROM="valdump", E23_NOISE=str(k), E23_STAGES="noise,fields,seeds,sector") for k in (1, 2)}}                       # n1, n2 = T4 maps plus noise of the measured size
RUNS = {k: RUNS[k] for k in os.environ.get("E23_RUNS", "t4,cpu32,cpu16").split(",")}
for n, e in RUNS.items(): print("########", n, flush=True); subprocess.run([sys.executable, "-u", str(HERE / "e23_chain_src.py")], env=dict(os.environ, E23_OUT=str(OUT / n), E23_TMP=f"/tmp/e23_{n}", **e), check=True)
import gzip
sys.path.insert(0, str(HERE)); import e23_chain_src as C
def find(name):
    for d, sub, fs in os.walk(ROOT):
        if name in fs or name in sub: return Path(d) / name
        sub[:] = [s for s in sub if not s.startswith(("test_images_", "train_images_", "train_masks_")) and s != "valdump"]
sys.path.insert(0, str(find("metric.py").parent)); import metric
L = pd.read_csv(find("train_curves_b12.csv"), dtype={"id": str}).set_index("id"); V = find("valdump"); R, G = [], []
js = lambda c: C.dumps(c).decode(); get = lambda n, w, k: json.loads(gzip.decompress((OUT / n / "cache/graphs" / f"{w}_{k}.json.gz").read_bytes()))
def sc(sol, cell, w): return metric.score_per_well(pd.DataFrame([dict(id=w, curves=sol[0], zone=sol[1])]), pd.DataFrame([dict(id=w, curves=cell)]), "id", n_jobs=1)[w]
for w in IDS:
    a = np.load(V / f"{w}.npz"); P = a["prob"]; H, W = P.shape; ka = a["y"].astype(np.int64) * W + a["x"]; oa = np.argsort(ka)
    for n in [x for x in RUNS if x.startswith("cpu")]:
        b = np.load(OUT / n / "cache/maps" / f"{w}.npz"); Q = b["prob"]; kb = b["y"].astype(np.int64) * W + b["x"]; ob = np.argsort(kb); com, ia, ib = np.intersect1d(ka[oa], kb[ob], assume_unique=True, return_indices=True); d = np.abs(P.astype(int) - Q.astype(int)); ink = P >= 64; e = np.abs(a["e"][oa][ia].astype(np.float32) - b["e"][ob][ib].astype(np.float32))
        R.append(dict(id=w, maps=n, pixels=P.size, prob_equal=round(float((d == 0).mean()), 6), prob_equal_on_ink=round(float((d[ink] == 0).mean()), 4), prob_max_diff=int(d.max()), mask128_T4=int((P >= 128).sum()), mask128_flips=int(((P >= 128) != (Q >= 128)).sum()), p30_T4=len(ka), p30_only_one=int(len(ka) + len(kb) - 2 * len(com)), emb_mean_abs=float(e.mean()), emb_max=float(e.max()), e_dtype=str(a["e"].dtype)))
    full = json.dumps([[0, 0, W, H]]); gt = (L.loc[w, "curves"], L.loc[w, "zone"])
    for k in ("1slab", "1select", "2fields", "3seeds", "4combined"):
        g = {n: get(n, w, k) for n in RUNS}; v = {n: C.vertices(c) for n, c in g.items()}
        S = {n: sc(gt, js(c), w) for n, c in g.items()}; N = list(RUNS)
        for x, y in [(N[i], N[j]) for i in range(len(N)) for j in range(i + 1, len(N))]: G.append(dict(id=w, after=k, pair=f"{x} vs {y}", score_x=S[x], score_y=S[y], diff=S[y] - S[x], vertex_jaccard=round(sum((v[x] & v[y]).values()) / max(1, sum((v[x] | v[y]).values())), 4), agreement=round(sc((js(g[x]), full), js(g[y]), w), 4), curves=f"{len(g[x])} / {len(g[y])}", score_vs_labels=f"{sc(gt, js(g[x]), w):.4f} / {sc(gt, js(g[y]), w):.4f}"))
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 30); A, B = pd.DataFrame(R), pd.DataFrame(G); A.to_csv(OUT / "enc_maps.csv", index=False); B.to_csv(OUT / "enc_graphs.csv", index=False); print(A.to_string(index=False)); print(B.drop(columns=["score_x", "score_y"]).to_string(index=False))
print(B.groupby(["after", "pair"]).agg(wells=("id", "size"), jaccard=("vertex_jaccard", "mean"), agreement=("agreement", "mean"), agreement_min=("agreement", "min"), score_x=("score_x", "mean"), score_y=("score_y", "mean"), mean_diff=("diff", "mean"), mean_abs_diff=("diff", lambda q: q.abs().mean()), max_abs_diff=("diff", lambda q: q.abs().max()), sd_diff=("diff", "std")).round(4).to_string())
