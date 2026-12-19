"""E23: the last difference between our T4 parent graph and the published one (006edb3a, 0176a9bf: about one vertex each). Prints the differing vertices with their neighbours,
the stage of our chain in which our vertex appears first, and the foreground map around it. Reads only saved outputs, no model runs."""
import os, sys, json, gzip, zipfile, numpy as np
from pathlib import Path
from collections import Counter
ROOT, IDS = Path("/kaggle/input"), ("006edb3a", "0176a9bf", "0122b4c7"); P, G, M = {}, {}, {}; TAGS = ("1slab", "1select", "2fields", "3seeds", "4combined")
for d, sub, fs in os.walk(ROOT):
    sub[:] = [s for s in sub if not s.startswith(("test_images_", "train_images_", "train_masks_")) and s != "valdump"]; d = Path(d)
    for n in fs:
        if n.startswith("features-") and n.endswith(".bin"):
            with zipfile.ZipFile(d / n) as z:
                for x in z.namelist():
                    if Path(x).stem in IDS:
                        import io
                        with np.load(io.BytesIO(z.read(x)), allow_pickle=False) as q: P[Path(x).stem] = dict(q)
        if d.name == "graphs" and n.endswith(".json.gz") and n[:8] in IDS: G[n[:8], n[9:-8]] = json.loads(gzip.decompress((d / n).read_bytes()))
        if d.name == "maps" and n[:8] in IDS: M[n[:8]] = d / n
print(len(P), "published", len(G), "graphs", len(M), "maps")
V = lambda c: Counter((float(p[0]), float(p[1])) for l in c for p in l if p is not None)
def where(c, v):
    return [(i, j, [l[k] for k in range(max(0, j - 2), min(len(l), j + 3))]) for i, l in enumerate(c) for j, p in enumerate(l) if p is not None and (float(p[0]), float(p[1])) == v]
for w in IDS:
    pub, our = json.loads(P[w]["graph"].tobytes()), G[w, "4combined"]; a, b = V(pub), V(our); print(f"\n== {w}: vertices published {sum(a.values())} ours {sum(b.values())} | only published {list((a - b).items())[:8]} | only ours {list((b - a).items())[:8]} | curve lengths equal {[len(c) for c in pub] == [len(c) for c in our]}")
    for name, only, g in (("published", a - b, pub), ("ours", b - a, our)):
        for v in list(only)[:8]:
            print(f"  only {name} {v}", where(g, v)[:3], "| in our stages:", [k for k in TAGS if V(G[w, k])[v]])
            with np.load(M[w]) as z: p = z["prob"]
            x, y = int(round(v[0])), int(round(v[1])); print("    prob rows y-2..y+2, columns x-12..x+12:\n" + "\n".join("    " + " ".join(f"{q:3d}" for q in p[r, max(0, x - 12):x + 13]) for r in range(max(0, y - 2), min(len(p), y + 3))))
