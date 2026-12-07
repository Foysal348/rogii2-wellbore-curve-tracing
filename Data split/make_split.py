# Test-like split v1 (fixed; every experiment from E19 on uses split_v1.csv).
# Source: Advanced EDA output_v3 (image_sizes.csv: mode/size of every train + test image; wells.csv; windows.csv).
# DEV 150 + CONFIRM 150 (validation) and SEL 200 (filter / selector training): real wells, mode mix = test
# (colour 62.4 % / binary '1' 19.2 % / palette 'P' 18.4 %), inside each mode: height bins with test's share (test quartiles of
# that mode), then curve-density terciles inside each bin (batches come out near-proportional). TRAIN = all other wells.
import pandas as pd, numpy as np, os
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Advanced EDA", "output_v3", "eda")
im = pd.read_csv(f"{E}/image_sizes.csv", dtype={"id": str}); win = pd.read_csv(f"{E}/windows.csv", dtype={"id": str})
G = {"RGB": "colour", "RGBA": "colour", "L": "colour", "1": "bin", "P": "pal"}
im["kind"] = im["mode"].map(G)
te, tr = im[im.split == "test"], im[im.split == "train"].copy()
share = te.kind.value_counts(normalize=True)
tr = tr.merge(win.groupby("id").n_curves_ge50.mean().rename("dens"), on="id", how="left")
# height bins = quartiles of the TEST heights of the same kind, so every eval set gets test's height distribution (v1.1)
def _hbin(df, k):
    q = np.quantile(te.H[te.kind == k], [0.25, 0.5, 0.75]); return np.searchsorted(q, df.H[df.kind == k].values)
tr["dtier"] = 0
for k in share.index: tr.loc[tr.kind == k, "dtier"] = _hbin(tr, k)
tr["ttier"] = tr.groupby("kind").dens.transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False))   # curve density terciles per mode
HB = {k: np.bincount(np.searchsorted(np.quantile(te.H[te.kind == k], [0.25, 0.5, 0.75]), te.H[te.kind == k].values), minlength=4) / (te.kind == k).sum() for k in share.index}
rng = np.random.default_rng(2026)
def draw(pool, n_total):
    out = []
    for k, sh in share.items():
        n_k = int(round(n_total * sh)); p = pool[pool.kind == k]
        for hb in range(4):                                    # test share of each height bin, then batches inside the bin
            n_h = int(round(n_k * HB[k][hb])); q = p[p.dtier == hb]
            sizes = q.groupby("ttier").size(); want = sizes / sizes.sum() * n_h          # density terciles inside the height bin
            alloc = np.floor(want).astype(int); rest = n_h - alloc.sum()
            for key in (want - alloc).sort_values(ascending=False).index[:rest]: alloc[key] += 1
            for key, n in alloc.items():
                if n > 0: out += list(rng.choice(q.id[q.ttier == key].values, min(n, (q.ttier == key).sum()), replace=False))
    return out
split = pd.Series("TRAIN", index=tr.id.values)
for name, n in (("DEV", 150), ("CONFIRM", 150), ("SEL", 200)):
    ids = draw(tr[split.loc[tr.id].values == "TRAIN"], n); split.loc[ids] = name
tr["split"] = split.loc[tr.id].values
tr[["id", "part", "mode", "kind", "W", "H", "dens", "split"]].to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "split_v1.csv"), index=False)
print("test share", share.round(3).to_dict())
print(pd.crosstab(tr.split, tr.kind, normalize="index").round(3))
print(pd.crosstab(tr.split, tr.kind))
print(pd.crosstab(tr.split, tr.part))
print(tr.groupby("split").dens.describe(percentiles=[0.25, 0.5, 0.75])[["25%", "50%", "75%", "mean"]].round(2))
te2 = te.assign(split="TEST"); a = pd.concat([tr[["split", "kind", "W", "H"]], te2[["split", "kind", "W", "H"]]])
print(a.groupby(["kind", "split"]).H.describe(percentiles=[0.25, 0.5, 0.75])[["25%", "50%", "75%"]].round(0))
