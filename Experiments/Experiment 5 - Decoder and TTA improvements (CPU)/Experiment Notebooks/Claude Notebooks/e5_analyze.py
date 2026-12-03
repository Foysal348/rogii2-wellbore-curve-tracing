# E5 analysis of the downloaded phase-2 outputs (Experiment Results/p2/<kernel>/{per_well,windows}.csv):
# per config DEV / CONFIRM / all, deltas vs "e3 default" on the same wells, median / p10, accept rule, window oracle.
# Usage: python e5_analyze.py [kernel folders ...]   (default: every folder under Experiment Results/p2)
import os, sys, glob, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "Experiment Results", "p2")
TOL = 0.001          # "does not hurt": CONFIRM mean, median and p10 may drop by at most this much

def technique(name):
    n = name
    if n == "e3 default": return "base"
    if n.startswith("gt-mask"): return "gt"
    if n.startswith(("flip", "mask", "bin")): return "#12 TTA"
    if "EMIT" in n or "LINK_PROB" in n or n.startswith("W_PROB"): return "#9 robust emission"
    if n.startswith(("W_SLOPE", "LAM", "W_SMAG", "SMAG")): return "#10 stiffer prior"
    if "WITNESS" in n: return "#11 two-witness"
    if n.startswith("TEMP"): return "#13 temperature"
    if n.startswith(("W_INK", "W_WIDTH")): return "#14 ink"
    if n.startswith(("MIN_TRACK", "REL_")): return "#15 spurious"
    return "combo"

def load(folders):
    PW, WIN = [], []
    for f in folders:
        k = os.path.basename(f.rstrip("/\\"))
        p = pd.read_csv(os.path.join(f, "per_well.csv"), dtype={"id": str}); p["kernel"] = k; PW.append(p)
        if os.path.exists(os.path.join(f, "windows.csv")):
            w = pd.read_csv(os.path.join(f, "windows.csv"), dtype={"id": str}); w["kernel"] = k; WIN.append(w)
    PW = pd.concat(PW, ignore_index=True); WIN = pd.concat(WIN, ignore_index=True) if WIN else None
    # the baseline is decoded in every kernel (deterministic): keep one copy; other configs are unique by name
    PW = PW.drop_duplicates(["config", "id"]); WIN = WIN.drop_duplicates(["config", "id", "win"]) if WIN is not None else None
    return PW, WIN

def stats(d):
    r = {}
    for tag, q in (("dev", d[d.split == "DEV"]), ("conf", d[d.split == "CONFIRM"]), ("all", d)):
        r[f"{tag}"] = q.score.mean(); r[f"{tag}_n"] = len(q)
    r.update(b12=d[d.part == "b12"].score.mean(), b11=d[d.part == "b11"].score.mean(), pairs=d.pairs.mean(), missed=d.missed.mean(),
             spurious=d.spurious.mean(), median=d.score.median(), p10=d.score.quantile(0.1))
    return r

def table(PW):
    base = PW[PW.config == "e3 default"].set_index("id")
    rows = []
    for name, d in PW.groupby("config", sort=False):
        b = base.loc[d.id].reset_index()                     # baseline on the same wells
        s, sb = stats(d), stats(b)
        r = dict(config=name, technique=technique(name), **s)
        for k in ("dev", "conf", "all", "median", "p10", "spurious", "missed", "pairs"): r[f"d_{k}"] = s[k] - sb[k]
        r["accept"] = bool(name not in ("e3 default",) and not name.startswith("gt-") and r["d_dev"] > 0 and r["d_conf"] >= -TOL
                           and r["d_median"] >= -TOL and r["d_p10"] >= -TOL)
        rows.append(r)
    return pd.DataFrame(rows)

def oracle(WIN, PW, configs):
    """per window the best of the given configs; per well the mean over its windows; then DEV / CONFIRM / all means"""
    w = WIN[WIN.config.isin(configs)]
    best = w.groupby(["id", "win"]).score.max().groupby("id").mean().rename("score").reset_index()
    meta = PW.drop_duplicates("id").set_index("id")[["split", "part"]]
    best = best.join(meta, on="id")
    return dict(dev=best[best.split == "DEV"].score.mean(), conf=best[best.split == "CONFIRM"].score.mean(), all=best.score.mean(), n=len(best))

if __name__ == "__main__":
    folders = sys.argv[1:] or sorted(glob.glob(os.path.join(RES, "*/")))
    PW, WIN = load(folders)
    T = table(PW)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    cols = ["config", "technique", "dev_n", "dev", "conf", "all", "d_dev", "d_conf", "d_median", "d_p10", "d_spurious", "d_missed", "accept"]
    print(T[cols].round(4).to_string(index=False))
    T.to_csv(os.path.join(RES, "..", "e5_all_configs.csv"), index=False)
    if WIN is not None:
        dec = [c for c in PW.config.unique() if not c.startswith("gt-")]
        print("\nwindow oracle over all decoder variants (no gt-mask):", {k: round(v, 4) if isinstance(v, float) else v for k, v in oracle(WIN, PW, dec).items()})
        for t in sorted(T.technique.unique()):
            cs = ["e3 default"] + list(T[T.technique == t].config)
            print(f"  oracle base + {t:22s}", {k: round(v, 4) if isinstance(v, float) else v for k, v in oracle(WIN, PW, cs).items()})
    print("\nbest DEV per technique:")
    for t, d in T[~T.technique.isin(["base", "gt"])].groupby("technique"):
        r = d.sort_values("d_dev", ascending=False).iloc[0]
        print(f"  {t:22s} {r.config:45s} DEV {r.dev:.4f} ({r.d_dev:+.4f}) CONFIRM {r.conf:.4f} ({r.d_conf:+.4f}) "
              f"median {r.d_median:+.4f} p10 {r.d_p10:+.4f} n={r.dev_n}+{r.conf_n} -> {'ACCEPT' if r.accept else 'reject'}")
