# Merges the E8 shard outputs (Experiment Results/k*/), tables per GT-curve-count bucket and DEV/CONFIRM, go/no-go per PATH_TO_095.md §3.
# Usage: python e8_analyze.py  -> prints and writes Experiment Results/analysis.txt, summary.csv
import os, glob, sys
import numpy as np, pandas as pd
RES = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../Experiment Results"))
PW = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in glob.glob(f"{RES}/k*/per_well.csv")], ignore_index=True)
WIN = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in glob.glob(f"{RES}/k*/windows.csv")], ignore_index=True)
ST = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in glob.glob(f"{RES}/k*/trace_stats.csv")], ignore_index=True)
CONFIGS = ["T0-e3", "T0", "T0b", "T1", "T1-4px", "T2", "T3", "T4", "S0a"]
BUCKETS = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 10 ** 6, ">8"), (5, 10 ** 6, ">4")]
out = []; p = lambda *a: out.append(" ".join(str(x) for x in a))
p(f"wells per config: {PW.groupby('config').size().to_dict()}"); p(f"failures: {ST[ST.note.fillna('').str.len() > 0][['id', 'note']].to_dict('records')}")
rows = []
for c in CONFIGS:
    d = PW[PW.config == c]; w = WIN[WIN.config == c]
    if not len(d): continue
    r = dict(config=c, n=len(d))
    for tag, q, qw in (("all", d, w), ("DEV", d[d.split == "DEV"], w[w.split == "DEV"]), ("CONF", d[d.split == "CONFIRM"], w[w.split == "CONFIRM"])):
        r[tag] = q.score.mean(); r[f"{tag}_winmean"] = qw.score.mean()
        for lo, hi, b in BUCKETS:
            z = qw[(qw.gt_n >= lo) & (qw.gt_n <= hi)]; r[f"{tag}[{b}]"] = z.score.mean()
            if tag == "all": r[f"missed[{b}]"] = z.missed.mean(); r[f"spur[{b}]"] = z.spurious.mean(); r[f"nwin[{b}]"] = len(z)
    r["missed"] = d.missed.mean(); r["spurious"] = d.spurious.mean(); r["sec"] = d.sec.mean(); rows.append(r)
R = pd.DataFrame(rows).set_index("config"); R.to_csv(f"{RES}/summary.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
p("\nwell mean (official) and window mean per GT-curve bucket, all wells:")
p(R[["n", "all", "DEV", "CONF", "all_winmean"] + [f"all[{b}]" for *_, b in BUCKETS] + ["missed", "spurious", "sec"]].round(3).to_string())
p("\nDEV buckets:"); p(R[["DEV"] + [f"DEV[{b}]" for *_, b in BUCKETS]].round(3).to_string())
p("\nCONFIRM buckets:"); p(R[["CONF"] + [f"CONF[{b}]" for *_, b in BUCKETS]].round(3).to_string())
p("\nmissed / spurious per window by bucket:"); p(R[[f"missed[{b}]" for *_, b in BUCKETS] + [f"spur[{b}]" for *_, b in BUCKETS]].round(2).to_string())
p("\nnumber of windows per bucket:", {b: int(R.loc["T0", f"nwin[{b}]"]) for *_, b in BUCKETS} if "T0" in R.index else "")
# same-well comparisons (T3 / S0a exist only on wells with an S0a map)
def paired(a, b):
    x = PW[PW.config == a].set_index("id").score; y = PW[PW.config == b].set_index("id").score; i = x.index.intersection(y.index)
    return float((x[i] - y[i]).mean()), len(i)
p("\npaired deltas (same wells):")
for a, b in (("T1", "T0"), ("T1-4px", "T0"), ("T1", "T0b"), ("T0b", "T0"), ("T2", "T0"), ("T3", "T2"), ("T4", "T2"), ("T0", "T0-e3")):
    dlt, n = paired(a, b); p(f"  {a} - {b}: {dlt:+.4f} (n={n})")
g = lambda c, k: R.loc[c, k] if c in R.index else np.nan
p("\nGO / NO-GO (PATH_TO_095.md §3):")
p(f"  T0b >= 0.88 -> S5 thin-target full run before C1: T0b = {g('T0b', 'all'):.4f} -> {'GO' if g('T0b', 'all') >= 0.88 else 'NO'}")
d1 = paired("T1", "T0")[0]; d4 = paired("T1-4px", "T0")[0]
p(f"  T1 - T0 >= +0.05 -> C2 worth GPU: T1 - T0 = {d1:+.4f} (T1-4px: {d4:+.4f}) -> {'GO' if max(d1, d4) >= 0.05 else 'NO'}")
dense = g("T2", "all[>4]")
p(f"  T2 >= 0.90 on dense buckets or >= 0.92 overall -> C1 worth GPU: T2 dense(>4) = {dense:.4f} (5-8 {g('T2', 'all[5-8]'):.4f}, >8 {g('T2', 'all[>8]'):.4f}), overall {g('T2', 'all'):.4f} -> "
  f"{'GO' if (dense >= 0.90 or g('T2', 'all') >= 0.92) else 'NO'}")
d3 = paired("T3", "T2")[0]; p(f"  T3 << T2 -> seed head first: T3 - T2 = {d3:+.4f}")
p(f"  T4 (robustness to guide errors): T4 - T2 = {paired('T4', 'T2')[0]:+.4f}")
p("\ntrace stats (sums):"); p(ST[[c for c in ST.columns if c[:3] in ("T2_", "T3_", "T4_")]].sum().to_dict())
txt = "\n".join(out); print(txt); open(f"{RES}/analysis.txt", "w", encoding="utf-8").write(txt + "\n")
