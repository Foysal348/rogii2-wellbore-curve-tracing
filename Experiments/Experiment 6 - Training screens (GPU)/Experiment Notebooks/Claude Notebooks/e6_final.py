# Experiment 6, final-decoder table: E3 with MIN_TRACK 1200, ACCEPT 12, DX_BASE 90 ("final").
# Sources: CPU re-scores (E5 tooling, rogii2-e5-dec-r1..r4: per_well.csv, config "<run> final") for runs pushed before the
# final decoder was built in, and the in-kernel val_per_well_e3final.csv for the later runs. All runs are compared on the
# wells common to every source (r1 scored 85 of 90). Deltas vs mean(S0a, S0b); noise = |S0a - S0b|; rule: d_DEV > noise_DEV,
# d_CONFIRM >= 0, d_median >= 0. Writes Experiment Results/e6_final_results.csv and prints a markdown table.
import os, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "..", "Experiment Results")
PW = {}
for f in glob.glob(os.path.join(RES, "rescore", "r*", "per_well.csv")):
    d = pd.read_csv(f, dtype={"id": str})
    for cfg, q in d.groupby("config"):
        if cfg.endswith(" final"): PW[{"s0a": "S0a", "s0b": "S0b", "s1b": "S1b"}.get(cfg.split()[0], cfg.split()[0].upper())] = q.set_index("id")
for r in os.listdir(RES):
    f = os.path.join(RES, r, "val_per_well_e3final.csv")
    if os.path.exists(f) and r not in PW: PW[r] = pd.read_csv(f, dtype={"id": str}).set_index("id")
common = sorted(set.intersection(*[set(q.index) for q in PW.values()]))
print("runs:", sorted(PW), "| common wells:", len(common), {r: len(q) for r, q in PW.items()})
rows = []
for r, q in PW.items():
    q = q.loc[common]
    def m(sel): return sel["score"].mean()
    rows.append(dict(run=r, DEV=m(q[q.split == "DEV"]), CONFIRM=m(q[q.split == "CONFIRM"]), b12=m(q[q.part == "b12"]), b11=m(q[q.part == "b11"]),
                     all=q.score.mean(), median=q.score.median(), missed=q.missed.mean(), spurious=q.spurious.mean(), n=len(q)))
order = ["S0a", "S0b", "S1", "S1b", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S12"]
T = pd.DataFrame(rows).set_index("run"); T = T.loc[[r for r in order if r in T.index]]
base = T.loc[["S0a", "S0b"]].mean(); noise = (T.loc["S0a"] - T.loc["S0b"]).abs()
pwb = (PW["S0a"].loc[common, "score"] + PW["S0b"].loc[common, "score"]) / 2
for c in ("DEV", "CONFIRM", "all", "median", "missed", "spurious"): T["d_" + c] = T[c] - base[c]
T["d_pw_median"] = [float((PW[r].loc[common, "score"] - pwb).median()) for r in T.index]
T["promising"] = [r not in ("S0a", "S0b") and T.loc[r, "d_DEV"] > noise["DEV"] and T.loc[r, "d_CONFIRM"] >= 0 and T.loc[r, "d_median"] >= 0 for r in T.index]
T.to_csv(os.path.join(RES, "e6_final_results.csv"))
print(f"final decoder, {len(common)} common wells | baseline mean(S0a,S0b): DEV {base['DEV']:.4f} CONFIRM {base['CONFIRM']:.4f} all {base['all']:.4f} median {base['median']:.4f}")
print(f"noise |S0a-S0b|: DEV {noise['DEV']:.4f} CONFIRM {noise['CONFIRM']:.4f} all {noise['all']:.4f} median {noise['median']:.4f}")
cols = ["DEV", "CONFIRM", "b12", "b11", "all", "median", "missed", "spurious", "d_DEV", "d_CONFIRM", "d_median", "d_pw_median"]
print("| run | " + " | ".join(cols) + " | promising |"); print("|" + "---|" * (len(cols) + 2))
for r, x in T.iterrows():
    print(f"| {r} | " + " | ".join((f"{x[c]:+.4f}" if c.startswith("d_") else f"{x[c]:.4f}") for c in cols) + f" | {'yes' if x['promising'] else 'no'} |")
