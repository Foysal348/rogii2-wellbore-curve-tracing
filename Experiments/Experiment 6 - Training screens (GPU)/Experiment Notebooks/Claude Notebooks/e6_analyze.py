# Experiment 6 analysis: one row per run from Experiment Results/<run>/e6_summary.json + val_per_well_*.csv;
# deltas vs mean(S0a, S0b), noise = |S0a - S0b| (E3 decoder, all wells and DEV), decision rule, GPU hours from the driver state.
# Writes Experiment Results/e6_results.csv and prints a markdown table.
import os, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "Experiment Results")
RUNS = ["S0a", "S0b", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S12"]
state = json.load(open(os.path.join(HERE, "e6_driver_state.json"))) if os.path.exists(os.path.join(HERE, "e6_driver_state.json")) else {}

rows, pw = [], {}
for r in RUNS:
    f = os.path.join(RES, r, "e6_summary.json")
    if not os.path.exists(f): continue
    s = json.load(open(f)); e, h = s.get("e3", {}), s.get("host", {})
    g = lambda d, k, m="score": d.get(k, {}).get(m, np.nan)
    pw[r] = pd.read_csv(os.path.join(RES, r, "val_per_well_e3.csv"), dtype={"id": str}).set_index("id")["score"]
    st = state.get(r, {})
    rows.append(dict(run=r, all=g(e, "all"), DEV=g(e, "DEV"), CONFIRM=g(e, "CONFIRM"), b12=g(e, "b12"), b11=g(e, "b11"),
                     median=g(e, "all", "median"), missed=g(e, "all", "missed"), spurious=g(e, "all", "spurious"), pairs=g(e, "all", "pairs"),
                     host_all=g(h, "all"), host_DEV=g(h, "DEV"), host_CONFIRM=g(h, "CONFIRM"),
                     run_h=s.get("total_h"), train_h=s.get("train_h"), val_h=s.get("val_h"),
                     gpu_h=(st["end"] - st["start"]) / 3600 if "end" in st else np.nan,
                     ram_slope=s.get("ram_slope_gb_per_epoch"), ram_max=max(s.get("ram_gb") or [np.nan]), failed=s.get("failed_wells")))
T = pd.DataFrame(rows).set_index("run")
if {"S0a", "S0b"} <= set(T.index):
    base = T.loc[["S0a", "S0b"]].mean(numeric_only=True)
    noise = (T.loc["S0a"] - T.loc["S0b"]).abs()
    pw_base = (pw["S0a"] + pw["S0b"]) / 2
    for c in ("all", "DEV", "CONFIRM", "b12", "b11", "median", "host_all"):
        T["d_" + c] = T[c] - base[c]
    T["d_pw_median"] = [float((pw[r] - pw_base).median()) if r in pw else np.nan for r in T.index]   # paired per-well median change
    T["promising"] = [(r not in ("S0a", "S0b")) and (T.loc[r, "d_DEV"] > noise["DEV"]) and (T.loc[r, "d_CONFIRM"] >= 0) and (T.loc[r, "d_median"] >= 0)
                      for r in T.index]
    print(f"noise floor |S0a - S0b|: all {noise['all']:.4f} | DEV {noise['DEV']:.4f} | CONFIRM {noise['CONFIRM']:.4f} | median {noise['median']:.4f} | host all {noise['host_all']:.4f}")
    print(f"baseline mean(S0a, S0b): all {base['all']:.4f} DEV {base['DEV']:.4f} CONFIRM {base['CONFIRM']:.4f} median {base['median']:.4f}")
T.to_csv(os.path.join(RES, "e6_results.csv"))
cols = ["DEV", "CONFIRM", "b12", "b11", "all", "median", "missed", "spurious", "host_all", "host_DEV", "host_CONFIRM", "run_h", "gpu_h", "ram_slope"]
dc = [c for c in ("d_DEV", "d_CONFIRM", "d_median", "d_pw_median", "promising") if c in T]
print("| run | " + " | ".join(cols + dc) + " |"); print("|" + "---|" * (len(cols) + len(dc) + 1))
for r, x in T.iterrows():
    print(f"| {r} | " + " | ".join(f"{x[c]:.4f}" if c not in ("run_h", "gpu_h", "ram_slope") else f"{x[c]:.2f}" for c in cols)
          + "".join(f" | {x[c]:+.4f}" if c != "promising" else f" | {'yes' if x[c] else 'no'}" for c in dc) + " |")
print(f"GPU hours (push -> finish, incl. queue): {np.nansum(T['gpu_h']):.2f} h over {T['gpu_h'].notna().sum()} runs; in-kernel total {np.nansum(T['run_h']):.2f} h")
