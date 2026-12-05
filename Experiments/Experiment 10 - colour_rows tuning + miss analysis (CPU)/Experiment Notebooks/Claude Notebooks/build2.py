# Builds the E10 round-2 kernels: rogii2-e10-fit2, -adapt, -rich, -sel (one kernel each). Usage: python build2.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_nb import write, HERE, N
SW = [f"foysalemonshanto/rogii2-e10-sweep1-k{k + 1}" for k in range(N)]
E9 = [f"foysalemonshanto/rogii2-e9-cand-k{k + 1}" for k in range(3)]
E7 = ["foysalemonshanto/rogii2-e7-full"]
JOBS = {"rogii2-e10-fit2": ("e10_fit2_src.py", ("e10_common.py", "curve_feats.py"), E7 + SW),
        "rogii2-e10-adapt": ("e10_adapt_src.py", ("e10_common.py", "colour_rows.py", "curve_feats.py", "filter_c5.txt"), E7 + SW),
        "rogii2-e10-rich": ("e10_rich_src.py", ("e10_common.py", "curve_feats.py"), E7 + E9),
        "rogii2-e10-sel": ("e10_sel_src.py", ("e10_common.py",), E7 + E9)}
if __name__ == "__main__":
    for slug, (src, pre, ks) in JOBS.items():
        if sys.argv[1:] and slug not in sys.argv[1:]: continue
        write(slug, open(os.path.join(HERE, src), encoding="utf-8").read(), pre, ks)
