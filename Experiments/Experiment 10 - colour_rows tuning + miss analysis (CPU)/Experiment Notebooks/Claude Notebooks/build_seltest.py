# Builds rogii2-e10-seltest-k1..k5 (E9-B + window selector on the test set). Usage: python build_seltest.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_nb import write, HERE
NT = 5
KS = ["foysalemonshanto/rogii2-e7-full", "foysalemonshanto/rogii2-e10-sel"] + [f"foysalemonshanto/rogii2-e9-cand-k{k + 1}" for k in range(3)]
src = open(os.path.join(HERE, "e10_seltest_src.py"), encoding="utf-8").read()
for k in range(NT):
    write(f"rogii2-e10-seltest-k{k + 1}", src.replace("SHARD_K_VALUE", str(k)).replace("SHARD_N_VALUE", str(NT)),
          ("e10_common.py", "colour_rows.py", "curve_feats.py", "e5_decoder.py"), KS)
