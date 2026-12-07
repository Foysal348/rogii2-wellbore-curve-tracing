# Builds rogii2-e18-dec-k1..k3 (reuses the E8 build_nb cells_from / write)
import os, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
E8 = os.path.normpath(os.path.join(HERE, "..", "..", "..", "Experiment 8 - Representation ceiling test (CPU)", "Experiment Notebooks", "Claude Notebooks", "build_nb.py"))
spec = importlib.util.spec_from_file_location("b8", E8); b8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b8)
b8.HERE = HERE; b8.DATA = ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"]
src = open(os.path.join(HERE, "e18_src.py"), encoding="utf-8").read()
N = 3
for k in range(N):
    b8.write(f"rogii2-e18-dec-k{k + 1}", src.replace("SHARD_K_VALUE", str(k)).replace("SHARD_N_VALUE", str(N)),
             ("e18_decoder.py", "e5_decoder.py", "e8_ceil.py"), ["foysalemonshanto/rogii2-e11-infer"])
