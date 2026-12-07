# Builds rogii2-e19-guide-stats (CPU): real E11 decoder-chain errors as a tracer guide. Reuses the E8 write helper, E18 inputs.
import os, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
E8 = os.path.normpath(os.path.join(HERE, "..", "..", "..", "Experiment 8 - Representation ceiling test (CPU)", "Experiment Notebooks", "Claude Notebooks", "build_nb.py"))
spec = importlib.util.spec_from_file_location("b8", E8); b8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b8)
b8.HERE = HERE; b8.DATA = ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"]
b8.write("rogii2-e19-guide-stats", open(os.path.join(HERE, "guide_stats_src.py"), encoding="utf-8").read(),
         ("e18_decoder.py", "e5_decoder.py", "e8_ceil.py"), ["foysalemonshanto/rogii2-e11-infer"])
