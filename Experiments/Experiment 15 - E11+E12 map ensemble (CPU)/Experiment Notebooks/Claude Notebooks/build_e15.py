# Builds rogii2-e15-ens (one CPU kernel). Usage: python build_e15.py
import os, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.normpath(os.path.join(HERE, "..", "..", "..", "Experiment 9 - Teammate filter + E7 maps (CPU)", "Experiment Notebooks", "Claude Notebooks"))
spec = importlib.util.spec_from_file_location("b9", os.path.join(E9, "build_nb.py")); b9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b9)
src = open(os.path.join(HERE, "e15_ens_src.py"), encoding="utf-8").read()
b9.write("rogii2-e15-ens", src, ("e5_decoder.py",), ["foysalemonshanto/rogii2-e11-infer", "foysalemonshanto/rogii2-e12-val"])
import shutil; shutil.rmtree(os.path.join(HERE, "rogii2-e15-ens"), ignore_errors=True); shutil.move(os.path.join(E9, "rogii2-e15-ens"), os.path.join(HERE, "rogii2-e15-ens"))
