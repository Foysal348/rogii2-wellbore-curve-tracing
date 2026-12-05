# Builds rogii2-e13-render (CPU). Usage: python build_e13.py
import os, sys, json, ast
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "Experiment 10 - colour_rows tuning + miss analysis (CPU)/Experiment Notebooks/Claude Notebooks")))
from build_nb import cells_from
slug = "rogii2-e13-render"; src = open(os.path.join(HERE, "e13_render_src.py"), encoding="utf-8").read(); ast.parse(src)
d = os.path.join(HERE, slug); os.makedirs(d, exist_ok=True)
nb = {"cells": cells_from(src), "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open(os.path.join(d, slug + ".ipynb"), "w", encoding="utf-8"), indent=1)
json.dump({"id": f"foysalemonshanto/{slug}", "title": slug, "code_file": slug + ".ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": False, "enable_internet": False,
           "dataset_sources": ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"], "competition_sources": [], "kernel_sources": []},
          open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
print("built", slug)
