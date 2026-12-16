"""Builds the E23 kernels. Usage: python build_e23.py <name> [smoke]   ->  _build/<slug>/ (notebook + kernel-metadata.json)
A kernel = one cell that writes the source file and one cell that runs it in a subprocess, so __file__ and spawned children work."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OWNER = "hosen42"
PUB = ["matveyvarfolomeev/rogii-curve-pq-08545-inference", "matveyvarfolomeev/rogii-tracing-checkpoints", "asimandia/rogii-wellbore-test"]
IMG = "gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66"   # image of the author's run
K = {"export": dict(src="e23_export_src.py", datasets=PUB, kernels=[], gpu=False, smoke_env={"E23_LIMIT": "6"}),
     "surro": dict(src="e23_surro_src.py", libs=["e23_fill.py"], datasets=PUB, kernels=[], gpu=False, smoke_env={"E23_FIT": "12", "E23_TEST": "4"}),
     "tracer": dict(src="e23_tracer_src.py", libs=["e21_tracer.py", "e19_raster.py"], datasets=["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"], kernels=["foysalemonshanto/rogii2-e19-train", "hosen42/rogii2-e23-pub8545"], gpu=True, internet=True, smoke_gpu=False, smoke_env={"E23_IDS": "003bf3a0"}),
     "ours": dict(src="e23_ours_src.py", libs=["colour_rows.py", "curve_feats.py", "e5_decoder.py", "dev32.csv", "selector_MIX.txt"], datasets=["asimandia/rogii-wellbore-train"], kernels=["foysalemonshanto/rogii2-e7-full", "hosen42/rogii2-e12-full", "hosen42/rogii2-e22-test-k1", "foysalemonshanto/rogii2-e11-infer", "foysalemonshanto/rogii2-e11-train"], gpu=True, internet=True, smoke_gpu=False, smoke_env={"E23_LIMIT": "1", "E23_CONTROL": "fbaf8c72 feb023d6"})}
K["chain"] = dict(src="e23_chain_src.py", libs=["graph_cell.txt"], datasets=PUB, kernels=["mufasasimon/rogii-u-net-pixel-embeddings-lb-0-5999"], gpu=False,      # kernel output: model.pt (SHA checked in the run)
                  env={"E23_IDS": "0122b4c7,0176a9bf,006edb3a", "E23_VERIFY": "1", "E23_SECOND": "fp16"}, smoke_env={"E23_IDS": "006edb3a"})
def build(name, smoke=False):
    k = K[name]; slug = f"rogii2-e23-{name}" + ("-smoke" if smoke else ""); d = os.path.join(HERE, "_build", slug); os.makedirs(d, exist_ok=True)
    code = open(os.path.join(HERE, k["src"]), encoding="utf-8").read(); env = {**k.get("env", {}), **(k.get("smoke_env", {}) if smoke else {})}
    cells = [f"SRC = {code!r}\nopen('/kaggle/working/{k['src']}', 'w').write(SRC); print(len(SRC), 'chars')",
             f"import os, subprocess, sys\nsubprocess.run([sys.executable, '-u', '/kaggle/working/{k['src']}'], env=dict(os.environ, **{env!r}), check=True)"]
    for m in k.get("libs", []):
        t = open(os.path.join(HERE, m), encoding="utf-8").read(); cells.insert(0, f"LIB = {t!r}\nopen('/kaggle/working/{m}', 'w').write(LIB); print('{m}', len(LIB), 'chars')")
    nb = dict(cells=[dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=c) for c in cells], metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
    for i, c in enumerate(nb["cells"]): c["id"] = f"c{i}"
    json.dump(nb, open(os.path.join(d, slug + ".ipynb"), "w"))
    json.dump(dict(id=f"{OWNER}/{slug}", title=slug, code_file=slug + ".ipynb", language="python", kernel_type="notebook", is_private=True, enable_gpu=k.get("smoke_gpu", k["gpu"]) if smoke else k["gpu"], enable_tpu=False, enable_internet=k.get("internet", False), dataset_sources=k["datasets"], kernel_sources=k["kernels"], competition_sources=[], model_sources=[], docker_image=IMG), open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    return d
if __name__ == "__main__": print(build(sys.argv[1], "smoke" in sys.argv[2:]))
