# Builds the E5 notebooks: phase 1 maps kernels k1..k5 and phase 2 decoder kernels; one folder per kernel with kernel-metadata.json.
# Usage: python build_nb.py p1 | p2
import json, re, sys, os, ast
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test", "foysalemonshanto/rogii2-e1-checkpoints"]

def cells_from(src, prefix_files=()):
    cells = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
              "source": f"%%writefile {os.path.basename(f)}\n" + open(os.path.join(HERE, f), encoding="utf-8").read()} for f in prefix_files]
    for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
        if chunk.startswith(" [markdown]"):
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in chunk.split("\n")[1:]).strip()
            cells.append({"cell_type": "markdown", "metadata": {}, "source": body})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": chunk.split("\n", 1)[1].strip() + "\n"})
    md = [c for c in cells if c["cell_type"] == "markdown"]
    if md: cells.remove(md[0]); cells.insert(0, md[0])
    return cells

def write(slug, src, prefix_files=(), kernel_sources=()):
    ast.parse(src)                                           # python syntax check of the source
    for f in prefix_files: ast.parse(open(os.path.join(HERE, f), encoding="utf-8").read())
    d = os.path.join(HERE, slug); os.makedirs(d, exist_ok=True)
    nb = {"cells": cells_from(src, prefix_files), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    for c in nb["cells"]:
        if c["cell_type"] == "code" and not c["source"].startswith("%%writefile"): ast.parse(c["source"])
    json.dump(nb, open(os.path.join(d, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
    meta = {"id": f"foysalemonshanto/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_internet": False, "dataset_sources": DATA + [d for d in os.environ.get("E5_EXTRA_DATA", "").split(",") if d], "competition_sources": [],
            "kernel_sources": list(kernel_sources)}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    json.load(open(os.path.join(d, f"{slug}.ipynb"), encoding="utf-8")); json.load(open(os.path.join(d, "kernel-metadata.json")))
    print("built", slug)

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "p1":
        src = open(os.path.join(HERE, "p1_maps_src.py"), encoding="utf-8").read()
        for k in range(1, 6):
            write(f"rogii2-e5-maps-k{k}", src.replace("KERNEL_K", str(k)))
    elif what == "p2":
        src = open(os.path.join(HERE, "p2_eval_src.py"), encoding="utf-8").read()
        maps = os.environ.get("E5_MAP_SOURCES", "").split(",") if os.environ.get("E5_MAP_SOURCES") else [f"foysalemonshanto/rogii2-e5-maps-k{k}" for k in range(1, 6)]
        for g in sys.argv[2:]:                     # "A" .. "E", or "NAME=configs.json" (a JSON list of [name, params, tta])
            name, _, jf = g.partition("=")
            s = src.replace("GROUP_NAME", repr(name))
            if jf: s = s.replace("CUSTOM_JSON", repr(open(os.path.join(HERE, jf), encoding="utf-8").read()))
            write(f"rogii2-e5-dec-{name.lower()}" + os.environ.get("E5_SUFFIX", ""), s, ("e3_decoder.py", "e5_decoder.py"), maps)
