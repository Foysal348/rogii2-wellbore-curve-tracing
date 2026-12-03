# Builds the E8 kernels rogii2-e8-ceil-k<k> (shards of the 90 E5 val wells), modelled on the E5 build_nb.py (same cells_from / write).
# Usage: python build_nb.py [N_SHARDS]
import json, re, sys, os, ast
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test", "foysalemonshanto/rogii2-e1-checkpoints"]
KERNELS = ["foysalemonshanto/rogii2-e6-s0a"]                  # S0a val_prob maps (T3 seeds, S0a reference)
FILES = ("e5_decoder.py", "e8_decoder.py", "e8_ceil.py")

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
    ast.parse(src)
    for f in prefix_files: ast.parse(open(os.path.join(HERE, f), encoding="utf-8").read())
    d = os.path.join(HERE, slug); os.makedirs(d, exist_ok=True)
    nb = {"cells": cells_from(src, prefix_files), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    for c in nb["cells"]:
        if c["cell_type"] == "code" and not c["source"].startswith("%%writefile"): ast.parse(c["source"])
    json.dump(nb, open(os.path.join(d, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
    meta = {"id": f"foysalemonshanto/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_internet": False, "dataset_sources": DATA, "competition_sources": [],
            "kernel_sources": list(kernel_sources)}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    json.load(open(os.path.join(d, f"{slug}.ipynb"), encoding="utf-8")); json.load(open(os.path.join(d, "kernel-metadata.json")))
    print("built", slug)

def source(k, n):
    return open(os.path.join(HERE, "ceil_src.py"), encoding="utf-8").read().replace("SHARD_K_VALUE", str(k)).replace("SHARD_N_VALUE", str(n))

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for k in range(n): write(f"rogii2-e8-ceil-k{k + 1}", source(k, n), FILES, KERNELS)
