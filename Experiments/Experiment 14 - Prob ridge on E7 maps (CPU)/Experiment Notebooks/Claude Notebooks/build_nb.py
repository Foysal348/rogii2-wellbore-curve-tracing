# Builds the E14 kernels (copy of the E9 builder) (modelled on E8 build_nb.py): rogii2-e14-cand-k1..k3 (30 wells each) and rogii2-e14-fit.
# Usage: python build_nb.py
import json, re, os, ast
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"]
N = 3
OWNER = os.environ.get("E14_OWNER", "foysalemonshanto")   # account that owns the e14 kernels; E7 stays foysalemonshanto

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

def write(slug, src, prefix_files, kernel_sources):
    ast.parse(src)
    for f in prefix_files:
        if f.endswith(".py"): ast.parse(open(os.path.join(HERE, f), encoding="utf-8").read())
    d = os.path.join(HERE, slug); os.makedirs(d, exist_ok=True)
    nb = {"cells": cells_from(src, prefix_files), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    json.dump(nb, open(os.path.join(d, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
    meta = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_internet": False, "dataset_sources": DATA, "competition_sources": [],
            "kernel_sources": list(kernel_sources)}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("built", slug)

import sys
NT = 5
if __name__ == "__main__" and sys.argv[1:] == ["test"]:
    src = open(os.path.join(HERE, "e14_test_src.py"), encoding="utf-8").read()
    for k in range(NT):
        write(f"rogii2-e14-test-k{k + 1}", src.replace("SHARD_K_VALUE", str(k)).replace("SHARD_N_VALUE", str(NT)),
              ("e5_decoder.py", "colour_rows.py", "curve_feats.py", "filter_c5.txt"),
              ["foysalemonshanto/rogii2-e7-full"] + [f"{OWNER}/rogii2-e14-cand-k{j + 1}" for j in range(N)])
elif __name__ == "__main__" and not sys.argv[1:]:
    cand = open(os.path.join(HERE, "e14_cand_src.py"), encoding="utf-8").read()
    for k in range(N):
        write(f"rogii2-e14-cand-k{k + 1}", cand.replace("SHARD_K_VALUE", str(k)).replace("SHARD_N_VALUE", str(N)),
              ("e5_decoder.py", "colour_rows.py", "curve_feats.py", "filter_c5.txt"), ["foysalemonshanto/rogii2-e7-full"])
    write("rogii2-e14-fit", open(os.path.join(HERE, "e14_fit_src.py"), encoding="utf-8").read(), ("curve_feats.py",),
          [f"{OWNER}/rogii2-e14-cand-k{k + 1}" for k in range(N)])

if __name__ == "__main__" and sys.argv[1:] == ["sel"]:
    write("rogii2-e14-sel", open(os.path.join(HERE, "e14_sel_src.py"), encoding="utf-8").read(), ("e10_common.py",),
          ["foysalemonshanto/rogii2-e7-full"] + [f"{OWNER}/rogii2-e14-cand-k{k + 1}" for k in range(N)])

if __name__ == "__main__" and sys.argv[1:] == ["selcr"]:   # same selector on CR (no ridge): per-window S of CR+B for the 3-way oracle
    write("rogii2-e14-sel-cr", open(os.path.join(HERE, "e14_sel_src.py"), encoding="utf-8").read().replace('os.environ.get("E14_CRSET", "CRR")', 'os.environ.get("E14_CRSET", "CR")'), ("e10_common.py",),
          ["foysalemonshanto/rogii2-e7-full"] + [f"{OWNER}/rogii2-e14-cand-k{k + 1}" for k in range(N)])
