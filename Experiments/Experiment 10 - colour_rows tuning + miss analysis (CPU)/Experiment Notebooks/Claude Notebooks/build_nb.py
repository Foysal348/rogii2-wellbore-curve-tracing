# Builds the E10 kernels (modelled on E9 build_nb.py): rogii2-e10-sweep{R}-k1..k5 and rogii2-e10-fit.
# Usage: python build_nb.py sweep 1 | python build_nb.py sweep 2 | python build_nb.py fit 1 [2]
import json, re, os, ast, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"]
N = 5
BASE = dict(thr=0.4, merge_px=10, merge_px_far=5)        # c5 (E9-B)
def V(**kw): return dict(BASE, **kw)
ROUNDS = {
    1: {                                                    # one knob at a time around c5
        "c5": V(),
        "thr25": V(thr=0.25), "thr30": V(thr=0.30), "thr35": V(thr=0.35), "thr50": V(thr=0.50),
        "mpx6_3": V(merge_px=6, merge_px_far=3), "mpx8_4": V(merge_px=8, merge_px_far=4),
        "mpx15_8": V(merge_px=15, merge_px_far=8), "mpx10_10": V(merge_px_far=None),
        "k16": V(k=16), "de15": V(merge_de=15.0), "de35": V(merge_de=35.0),
        "jx2": V(join_x=2), "jx8": V(join_x=8), "jy20": V(join_y=20), "jy80": V(join_y=80),
        "ms15": V(multi_share=0.15), "mg10": V(multi_gap=10), "pass1": V(multi_share=1.01),
        "mp150": V(min_pix=150, min_rows=50),
    },
    2: json.load(open(os.path.join(HERE, "round2.json"))) if os.path.exists(os.path.join(HERE, "round2.json")) else {},
}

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
    meta = {"id": f"foysalemonshanto/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_internet": False, "dataset_sources": DATA, "competition_sources": [],
            "kernel_sources": list(kernel_sources)}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("built", slug)

if __name__ == "__main__":
    what = sys.argv[1]; rounds = [int(sys.argv[2])] if what == "miss" else [int(a) for a in sys.argv[2:]]
    if what == "sweep":
        R = rounds[0]; src = open(os.path.join(HERE, "e10_sweep_src.py"), encoding="utf-8").read()
        cf = json.dumps(ROUNDS[R]); assert "'" not in cf
        for k in range(N):
            write(f"rogii2-e10-sweep{R}-k{k + 1}", src.replace("SHARD_K_VALUE", str(k)).replace("SHARD_N_VALUE", str(N)).replace("CFGS_VALUE", cf),
                  ("colour_rows.py", "curve_feats.py", "filter_c5.txt"), ["foysalemonshanto/rogii2-e7-full"])
    else:                                   # fit R..: 5 kernels, 4 configs each; miss R.. cfg keep [cfg keep]
        thr = {n: c["thr"] for R in (1, 2) for n, c in ROUNDS[R].items()}
        src = open(os.path.join(HERE, "e10_fit_src.py"), encoding="utf-8").read().replace("CFG_THR_VALUE", json.dumps(thr))
        if what == "fit":
            names = [n for R in rounds for n in ROUNDS[R]]; groups = [names[i::N] for i in range(N)]
            jobs = [(f"rogii2-e10-fit{''.join(map(str, rounds))}-k{i + 1}", g, []) for i, g in enumerate(groups)]
        else:
            rounds, rest = [rounds[0]], sys.argv[3:]
            t = [[rest[i], float(rest[i + 1])] for i in range(0, len(rest), 2)]
            jobs = [("rogii2-e10-miss", [c for c, _ in t], t)]
        srcs = sorted({R for R in (1, 2) if ROUNDS[R]} if what == "miss" else set(rounds))
        for slug, g, t in jobs:
            write(slug, src.replace("SUBSET_VALUE", json.dumps(g)).replace("MISS_VALUE", json.dumps(t)).replace("ORACLE_MIN_VALUE", "55"), ("curve_feats.py",),
                  ["foysalemonshanto/rogii2-e7-full"] + [f"foysalemonshanto/rogii2-e10-sweep{R}-k{k + 1}" for R in srcs for k in range(N)])
