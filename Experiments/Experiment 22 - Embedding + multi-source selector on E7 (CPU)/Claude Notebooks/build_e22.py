# Builds the E22 kernels (owner hosen42):
#   rogii2-e22-cand-k1..k3  CRE = colour_rows c5 + E15 instance embedding (emb_w 40, emb_veto 1.0, emb_r 2) on the E7 val maps,
#                           features + labels + c5 probability; pickles hold only the CRE set (merged with rogii2-e14-cand by id)
#   rogii2-e22-sel-cre      the E10/E14 window selector with CRE as the colour_rows source (windows.csv for the test selector)
#   rogii2-e22-test-k1..k5  test: FIN (E7 submission) + CR / CRR / CRE with filter B, window selectors per source, 5 policies
# Usage: python build_e22.py cand | sel | test
import json, re, os, ast, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"]
OWNER = "hosen42"; E7 = "foysalemonshanto/rogii2-e7-full"; E15 = f"{OWNER}/rogii2-e12-full"
CAND14 = [f"{OWNER}/rogii2-e14-cand-k{k + 1}" for k in range(3)]; CAND22 = [f"{OWNER}/rogii2-e22-cand-k{k + 1}" for k in range(3)]


def rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:80]); return s.replace(a, b)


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


EMB_FIND = '''EMBS = {}
for dirpath, dirnames, filenames in os.walk(ROOT):                 # [E22] E15 embeddings: .../rogii2-e12-full/emb/val/<id>.npz
    if not dirpath.replace("\\\\", "/").endswith("emb/val"): continue
    for f in filenames:
        if f.endswith(".npz"): EMBS[f[:-4]] = os.path.join(dirpath, f)
EMB_KW = dict(emb_w=40, emb_veto=1.0, emb_r=2)
'''

if __name__ == "__main__" and sys.argv[1:] == ["cand"]:
    s = open(os.path.join(HERE, "e14_cand_src.py"), encoding="utf-8").read()
    s = rep(s, '    if not dirpath.replace("\\\\", "/").endswith("val_prob"): continue',
            '    if not dirpath.replace("\\\\", "/").endswith("val_prob") or "e7-full" not in dirpath: continue   # [E22] E7 maps only')
    s = rep(s, 'print("shard", SHARD_K, "of", SHARD_N, "| E7 maps:", len(MAPS)', EMB_FIND + 'print("shard", SHARD_K, "of", SHARD_N, "| E7 maps:", len(MAPS), "| E15 emb:", len(EMBS)')
    a = s[s.index('        t = time.time(); sets["CR"] ='):s.index('        res = {}')]
    s = s.replace(a, '''        z = np.load(EMBS[r.id]); emb = (z["y"], z["x"], z["e"].astype(np.float32) / 16)
        t = time.time(); sets["CRE"] = colour_rows.colour_row_curves(prob >= CR_THR, img, emb=emb, **CR_KW, **EMB_KW); sec["CRE"] = time.time() - t
''')
    s = rep(s, 'for n_ in ("CR", "CRR"):', 'for n_ in ("CRE",):')
    s = rep(s, 'order = [k for k in order if VAL.id.iloc[k] in MAPS]', 'order = [k for k in order if VAL.id.iloc[k] in MAPS and VAL.id.iloc[k] in EMBS]')
    s = s.replace("# # Experiment 14: prob ridge in colour_rows on the E7 val maps (CPU)", "# # Experiment 22: CRE (colour_rows + E15 instance embedding) on the E7 val maps (CPU)")
    for k in range(3):
        write(f"rogii2-e22-cand-k{k + 1}", s.replace("SHARD_K_VALUE", str(k)).replace("SHARD_N_VALUE", "3"),
              ("e5_decoder.py", "colour_rows.py", "curve_feats.py", "filter_c5.txt"), [E7, E15])

if __name__ == "__main__" and sys.argv[1:] == ["sel"]:
    s = open(os.path.join(HERE, "e14_sel_src.py"), encoding="utf-8").read()
    s = rep(s, 'os.environ.get("E14_CRSET", "CRR")', 'os.environ.get("E14_CRSET", "CRE")')
    s = rep(s, 'load_pickles("e14-cand")', 'load_pickles("cand-k")')
    write("rogii2-e22-sel-cre", s, ("e10_common.py",), [E7] + CAND14 + CAND22)

if __name__ == "__main__" and sys.argv[1:] == ["test"]:
    s = open(os.path.join(HERE, "e22_test_src.py"), encoding="utf-8").read()
    for k in range(5):
        write(f"rogii2-e22-test-k{k + 1}", s.replace("SHARD_K_VALUE", str(k)).replace("SHARD_N_VALUE", "5"),
              ("e10_common.py", "colour_rows.py", "curve_feats.py", "e5_decoder.py"),
              [E7, E15] + CAND14 + CAND22 + [f"{OWNER}/rogii2-e14-sel-cr", f"{OWNER}/rogii2-e14-sel", f"{OWNER}/rogii2-e22-sel-cre"])
