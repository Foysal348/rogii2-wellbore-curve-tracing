# E14: E9-B (colour_rows + filter B) + E10 window selector, unchanged code, on the E11 ConvNeXtV2 maps instead of E7.
# Reads the E9/E10 sources and swaps only the map / kernel names:
#   rogii2-e7-full -> rogii2-e11-infer ; val_prob -> val_prob_best (E11 best.pth pass) ; e9-cand -> e14-cand ; e10-sel -> e14-sel
# Stages: python build_e14.py cand | sel | seltest   (cand-k1..3 -> sel -> seltest-k1..5)
import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
E9 = os.path.join(EX, "Experiment 9 - Teammate filter + E7 maps (CPU)", "Experiment Notebooks", "Claude Notebooks")
E10 = os.path.join(EX, "Experiment 10 - colour_rows tuning + miss analysis (CPU)", "Experiment Notebooks", "Claude Notebooks")
spec = importlib.util.spec_from_file_location("b9", os.path.join(E9, "build_nb.py")); b9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b9)
MAPK = "foysalemonshanto/rogii2-e11-infer"

def swap(s):
    s = s.replace('endswith("val_prob")', 'endswith("val_prob_best")')
    s = s.replace('"e7-full" in f', '"e11-infer" in f').replace('"e9-cand"', '"e14-cand"').replace('"e10-sel"', '"e14-sel"')
    return s

def stage(slug, srcdir, srcfile, prefix, ks, reps=None):
    s = swap(open(os.path.join(srcdir, srcfile), encoding="utf-8").read())
    for a, b in (reps or {}).items(): s = s.replace(a, b)
    tmp = os.path.join(HERE, "_src"); os.makedirs(tmp, exist_ok=True)
    for f in prefix:                                          # helper files, swapped too, written next to this script
        src = os.path.join(srcdir if os.path.exists(os.path.join(srcdir, f)) else E9, f)
        open(os.path.join(tmp, f), "w", encoding="utf-8").write(swap(open(src, encoding="utf-8").read()))
    b9.HERE = tmp
    b9.write(slug, s, prefix, ks)
    os.replace(os.path.join(tmp, slug), os.path.join(HERE, slug)) if not os.path.exists(os.path.join(HERE, slug)) else None
    if os.path.exists(os.path.join(tmp, slug)):
        import shutil; shutil.rmtree(os.path.join(HERE, slug)); shutil.move(os.path.join(tmp, slug), os.path.join(HERE, slug))

CAND = [f"foysalemonshanto/rogii2-e14-cand-k{k + 1}" for k in range(3)]
what = sys.argv[1:] or ["cand"]
if "cand" in what:
    for k in range(3):
        stage(f"rogii2-e14-cand-k{k + 1}", E9, "e9_cand_src.py", ("e5_decoder.py", "colour_rows.py", "curve_feats.py", "filter_c5.txt"), [MAPK],
              {"SHARD_K_VALUE": str(k), "SHARD_N_VALUE": "3"})
if "sel" in what:
    stage("rogii2-e14-sel", E10, "e10_sel_src.py", ("e10_common.py",), [MAPK] + CAND)
if "seltest" in what:
    for k in range(5):
        stage(f"rogii2-e14-seltest-k{k + 1}", E10, "e10_seltest_src.py", ("e10_common.py", "colour_rows.py", "curve_feats.py", "e5_decoder.py"),
              [MAPK, "foysalemonshanto/rogii2-e14-sel"] + CAND, {"SHARD_K_VALUE": str(k), "SHARD_N_VALUE": "5"})
if "mix" in what:                                     # E7 CRB (e9-cand CR + filter B) vs E11 FIN (e14-cand FIN); features on the E11 maps
    E9C = [f"foysalemonshanto/rogii2-e9-cand-k{k + 1}" for k in range(3)]
    stage("rogii2-e14-mix", E10, "e10_sel_src.py", ("e10_common.py",), [MAPK] + CAND + E9C, {
        'C = load_pickles("e14-cand"); IDS = sorted(i for i in C if i in GT.index and i in MAPS)':
        'C = load_pickles("e9-cand"); C11 = load_pickles("e14-cand")   # [E14 mix] CRB from E7 candidates, FIN from E11\n'
        'IDS = sorted(i for i in C if i in GT.index and i in MAPS and i in C11)',
        'SRC = {w: dict(FIN=C[w]["sets"]["FIN"]["curves"],': 'SRC = {w: dict(FIN=C11[w]["sets"]["FIN"]["curves"],   # [E14 mix]\n            '})
