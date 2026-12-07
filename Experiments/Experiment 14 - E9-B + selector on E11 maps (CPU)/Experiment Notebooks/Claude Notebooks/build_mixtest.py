# Builds rogii2-e14-mixtest-k1..k5: E10 seltest with the E14 mix sources. CR + filter B on the E7 test map (unchanged E9-B),
# FIN = E11 submission curves, selector features on the E11 test map, selector trained on rogii2-e14-mix windows.csv.
import os, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
E9 = os.path.join(EX, "Experiment 9 - Teammate filter + E7 maps (CPU)", "Experiment Notebooks", "Claude Notebooks")
E10 = os.path.join(EX, "Experiment 10 - colour_rows tuning + miss analysis (CPU)", "Experiment Notebooks", "Claude Notebooks")
spec = importlib.util.spec_from_file_location("b9", os.path.join(E9, "build_nb.py")); b9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b9)
s = open(os.path.join(E10, "e10_seltest_src.py"), encoding="utf-8").read()
R = {
 '            if f.endswith(".npz"): TMAPS[f[:-4]] = os.path.join(dirpath, f)':
 '            if f.endswith(".npz"): (TMAPS11 if "e11-infer" in dirpath.replace(chr(92), "/") else TMAPS)[f[:-4]] = os.path.join(dirpath, f)   # [mix]',
 'TMAPS = {}\n': 'TMAPS = {}; TMAPS11 = {}   # [mix] E7 test maps (CR) and E11 test maps (selector features)\n',
 '"e7-full" in f.replace(chr(92), "/")]': '"e11-infer" in f.replace(chr(92), "/")]   # [mix] FIN = E11 submission',
 '"e10-sel" in f.replace(chr(92), "/")]': '"e14-mix" in f.replace(chr(92), "/")]   # [mix] selector trained on E7-CRB vs E11-FIN windows',
 '            F = win_feats(SRC, PK, cv2.dilate(prob, np.ones((7, 7), np.uint8)), H, W, mode)':
 '            z1 = np.load(TMAPS11[wid]); p11 = z1["prob"]   # [mix] selector features on the E11 map (as in rogii2-e14-mix)\n'
 '            if "shape" in z1.files and p11.shape != tuple(int(a) for a in z1["shape"]):\n'
 '                x0, y0 = (int(a) for a in z1["offset"]); h, w = (int(a) for a in z1["shape"]); _f = np.zeros((h, w), np.uint8); _f[y0:y0 + p11.shape[0], x0:x0 + p11.shape[1]] = p11; p11 = _f\n'
 '            assert p11.shape == prob.shape, f"E11 map {p11.shape} vs E7 map {prob.shape}"\n'
 '            F = win_feats(SRC, PK, cv2.dilate(p11, np.ones((7, 7), np.uint8)), H, W, mode)',
 '"| maps", sum(w in TMAPS for w in IDS),': '"| maps", sum(w in TMAPS for w in IDS), "| E11 maps", sum(w in TMAPS11 for w in IDS),',
}
for a, b in R.items():
    assert a in s, a[:60]; s = s.replace(a, b)
KS = ["foysalemonshanto/rogii2-e7-full", "foysalemonshanto/rogii2-e11-infer", "foysalemonshanto/rogii2-e14-mix"] + [f"foysalemonshanto/rogii2-e9-cand-k{k + 1}" for k in range(3)]
b9.HERE = E10
import shutil
for k in range(5):
    slug = f"rogii2-e14-mixtest-k{k + 1}"
    b9.write(slug, s.replace("SHARD_K_VALUE", str(k)).replace("SHARD_N_VALUE", "5"), ("e10_common.py", "colour_rows.py", "curve_feats.py", "e5_decoder.py"), KS)
    shutil.rmtree(os.path.join(HERE, slug), ignore_errors=True); shutil.move(os.path.join(E10, slug), os.path.join(HERE, slug))
