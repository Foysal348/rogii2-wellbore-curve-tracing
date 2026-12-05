# Inference kernels v2 (on build_donor.make_infer):
#  - E11: validation of best.pth AND of a checkpoint average (epoch 85/90/95 + best = 98; weight averaging, free at test time);
#    test with the set of the best e3final score on the 90 val wells.
#  - E11: extra validation pass on the palette ('P') val wells with 2x upscaled input (E13: palette scans are ~0.53x the width of
#    colour scans, 1-px lines). Test uses it only if it gains >= UPP_MIN on those wells.
#  - E12: unchanged (raw vs EMA on 30 DEV wells).
# Usage: python build_infer.py
import os, sys, json, copy
sys.argv = [sys.argv[0]]                      # build_donor's own __main__ blocks must not run
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.path.insert(0, HERE)
import importlib.util
spec = importlib.util.spec_from_file_location("bd", HERE + "build_donor.py"); bd = importlib.util.module_from_spec(spec); spec.loader.exec_module(bd)

AVG = "avg:epoch_0084.pth,epoch_0089.pth,epoch_0094.pth,best.pth"
UPP_MIN = 0.02

# checkpoint loading that also understands "avg:a,b,c"
LOAD_ANY = '''
import glob as _glob
def _ck_path(name):
    p = sorted(_glob.glob(f"{os.environ.get('ROGII_INPUT', '/kaggle/input')}/**/checkpoints/{name}", recursive=True))
    assert p, f"checkpoint {name} not found"; return p[0]
def load_weights(spec):
    names = spec[4:].split(",") if spec.startswith("avg:") else [spec]
    sds = [torch.load(_ck_path(n), map_location="cpu")["state_dict"] for n in names]
    sd = {k: (sum(s[k].float() for s in sds) / len(sds)).to(sds[0][k].dtype) if sds[0][k].is_floating_point() else sds[-1][k] for k in sds[0]}
    net.load_state_dict(sd, strict=True); print("[INFER] weights", spec, f"({len(sds)} checkpoint(s) averaged)" if len(sds) > 1 else "", flush=True)
'''


def load_cell2(kind, wset, first):
    s = bd.load_cell(kind, wset)
    a = s.index("import glob, copy"); b = s.index("devices = [")
    body = s[:a] + "import glob, copy\n" + LOAD_ANY + f'load_weights("{wset}")\n' + s[b:]
    if not first: body = body[body.index("import glob, copy"):]          # model class / donor files already defined
    return body.replace('WSET = "' + wset + '"', 'WSET = "' + wset + '"; UPSCALE_P = False')


def tag_of(w): return w.replace("avg:", "avg_").replace(".pth", "").replace(",", "+")

RENAME2 = bd.RENAME.replace('_tag = WSET.replace(".pth", "")', '_tag = PASS_TAG')

GPU_JOB_OLD = '''def gpu_job(path, k):
    image = np.asarray(Image.open(path).convert("RGB")); prob_path = f"/tmp/prob/{os.path.basename(path)[:-4]}.npy"
    np.save(prob_path, predict(image, k)); return prob_path'''
GPU_JOB_NEW = '''UPSCALE_P = False
def gpu_job(path, k):
    with Image.open(path) as _im: up = UPSCALE_P and _im.mode == "P"; image = np.asarray(_im.convert("RGB"))
    prob_path = f"/tmp/prob/{os.path.basename(path)[:-4]}.npy"
    if up:                                                       # [E13] palette scans: 2x input, 2x2 max-pool of the map back
        import cv2; H, W = image.shape[:2]
        p = predict(cv2.resize(image, (2 * W, 2 * H), interpolation=cv2.INTER_CUBIC), k)
        np.save(prob_path, p[:2 * H, :2 * W].reshape(H, 2, W, 2).max(axis=(1, 3)))
    else: np.save(prob_path, predict(image, k))
    return prob_path'''

P_FILTER = '''
_mode = lambda pa: Image.open(pa).mode
val["path"] = [f"{find('train_images_' + p)}/{i}.tif" for i, p in zip(val["id"], val["part"])]
val = val[[_mode(pa) == "P" for pa in val["path"]]].reset_index(drop=True); print("[E13] palette val wells:", len(val), flush=True)
'''

P_DECIDE = '''# [E13] palette 2x: compare with the same wells of the best weight set (no upscale)
try:
    _b = pd.read_csv(f"val_per_well_e3final_{tag_of_best}.csv"); _u = pd.read_csv("val_per_well_e3final_P_up2.csv")
    _m = _u.merge(_b, on="id", suffixes=("_up", "_base")); P_GAIN = float((_m.score_up - _m.score_base).mean()) if len(_m) else 0.0
    print(f"[E13] palette 2x on {len(_m)} wells: up {_m.score_up.mean():.4f} vs base {_m.score_base.mean():.4f} -> gain {P_GAIN:+.4f}", flush=True)
    json.dump(dict(n=len(_m), gain=P_GAIN, per_well=_m[["id", "score_up", "score_base"]].to_dict("records")), open("palette_up2.json", "w"), indent=1)
except Exception as e:
    P_GAIN = 0.0; print("[E13] palette comparison failed, palette 2x off:", repr(e)[:200], flush=True)
'''


def code(s): return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)


def make_e11():
    base = bd.make("e11", False)
    cells = base[:8] + [code("VAL_RESULTS = {}\n")]
    cells[0] = dict(cell_type="markdown", metadata={}, source="# E11 inference v2: val best.pth + checkpoint average, palette 2x pass, test with the best set\n")
    pc = copy.deepcopy(base[12]); t = bd.src([pc], 0)
    t = bd.rep(t, "    for b in range(0, len(tiles), 4):\n        sel = tiles[b:b + 4];",
               "    for b in range(0, len(tiles), INFER_BS):   # [OPT] tile batch 4 -> INFER_BS\n        sel = tiles[b:b + INFER_BS];")
    t = bd.rep(t, "            t = t.contiguous()", "            t = t.contiguous(memory_format=torch.channels_last)   # [OPT] channels_last")
    t = bd.rep(t, GPU_JOB_OLD, GPU_JOB_NEW)
    bd.setsrc([pc], 0, "INFER_BS = int(os.environ.get('INFER_BS', IBS))\n" + t)
    for n, w in enumerate(["best.pth", AVG]):
        cells += [code(load_cell2("e11", w, n == 0))]
        if n == 0: cells += [base[11], pc, base[13]]
        cells += [code(f'PASS_TAG = "{tag_of(w)}"\n'), copy.deepcopy(base[14]), code(RENAME2)]
    # palette pass with the better set
    pick = ('WBEST = max(VAL_RESULTS, key=VAL_RESULTS.get); tag_of_best = {%s}[WBEST]\nprint("[INFER] best set", WBEST, flush=True)\n'
            % ", ".join(f'"{w}": "{tag_of(w)}"' for w in ["best.pth", AVG]))
    pick += 'if WBEST != WSET: load_weights(WBEST); nets = [copy.deepcopy(InferWrap(net)).to(d).eval().to(memory_format=torch.channels_last) for d in devices]\n'
    cells += [code(pick)]
    v = bd.src([copy.deepcopy(base[14])], 0)
    v = bd.rep(v, 'if int(os.environ.get("E7_VAL_N", 0)): val = val.iloc[:int(os.environ["E7_VAL_N"])].reset_index(drop=True)   # [E7] smoke: fewer wells',
               'if int(os.environ.get("E7_VAL_N", 0)): val = val.iloc[:int(os.environ["E7_VAL_N"])].reset_index(drop=True)   # [E7] smoke: fewer wells' + P_FILTER)
    cells += [code("UPSCALE_P = True; PASS_TAG = 'P_up2'; _VR = dict(VAL_RESULTS)\n"), code(v), code(RENAME2 + "VAL_RESULTS = _VR\n"), code(P_DECIDE)]
    cells += [code(f'UPSCALE_P = P_GAIN >= {UPP_MIN}; print("[INFER] test with", WBEST, "| palette 2x:", UPSCALE_P, flush=True)\n')]
    cells += base[15:17]
    return cells


if __name__ == "__main__":
    c = make_e11(); bd.write_infer(c, HERE, "rogii2-e11-infer", "rogii2-e11-train")
    bd.write_infer(bd.make_infer("e12", ["last_raw.pth", "last_ema.pth"], test=False, val_n=30), bd.E12_HERE, "rogii2-e12-val", "rogii2-e12-train")
    print("ok: rogii2-e11-infer (v2), rogii2-e12-val")
