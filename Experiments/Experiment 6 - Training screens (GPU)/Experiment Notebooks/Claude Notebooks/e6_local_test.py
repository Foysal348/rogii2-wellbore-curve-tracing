# Local CPU sanity run of the generated E6 notebooks on fake data (Windows: no fork, so Pool is replaced by a serial stand-in).
# Usage: python e6_local_test.py <run> [full]     full = also run validation (cells 12-16); otherwise stop after training.
# Fake input: E6_FAKE dir (built once): 12 batches, b12 60 wells, b11 34 wells, b01-b10 2 wells each, small RGB / '1' / 'P' images.
import os, sys, json, time, shutil
import numpy as np, pandas as pd, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.environ.get("E6_FAKE", "D:/DevCache/e6_fake_input")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))) + "/Resources/competition_files")


def make_fake():
    if os.path.exists(FAKE + "/done"): return
    shutil.rmtree(FAKE, ignore_errors=True); os.makedirs(FAKE)
    shutil.copy(sys.path[0] + "/metric.py", FAKE + "/metric.py")
    rng = np.random.default_rng(0); k = 0
    def well(mode):
        nonlocal k
        H, W = int(rng.integers(900, 1400)), int(rng.integers(260, 360))
        img = np.full((H, W, 3), 250, np.uint8)
        for g in range(0, W, 40): img[:, g] = (200, 200, 220)
        ys = np.arange(0, H, 5, dtype=np.float32); curves = []; msk = np.zeros((H, W), np.uint8)
        for c in range(int(rng.integers(1, 4))):
            xs = 60 + 80 * c + 30 * np.sin(ys / rng.uniform(30, 90) + rng.uniform(0, 6))
            q = np.rint(np.stack([xs, ys], 1)).astype(np.int32).reshape(-1, 1, 2)
            col = tuple(int(v) for v in rng.integers(0, 200, 3))
            cv2.polylines(img, [q], False, col, 3); cv2.polylines(msk, [q], False, 255, 3)
            pts = [[float(a), float(b)] for a, b in zip(xs, ys)]
            if rng.random() < 0.5: pts = pts[:40] + [None] + pts[45:]
            curves.append(pts)
        im = Image.fromarray(img).convert("RGBA")
        if mode == "1": im = Image.fromarray(img).convert("1")
        if mode == "P": im = Image.fromarray(img).convert("P", palette=Image.ADAPTIVE, colors=8)
        k += 1
        return f"{k:08x}", im, Image.fromarray(msk), json.dumps(curves), json.dumps([[0, 0, W - 1, H - 1]])
    for b, n in [(f"b{i:02d}", 2) for i in range(1, 11)] + [("b11", 34), ("b12", 60)]:
        os.makedirs(f"{FAKE}/train_images_{b}"); os.makedirs(f"{FAKE}/train_masks_{b}"); rows = []
        for j in range(n):
            i, im, m, c, z = well(["RGBA", "1", "P"][j % 3] if b != "b12" else "RGBA")
            im.save(f"{FAKE}/train_images_{b}/{i}.tif"); m.save(f"{FAKE}/train_masks_{b}/{i}.png"); rows.append((i, c, z))
        pd.DataFrame(rows, columns=["id", "curves", "zone"]).to_csv(f"{FAKE}/train_curves_{b}.csv", index=False)
    for t in ("test_images_01", "test_images_02"):
        os.makedirs(f"{FAKE}/{t}")
        for j, mode in enumerate(["RGBA", "1", "P"]):
            i, im, *_ = well(mode); im.save(f"{FAKE}/{t}/{i}.tif")
    pd.DataFrame({"id": [], "curves": []}).to_csv(f"{FAKE}/sample_submission.csv", index=False)
    open(FAKE + "/done", "w").write("ok")


class _Res:
    def __init__(s, v): s.v = v
    def get(s, *a): return s.v
    def wait(s, *a): pass
class SerialPool:
    """in-process stand-in for multiprocessing.Pool (Windows cannot fork the notebook's globals)"""
    def __init__(s, *a, **k): pass
    def __enter__(s): return s
    def __exit__(s, *a): pass
    def map(s, f, it, chunksize=1): return [f(x) for x in it]
    def map_async(s, f, it, chunksize=1): return _Res([f(x) for x in it])
    def apply_async(s, f, args=()): return _Res(f(*args))
    def close(s): pass
    def join(s): pass
    def terminate(s): pass


def run(name, full):
    nb = json.load(open(f"{HERE}/rogii2-e6-{name.lower()}/rogii2-e6-{name.lower()}.ipynb", encoding="utf8"))
    os.environ.update(ROGII_INPUT=FAKE, TRAIN_WELLS="6", EPOCHS="2", ENCODER=os.environ.get("ENCODER", "tu-resnet18"), BS="8")
    work = f"D:/DevCache/e6_local_work/{name}"; shutil.rmtree(work, ignore_errors=True); os.makedirs(work, exist_ok=True); os.chdir(work)
    ns = {"__name__": "__main__"}
    code = [(k, "".join(c["source"])) for k, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    t0 = time.time()
    for k, s in code:
        if not full and k >= 12: break
        if k == 4: continue                                           # data peek: needs b01 first well, harmless to skip
        if k == 6:   # the module-level POOL / Pool of cell 6: replace before running
            s = s.replace("with Pool(PROCS) as _p:", "with SerialPool() as _p:").replace("POOL = Pool(PROCS, maxtasksperchild=50)", "POOL = SerialPool()")
            ns["SerialPool"] = SerialPool
        if k in (8,): s = s.replace("with Pool(PROCS) as _p", "with SerialPool() as _p")
        print(f"----- cell {k} ({time.time() - t0:.0f} s)", flush=True)
        exec(compile(s, f"{name}-cell{k}", "exec"), ns)
        if k == 2: ns["Pool"] = SerialPool; ns["SerialPool"] = SerialPool
        if k == 6: ns["CROP_FILES"] = [(f"{work}/crops_{q}_x.u8", f"{work}/crops_{q}_y.u8") for q in "ab"]   # local: own crop files
    print(f"===== {name} OK in {time.time() - t0:.0f} s", flush=True)
    return ns


if __name__ == "__main__":
    make_fake()
    run(sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "full")
