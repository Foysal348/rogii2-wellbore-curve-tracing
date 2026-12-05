# Local CPU run of an E12 notebook on the E6 fake data (macOS/Linux; serial pool like the E7 harness).
# Usage: python e12_local_test.py <notebook.ipynb> <epochs> [wells] [full]
import os, sys, json, time, shutil, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
E6 = os.path.join(REPO, "Experiments", "Experiment 6 - Training screens (GPU)", "Experiment Notebooks", "Claude Notebooks", "e6_local_test.py")
SCR = os.environ.get("E12_SCRATCH", "/tmp/e12_local")
os.environ.setdefault("E6_FAKE", f"{SCR}/fake_input")
_s = importlib.util.spec_from_file_location("e6_local_test", E6); T = importlib.util.module_from_spec(_s); _s.loader.exec_module(T)


def run(path, epochs, wells, full):
    nb = json.load(open(path, encoding="utf8")); name = os.path.basename(path)[:-6]
    os.environ.update(ROGII_INPUT=T.FAKE, TRAIN_WELLS=str(wells), EPOCHS=str(epochs), ENCODER=os.environ.get("ENCODER", "tu-resnet18"), BS="8", TEST_LIMIT="3")
    work = f"{SCR}/work_{name}"; shutil.rmtree(work, ignore_errors=True); os.makedirs(work, exist_ok=True); os.chdir(work)
    ns = {"__name__": "__main__"}
    code = [(k, "".join(c["source"]) if isinstance(c["source"], list) else c["source"]) for k, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    t0 = time.time()
    for k, s in code:
        if not full and k >= 12: break
        if k == 4: continue
        s = s.replace("/kaggle/working/val_prob", f"{work}/val_prob")
        if k == 2:
            s = s.replace('os.environ.update(TRAIN_WELLS="40", EPOCHS="3", E7_VAL_N="10", TEST_LIMIT="10")', 'os.environ.update(E7_VAL_N="6")')
        if k == 6:
            for a in ("POOL = Pool(PROCS, maxtasksperchild=50)", "POOL = Pool(PROCS, maxtasksperchild=20)"): s = s.replace(a, "POOL = SerialPool()")
            s = s.replace("with Pool(PROCS) as _p:", "with SerialPool() as _p:"); ns["SerialPool"] = T.SerialPool
        if k == 8: s = s.replace("with Pool(PROCS) as _p", "with SerialPool() as _p")
        print(f"----- cell {k} ({time.time() - t0:.0f} s)", flush=True)
        exec(compile(s, f"{name}-cell{k}", "exec"), ns)
        if k == 2: ns["Pool"] = T.SerialPool; ns["SerialPool"] = T.SerialPool
        if k == 6: ns["CROP_FILES"] = [(f"{work}/crops_{q}_x.u8", f"{work}/crops_{q}_y.u8") for q in "ab"]
    print(f"===== {name} OK in {time.time() - t0:.0f} s", flush=True)
    return ns


if __name__ == "__main__":
    T.make_fake()
    ns = run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 6, len(sys.argv) > 4 and sys.argv[4] == "full")
