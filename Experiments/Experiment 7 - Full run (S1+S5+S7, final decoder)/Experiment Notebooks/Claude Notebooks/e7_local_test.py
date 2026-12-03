# Local CPU run of an E7 notebook (or an E6 one, for the before/after comparison) on the E6 fake data (Windows: serial pool).
# Usage: python e7_local_test.py <notebook.ipynb> <epochs> [wells] [full]
#   full = also validation + test inference (cells 12-16). Prints one MEM line per epoch: process private/USS memory and the
#   Python heap (tracemalloc), and writes <work>/mem.json.
import os, sys, json, time, shutil, tracemalloc, gc, importlib.util
import psutil
E6 = "D:/Machine Learning 1 Year Challenge/Kaggle/ROGII Wellbore curves recognition/Experiments/Experiment 6 - Training screens (GPU)/Experiment Notebooks/Claude Notebooks/"
_s = importlib.util.spec_from_file_location("e6_local_test", E6 + "e6_local_test.py"); T = importlib.util.module_from_spec(_s); _s.loader.exec_module(T)
PROC = psutil.Process(); REC = []


def probe(ep):
    gc.collect(); mi = PROC.memory_full_info(); cur, _ = tracemalloc.get_traced_memory()
    REC.append(dict(epoch=ep + 1, private_mb=round(mi.private / 1e6, 1), uss_mb=round(mi.uss / 1e6, 1), python_heap_mb=round(cur / 1e6, 2)))
    print("MEM", REC[-1], flush=True)


def run(path, epochs, wells, full):
    nb = json.load(open(path, encoding="utf8")); name = os.path.basename(path)[:-6]
    os.environ.update(ROGII_INPUT=T.FAKE, TRAIN_WELLS=str(wells), EPOCHS=str(epochs), ENCODER=os.environ.get("ENCODER", "tu-resnet18"), BS="8", TEST_LIMIT="3")
    work = f"D:/DevCache/e7_local_work/{name}"; shutil.rmtree(work, ignore_errors=True); os.makedirs(work, exist_ok=True); os.chdir(work)
    ns = {"__name__": "__main__", "_probe": probe}
    code = [(k, "".join(c["source"])) for k, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    t0 = time.time()
    for k, s in code:
        if not full and k >= 12: break
        if k == 4: continue                                           # data peek: needs b01 first well
        if k == 2:   # the smoke notebook overrides the env: keep the local sizes
            s = s.replace('os.environ.update(TRAIN_WELLS="40", EPOCHS="3", E7_VAL_N="10", TEST_LIMIT="10")', 'os.environ.update(E7_VAL_N="6")')
        if k == 6:
            for a in ("POOL = Pool(PROCS, maxtasksperchild=50)", "POOL = Pool(PROCS, maxtasksperchild=20)"): s = s.replace(a, "POOL = SerialPool()")
            s = s.replace("with Pool(PROCS) as _p:", "with SerialPool() as _p:"); ns["SerialPool"] = T.SerialPool
        if k == 8: s = s.replace("with Pool(PROCS) as _p", "with SerialPool() as _p")
        if k == 10: s = s.replace("    E6_RAM.append(cgroup_mem());", "    _probe(ep); E6_RAM.append(cgroup_mem());")
        print(f"----- cell {k} ({time.time() - t0:.0f} s)", flush=True)
        exec(compile(s, f"{name}-cell{k}", "exec"), ns)
        if k == 2: ns["Pool"] = T.SerialPool; ns["SerialPool"] = T.SerialPool
        if k == 6: ns["CROP_FILES"] = [(f"{work}/crops_{q}_x.u8", f"{work}/crops_{q}_y.u8") for q in "ab"]
        if k == 14 and "VAL_PROB_DIR" in ns: pass
    json.dump(REC, open(f"{work}/mem.json", "w"), indent=1)
    print(f"===== {name} OK in {time.time() - t0:.0f} s", flush=True)
    return ns


if __name__ == "__main__":
    T.make_fake(); tracemalloc.start(1)
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 6, len(sys.argv) > 4 and sys.argv[4] == "full")
