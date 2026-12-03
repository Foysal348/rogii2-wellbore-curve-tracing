# Experiment 7 builder: one full-run notebook (+ a smoke variant) from the Experiment 6 screen protocol.
#   base      = build_e6.make_s0 (E4b + [E6] protocol: 90 E5 DEV/CONFIRM validation wells held out, final decoder scored)
#   training  = S1 parallel decoy + S5 thin GT + S7 photometric/robust-norm, combined ([E6-Sx] code copied from build_e6 / e6_aug.py)
#   [E7]      = full-run settings: 500 wells per epoch from the whole b01-b11 pool, 26 epochs, a checkpoint every epoch,
#               test inference + submission with the final decoder (E3, MIN_TRACK 1200, ACCEPT 12, DX_BASE 90), host linking off
#   [E7-mem]  = host-RAM leak fix (see README): glibc malloc settings (fixed 1 MB mmap threshold, 2 arenas) + malloc_trim,
#               DataParallel on 2 persistent threads instead of 2 new threads per step, workers recycled every 20 tasks,
#               per-epoch memory breakdown (cgroup anon/file, main-process anon, worker anon) and a linear projection
# Usage: python build_e7.py      -> rogii2-e7-full/, rogii2-e7-smoke/ (ipynb + kernel-metadata.json), diffs/E7_vs_E6S0.diff
import os, sys, json, copy, ast, difflib, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
R = "D:/Machine Learning 1 Year Challenge/Kaggle/ROGII Wellbore curves recognition/Experiments/"
E6_DIR = R + "Experiment 6 - Training screens (GPU)/Experiment Notebooks/Claude Notebooks/"
_spec = importlib.util.spec_from_file_location("build_e6", E6_DIR + "build_e6.py"); B6 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B6)
src, setsrc, rep, fence, funcs, edit = B6.src, B6.setsrc, B6.rep, B6.fence, B6.funcs, B6.edit
E4NB = json.load(open(B6.BASE, encoding="utf8"))     # E4b notebook: its test-inference cells (15, 16) come back in E7


def mfence(body):
    return "# [E7-mem] begin\n" + body.rstrip("\n") + "\n# [E7-mem] end\n"


MEM_TOP = mfence('''# Host-RAM leak fix. E6 screens: psutil 'used' (= total - available: anonymous memory, not page cache) rose ~1.3 GB per
# 200-well epoch in every variant, also in the last epoch when no crop worker was busy -> it is process memory of the
# training loop, plus worker growth while crops are cut. glibc keeps freed blocks of the many 1-30 MB numpy buffers
# (batches read from the crop memmap, TIFF/PNG decode, crops) inside its heaps once the dynamic mmap threshold has grown,
# and every new thread (nn.DataParallel starts 2 per step) may get its own heap. Fixed here for this process and every
# forked worker: blocks >= 1 MB are always mmap'ed (returned to the OS on free), at most 2 arenas, malloc_trim per epoch.
import ctypes, gc
os.environ.setdefault("MALLOC_ARENA_MAX", "2")            # for child processes started with exec (pip, nbconvert)
try:
    _LIBC = ctypes.CDLL("libc.so.6")
    _LIBC.mallopt(-8, 2)            # M_ARENA_MAX
    _LIBC.mallopt(-3, 1 << 20)      # M_MMAP_THRESHOLD 1 MB (a fixed value also switches the dynamic threshold off)
    _LIBC.mallopt(-1, 1 << 20)      # M_TRIM_THRESHOLD 1 MB
except (OSError, AttributeError): _LIBC = None
def trim(collect=True):
    """garbage-collect (main process only: in a forked worker gc would touch, and so copy, every inherited object) and give
    free heap memory back to the OS"""
    if collect: gc.collect()
    if _LIBC is not None: _LIBC.malloc_trim(0)
''')

MEM_REPORT = mfence('''def _anon(pid):
    try:
        for ln in open(f"/proc/{pid}/status"):
            if ln.startswith("RssAnon:"): return int(ln.split()[1]) * 1024
    except OSError: pass
    return 0
def mem_report():
    """GB: cgroup total / anon / file / shmem (memory.stat), anonymous memory of the main process and of all its children"""
    st = {}
    try:
        for ln in open("/sys/fs/cgroup/memory.stat"):
            k, v = ln.split(); st[k] = int(v)
    except (OSError, ValueError): pass
    try:
        import psutil; me = psutil.Process(); kids = me.children(recursive=True)
        main = _anon(me.pid) or me.memory_full_info().uss                 # (no /proc locally: unique set size)
        wk = sum(_anon(k.pid) for k in kids)
    except Exception: kids, main, wk = [], _anon(os.getpid()), 0
    return dict(cg=cgroup_mem(), cg_anon=st.get("anon", 0) / 1e9, cg_file=st.get("file", 0) / 1e9, cg_shmem=st.get("shmem", 0) / 1e9,
                main_anon=main / 1e9, workers_anon=wk / 1e9, n_workers=len(kids))
E7_MEM = []
''')

DP_POOL = mfence('''from concurrent.futures import ThreadPoolExecutor
class DPPool(nn.DataParallel):
    """nn.DataParallel whose replicas run on persistent threads (torch's parallel_apply starts a new thread per GPU and step)"""
    def parallel_apply(self, replicas, inputs, kwargs):
        devs = self.device_ids[:len(replicas)]
        if "_ex" not in self.__dict__: self.__dict__["_ex"] = ThreadPoolExecutor(len(self.device_ids))
        streams = [torch.cuda.current_stream(d) for d in devs]; grad = torch.is_grad_enabled()
        def run(i):
            torch.set_grad_enabled(grad); x = inputs[i]; kw = kwargs[i] if kwargs else {}
            with torch.cuda.device(devs[i]), torch.cuda.stream(streams[i]):
                return replicas[i](*(x if isinstance(x, (list, tuple)) else (x,)), **kw)
        return list(self.__dict__["_ex"].map(run, range(len(replicas))))
''')

EPOCH_MEM = mfence('''    trim(); _m = mem_report(); E7_MEM.append(_m)
    print(f"  [E7-mem] epoch {ep + 1}: cgroup {_m['cg']:.2f} GB (anon {_m['cg_anon']:.2f}, file {_m['cg_file']:.2f}, shmem {_m['cg_shmem']:.2f}) | "
          f"main anon {_m['main_anon']:.2f} GB | {_m['n_workers']} workers anon {_m['workers_anon']:.2f} GB", flush=True)
''')

END_MEM = mfence('''def _slope(k):
    v = [m[k] for m in E7_MEM[1:]]                           # epoch 1 is warm-up (allocator, cudnn, first crops)
    return float(np.polyfit(np.arange(len(v)), v, 1)[0]) if len(v) > 1 else float("nan")
E7_SLOPES = {k: _slope(k) for k in ("cg", "cg_anon", "main_anon", "workers_anon")}
print("[E7-mem] slopes GB/epoch (from epoch 2): " + ", ".join(f"{k} {v:+.3f}" for k, v in E7_SLOPES.items())
      + f"{'  <-- RISING' if E7_SLOPES['main_anon'] + E7_SLOPES['workers_anon'] > 0.1 else ''}", flush=True)
''')


def xfence(body):
    return "# [E7-fix] begin\n" + body.rstrip("\n") + "\n# [E7-fix] end\n"


FIX_TESTPROB = xfence('''# test prob maps (uint8, savez_compressed) -> test_prob/<id>.npz, for re-decoding on CPU without a new GPU run.
# Disk: val maps ~6 MB/well compressed (E6: 535 MB / 90 wells) -> ~6 GB for 1000 test wells. Cap 9 GB, so that with
# 26 checkpoints (~2.3 GB) and the val maps (< 3 GB) /kaggle/working stays below 15 GB; past the cap maps are skipped (logged).
TEST_PROB_DIR = os.path.abspath("test_prob"); TEST_PROB_MAX = float(os.environ.get("TEST_PROB_MAX", 9e9))
E7_TEST_BYTES = Value('d', 0.0)   # bytes written so far, shared with the workers (created before the pool forks)
def save_test_prob(prob, wid):
    import io
    try:
        b = io.BytesIO(); np.savez_compressed(b, prob=prob); n = b.tell()
        with E7_TEST_BYTES.get_lock():
            if E7_TEST_BYTES.value + n > TEST_PROB_MAX:
                print(f"WARNING [E7-fix] test prob map of {wid} not saved: cap {TEST_PROB_MAX / 1e9:.0f} GB reached", flush=True); return
            E7_TEST_BYTES.value += n
        os.makedirs(TEST_PROB_DIR, exist_ok=True); open(f"{TEST_PROB_DIR}/{wid}.npz", "wb").write(b.getvalue())
    except Exception as e: print(f"WARNING [E7-fix] test prob map of {wid} not saved: {e!r:.100}", flush=True)
''')

FIX_STATE = xfence('''# unet.pt = latest full state (resume: load model/opt/sched/scaler, continue at epoch + 1); checkpoints/unet_epNN.pt = weights only
E7_LAST_EP = -1
def save_state(ep):
    global E7_LAST_EP; E7_LAST_EP = ep
    torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep + 1,
                    epochs=EPOCHS, seed=SEED), "unet.pt.tmp")
    os.replace("unet.pt.tmp", "unet.pt")                                  # atomic: a crash while writing keeps the previous state
E7_VAL_S, E7_TEST_S = float(os.environ.get("E7_VAL_S", 15.0)), float(os.environ.get("E7_TEST_S", 12.0))   # s/well, conservative (E6: val 12.7 incl. host; smoke test ~9 with 2 GPUs)
E7_N_VAL = int(os.environ.get("E7_VAL_N", 0)) or len(E6_VAL); E7_N_TEST = min(len(TEST_MODES), TEST_LIMIT) if TEST_LIMIT else len(TEST_MODES)
E7_GUARD_T = T_START + 11 * 3600 + 20 * 60; E7_STOPPED = None
''')

FIX_GUARD = xfence('''    _need_s = ep_time + E7_N_VAL * E7_VAL_S + E7_N_TEST * E7_TEST_S   # one more epoch + validation + test
    if ep + 1 < EPOCHS and time.time() + _need_s > E7_GUARD_T:
        E7_STOPPED = ep + 1
        print(f"WARNING [E7-fix] time guard: training stopped after epoch {ep + 1}/{EPOCHS} (now {(time.time() - T_START) / 3600:.2f} h; next epoch "
              f"{ep_time:.0f} s + val {E7_N_VAL} x {E7_VAL_S:.0f} s + test {E7_N_TEST} x {E7_TEST_S:.0f} s would pass 11 h 20)", flush=True)
        break
''')

FIX_GTCHECK = xfence('''if _n < len(_need): print(f"WARNING [E7-fix] GT polylines cached for only {_n} of {len(_need)} training wells: the rest train on EMPTY thin labels", flush=True)
assert _n >= 0.99 * len(_need), f"GT cache incomplete: {_n} / {len(_need)}"
''')

FIX_ENC = xfence('''if net.encoder != ENCODERS[0]: print(f"WARNING [E7-fix] encoder fallback: {net.encoder} instead of {ENCODERS[0]} (pretrained weights could not be loaded)", flush=True)
''')


def make_e7(smoke):
    c = B6.make_s0("E7", 0)
    # ---------------- cell 2: memory fix first, full-run settings
    s = src(c, 2)
    s = rep(s, 'E6_RUN, E6_SEED = "E7", 0\n', 'E6_RUN, E6_SEED = "E7", 0   # [E7] full run\n')
    s = rep(s, "import json, os, sys, time, zipfile, zlib, subprocess\n", "import json, os, sys, time, zipfile, zlib, subprocess\n" + MEM_TOP)
    s = rep(s, 'int(os.environ.get("TRAIN_WELLS", 200)), 64, 46   # [E6] screen: 200 wells per epoch',
            'int(os.environ.get("TRAIN_WELLS", 500)), 64, 46   # [E7] full run: 500 wells per epoch from all b01-b11 wells (minus the 30 b11 validation wells)')
    s = rep(s, 'EPOCHS = int(os.environ.get("EPOCHS", 6))   # [E6] screen: 6 epochs, the final epoch is compared\n#',
            'EPOCHS = int(os.environ.get("EPOCHS", 26))   # [E7] full run: 26 epochs (E4 setting)\n#')
    s += MEM_REPORT
    if smoke:
        s = ('# [E7-smoke] small settings override the env defaults (40 wells x 3 epochs, 10 validation wells, 10 test wells)\nimport os\n'
             'os.environ.update(TRAIN_WELLS="40", EPOCHS="3", E7_VAL_N="10", TEST_LIMIT="10")\n') + s
    setsrc(c, 2, s)
    # ---------------- cell 6: S1 decoy + S5 thin GT in the crop sampler; worker memory; submission decoder
    edit(c, 6, "def crops_of(wid, ep=0):", B6.gt_cache_block("S1", False)
         + fence("S1", "# parallel decoy (8th + 23rd place), counters shared with the workers\n" + funcs("_vis_rows", "add_decoy")
                 + "E6_DECOY = (Value('i', 0), Value('i', 0))   # (crops tried, decoys applied)\n")
         + fence("S5", "# thin GT (ECG 2nd/3rd/14th): 1-px line mask rasterised from the GT polylines\n" + funcs("thin_mask"))
         + "def crops_of(wid, ep=0):")
    edit(c, 6, "    lo, hi = int(yy.min()), int(yy.max())\n", "    lo, hi = int(yy.min()), int(yy.max())\n"
         "    G = _gt_load(wid)[\"rows\"]; drng = np.random.default_rng(zlib.crc32(f\"{wid}-{ep}-s{SEED}-decoy\".encode()))   # [E6-S1] [E6-S5] GT polylines; decoy RNG\n")
    edit(c, 6, B6.CROP_LINE, B6.CROP_LINE + fence("S1", '''        if drng.random() < 0.25:   # p = 0.25 per crop; uses the mask PNG for the stroke width / label protection (as in S1)
            with E6_DECOY[0].get_lock(): E6_DECOY[0].value += 1
            if add_decoy(xs_[t, :h, :w_], ys_[t, :h, :w_], y0, x0, G, drng) is not None:
                with E6_DECOY[1].get_lock(): E6_DECOY[1].value += 1''')
         + "        ys_[t, :h, :w_] = thin_mask(G, y0, x0, h, w_)   # [E6-S5] label = 1-px GT line (set after the decoy, which needs the stroke mask)\n")
    edit(c, 6, "X.flush(); Y.flush(); del X, Y\n", "X.flush(); Y.flush(); del X, Y\n    del xs_, ys_; trim(False)   # [E7-mem] decoded TIFF / crops back to the OS before the next well\n")
    edit(c, 6, "POOL = Pool(PROCS, maxtasksperchild=50)", "gc.freeze()   # [E7-mem] objects that exist now are never scanned by gc again (no copy-on-write of them in the workers)\n"
         "POOL = Pool(PROCS, maxtasksperchild=20)   # [E7-mem] 20 tasks (80 wells): ~6 recycles per worker and 500-well epoch")
    edit(c, 6, "    t = time.time(); e3 = json.dumps(E3.curves_from_prob(prob, image), separators=(\",\", \":\")); t_e3 = time.time() - t   # [E4b] E3 decoder (submission)\n    if ex is None: return e3\n",
         "    if ex is None: return json.dumps(E3.curves_from_prob(prob, image, **E6_FINAL), separators=(\",\", \":\"))   # [E7] submission = final decoder\n"
         "    t = time.time(); e3 = json.dumps(E3.curves_from_prob(prob, image), separators=(\",\", \":\")); t_e3 = time.time() - t   # [E4b] E3 defaults (validation only)\n")
    # ---------------- cell 8: GT cache for every well of the run
    edit(c, 8, "ids = EPOCH_IDS[0]\n", B6.gt_cache_build("S1") + "ids = EPOCH_IDS[0]\n")
    # ---------------- cell 10: S5 pos_weight, S7, decoy counter, checkpoints, memory
    edit(c, 10, "pos_weight = torch.tensor(4.0, device=dev)", fence("S5", '''# pos_weight for the thinner positives: keep the total positive weight of the base (4 x mask-PNG share 0.039 of the E4 crops),
# i.e. 4 * 0.039 / (thin share of this run's epoch-1 crops), clipped to [4, 20]. Dice is unchanged.
E6_THIN = float(np.mean(Ytr)); E6_PW = float(np.clip(4.0 * 0.039 / max(E6_THIN, 1e-4), 4.0, 20.0))
print(f"[E6-S5] thin-GT positive share {E6_THIN:.4f} (mask PNG ~0.039) -> pos_weight {E6_PW:.2f}", flush=True)''') + "pos_weight = torch.tensor(E6_PW, device=dev)   # [E6-S5]")
    B6.v_s7(c)
    edit(c, 10, "class Amp(nn.Module):", DP_POOL + "class Amp(nn.Module):")
    edit(c, 10, "model = nn.DataParallel(Amp(net), device_ids=train_gpus) if", "model = DPPool(Amp(net), device_ids=train_gpus) if")
    edit(c, 10, '''        print("DataParallel did not work, training on one GPU:", repr(e)[:150]); model = Amp(net)''',
         '''        print("[E7-mem] DPPool failed, plain DataParallel:", repr(e)[:150], flush=True); model = nn.DataParallel(Amp(net), device_ids=train_gpus)
        try: model(torch.zeros(2 * len(train_gpus), 3, 64, 64, device=dev))
        except Exception as e:
            print("DataParallel did not work, training on one GPU:", repr(e)[:150]); model = Amp(net)''')
    edit(c, 10, "    E6_RAM.append(cgroup_mem());", "    print(f\"  [E6-S1] decoys applied {E6_DECOY[1].value} of {E6_DECOY[0].value} crops drawn for a decoy so far\", flush=True)\n"
         + EPOCH_MEM + "    E6_RAM.append(cgroup_mem());")
    edit(c, 10, '    # [E6] screen: only the final weights (unet.pt) are kept\n    #',
         '    os.makedirs("checkpoints", exist_ok=True); torch.save(net.state_dict(), f"checkpoints/unet_ep{ep + 1:02d}.pt")   # [E7] every epoch kept')
    edit(c, 10, "if nxt is not None: nxt.wait()", END_MEM + "if nxt is not None: nxt.wait()")
    edit(c, 10, "net.eval(); del Xtr, Ytr; drop_cache(0); drop_cache(1);", "net.eval(); del Xtr, Ytr; drop_cache(0); drop_cache(1); trim();   # [E7-mem]")
    # ---------------- [E7-fix] review fixes
    # (1) test prob maps saved (uint8, npz compressed) to test_prob/<id>.npz, capped so /kaggle/working stays < 15 GB
    edit(c, 6, "def post(args):", FIX_TESTPROB + "def post(args):")
    edit(c, 6, "    if ex is None: return json.dumps(E3.curves_from_prob(prob, image, **E6_FINAL), separators=(\",\", \":\"))   # [E7] submission = final decoder\n",
         "    if ex is None:\n        save_test_prob(prob, os.path.basename(path)[:-4])   # [E7-fix] test map kept for CPU re-decoding\n"
         "        return json.dumps(E3.curves_from_prob(prob, image, **E6_FINAL), separators=(\",\", \":\"))   # [E7] submission = final decoder\n")
    # (2) unet.pt = latest full training state (model + optimizer + scheduler + scaler); per-epoch checkpoints stay weights-only
    edit(c, 10, '    torch.save(net.state_dict(), "unet.pt")                    # [E1v2-mem] checkpoint every epoch: a crash keeps the weights',
         '    save_state(ep)                                             # [E7-fix] latest full state (model, opt, sched, scaler)   # [E1v2-mem] checkpoint every epoch: a crash keeps the weights')
    edit(c, 10, "E6_GEN = torch.Generator(device=dev);", FIX_STATE + "E6_GEN = torch.Generator(device=dev);")
    edit(c, 10, '    net.load_state_dict(torch.load(os.environ["WEIGHTS"], map_location=dev))',
         '    _sd = torch.load(os.environ["WEIGHTS"], map_location=dev); net.load_state_dict(_sd["model"] if "model" in _sd else _sd)   # [E7-fix] full state or weights only')
    edit(c, 10, 'else:\n    torch.save(net.state_dict(), "unet.pt")\n', 'else:\n    save_state(E7_LAST_EP)   # [E7-fix] keep the full state in unet.pt\n')
    # (2b) training time guard: stop before an epoch whose end + validation + test would pass 11 h 20
    edit(c, 10, "    except ImportError: pass\n", "    except ImportError: pass\n" + FIX_GUARD)
    # (3) loud warnings: GT pickle missing/unreadable, GT cache incomplete, encoder fallback
    edit(c, 6, "    except (OSError, EOFError, pickle.UnpicklingError): return dict(rows=[], hard=np.zeros((0, 2), np.float32))",
         "    except (OSError, EOFError, pickle.UnpicklingError) as e:\n"
         "        print(f\"WARNING [E7-fix] GT polylines of {wid} could not be loaded ({e!r:.80}): its thin labels are EMPTY\", flush=True)\n"
         "        return dict(rows=[], hard=np.zeros((0, 2), np.float32))")
    edit(c, 8, "ids = EPOCH_IDS[0]\n", FIX_GTCHECK + "ids = EPOCH_IDS[0]\n")
    edit(c, 10, 'print(f"[E4] encoder {net.encoder}', FIX_ENC + 'print(f"[E4] encoder {net.encoder}')
    # ---------------- cell 14: validation (E3 defaults + final decoder; host linking off; smoke: first E7_VAL_N wells)
    s = src(c, 14)
    s = rep(s, 'E6_HOST_SPLITS = set(os.environ.get("E6_HOST_SPLITS", "DEV,CONFIRM").split(","))',
            'E6_HOST_SPLITS = set(os.environ.get("E6_HOST_SPLITS", "").split(",")) - {""}   # [E7] host linking off by default (24 s CPU/well)')
    s = rep(s, 'assert list(val["id"]) == list(E6_VAL["id"]) and list(val["split"]) == list(E6_VAL["split"]), "validation sample differs from E6_VAL"\n',
            'assert list(val["id"]) == list(E6_VAL["id"]) and list(val["split"]) == list(E6_VAL["split"]), "validation sample differs from E6_VAL"\n'
            'if int(os.environ.get("E7_VAL_N", 0)): val = val.iloc[:int(os.environ["E7_VAL_N"])].reset_index(drop=True)   # [E7] smoke: fewer wells\n')
    s = rep(s, 'for name in ("e3", "e3final", "host"):', 'for name in ("e3", "e3final") + (("host",) if E6_HOST_SPLITS else ()):   # [E7] host only if asked')
    s = rep(s, "train_h=E6_TRAIN_H, val_h=E6_VAL_H, host_splits=sorted(E6_HOST_SPLITS))",
            "train_h=E6_TRAIN_H, val_h=E6_VAL_H, host_splits=sorted(E6_HOST_SPLITS),\n"
            "               mem=[{k: round(v, 3) for k, v in m.items()} for m in E7_MEM], mem_slopes=E7_SLOPES)   # [E7-mem]")
    s = rep(s, "val_prob_mb=sum(r[\"nbytes\"] for r in res) / 1e6)",
            "val_prob_mb=sum(r[\"nbytes\"] for r in res) / 1e6, dec_s_e3final=float(np.mean([r[\"t_e3f\"] for r in _ok] or [0])))   # [E7] + final decoder time")
    setsrc(c, 14, s)
    # ---------------- cells 15, 16: test inference with the final decoder (E4b cell 16), then the summary
    c[15]["source"] = src(E4NB["cells"], 15) + "\n`[E7]`: the submission uses the final decoder (E3 with MIN_TRACK 1200, ACCEPT 12, DX_BASE 90).\n"
    setsrc(c, 16, src(E4NB["cells"], 16).rstrip("\n") + '''
# [E7] summary of the whole run
SUMMARY["test_h"] = (time.time() - t0) / 3600; SUMMARY["test_wells"] = len(paths)
SUMMARY["stopped_after_epoch"] = E7_STOPPED; SUMMARY["test_prob_gb"] = E7_TEST_BYTES.value / 1e9   # [E7-fix]
SUMMARY["total_h"] = (time.time() - T_START) / 3600; SUMMARY["cgroup_ram_end_gb"] = cgroup_mem(); SUMMARY["mem_end"] = mem_report()   # [E7-mem]
json.dump(SUMMARY, open("e7_summary.json", "w"), indent=1, default=float)
print(f"[E7] done: train {SUMMARY['train_h']:.2f} h, validation {SUMMARY['val_h']:.2f} h, test {SUMMARY['test_h']:.2f} h, total {SUMMARY['total_h']:.2f} h | "
      f"end memory {SUMMARY['mem_end']}", flush=True)
''')
    head = ("# Experiment 7 full run: S1 decoy + S5 thin GT + S7 photometric, final decoder" + (" (SMOKE: 40 wells x 3 epochs, 10 val, 10 test)" if smoke else "") + "\n"
            "Base: Experiment 6 screen protocol on E4b. `[E7]` = full-run settings (500 wells per epoch, 26 epochs, every checkpoint kept, "
            "test inference and submission with the final decoder). `[E6-S1]`, `[E6-S5]`, `[E6-S7]` = the three training changes as in the E6 screens "
            "(the decoy is applied with the mask PNG, then the label is replaced by the thin GT). `[E7-mem]` = host-RAM leak fix and per-epoch memory breakdown.\n\n")
    c[0]["source"] = head + src(c, 0).split("\n\n", 1)[1]
    for x in c:
        if x["cell_type"] == "code": x["outputs"] = []; x["execution_count"] = None
    return c


def write(cells, slug):
    nb = copy.deepcopy(B6.base); nb["cells"] = cells
    for x in cells:
        if x["cell_type"] == "code": ast.parse("".join(x["source"]))
    os.makedirs(HERE + slug, exist_ok=True)
    txt = json.dumps(nb, indent=1, ensure_ascii=False); json.loads(txt)
    open(HERE + f"{slug}/{slug}.ipynb", "w", encoding="utf8").write(txt)
    md = {"id": f"foysalemonshanto/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
          "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
          "dataset_sources": ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"], "competition_sources": [], "kernel_sources": []}
    open(HERE + f"{slug}/kernel-metadata.json", "w").write(json.dumps(md, indent=1))


if __name__ == "__main__":
    full, smoke = make_e7(False), make_e7(True)
    write(full, "rogii2-e7-full"); write(smoke, "rogii2-e7-smoke")
    os.makedirs(HERE + "diffs", exist_ok=True)
    ref = B6.code_lines(B6.make_s0("S0a", 0))
    open(HERE + "diffs/E7_vs_E6S0.diff", "w", encoding="utf8").write("\n".join(difflib.unified_diff(ref, B6.code_lines(full), "E6-S0a", "E7", lineterm="", n=1)) + "\n")
    print("ok: rogii2-e7-full, rogii2-e7-smoke written; all code cells parse")
