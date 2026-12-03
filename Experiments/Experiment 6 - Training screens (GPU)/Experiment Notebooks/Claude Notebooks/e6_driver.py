# Experiment 6 queue driver: at most 2 E6 GPU kernels at a time; pushes the queue in order, downloads each finished run's
# outputs to "Experiment Results/<run>/", logs everything to e6_driver.log. A failed run is logged and NOT retried here.
# Usage: python e6_driver.py S1 S2 S3 S5 S4 S6 S7 S8 S12     (runs already running/finished are watched via RUNNING below)
import os, sys, subprocess, time, json, threading
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "Experiment Results")
LOG = os.path.join(HERE, "e6_driver.log")
ENV = dict(os.environ, KAGGLE_CONFIG_DIR="D:/Machine Learning 1 Year Challenge/Kaggle/.kaggle_home_foysal/.kaggle")
MAX_GPU = int(os.environ.get("E6_MAX_GPU", 2))
RETRIES = {}
QSINCE, QWARNED = {}, set()
STOP_FILE = os.path.join(HERE, "e6_driver.stop")       # create this file to stop pushing new runs


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a))
    print(s, flush=True); open(LOG, "a", encoding="utf8").write(s + "\n")


def kg(*args, timeout=600):
    try:
        r = subprocess.run([sys.executable, "-m", "kaggle", *args], env=ENV, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"   # status -> UNKNOWN (retried next loop); push -> not "successfully" (retried)


def status(run):
    s = kg("kernels", "status", f"foysalemonshanto/rogii2-e6-{run.lower()}", timeout=120)
    for k in ("RUNNING", "QUEUED", "COMPLETE", "ERROR", "CANCEL"):
        if k in s: return k
    return "UNKNOWN:" + s[-120:]


MAPQ = []                                                  # runs whose npz maps still have to be downloaded (one at a time)
def download(run):
    """small files first (log, summary, CSVs, manifests); the npz maps are queued for one background downloader"""
    d = os.path.join(RES, run); os.makedirs(d, exist_ok=True)
    for attempt in range(3):
        out = kg("kernels", "output", f"foysalemonshanto/rogii2-e6-{run.lower()}", "-p", d, "-o", "-q", "--file-pattern", r"^(?!.*\.(npz|pt)$).*", timeout=3600)
        if os.path.exists(os.path.join(d, "e6_summary.json")) or attempt == 2: break
        log(run, "download retry:", out[-200:]); time.sleep(60)
    log(run, "downloaded:", sorted(os.listdir(d)), "| summary" if os.path.exists(os.path.join(d, "e6_summary.json")) else "| NO summary")
    # MAPQ.append(run)   # maps stay on Kaggle (E5 reads them via kernel_sources)
def map_worker():
    while True:
        if MAPQ:
            run = MAPQ.pop(0); t = time.time()
            kg("kernels", "output", f"foysalemonshanto/rogii2-e6-{run.lower()}", "-p", os.path.join(RES, run), "-q", "--file-pattern", r".*\.npz$", timeout=6 * 3600)
            log(run, f"maps downloaded in {(time.time() - t) / 60:.0f} min")
        time.sleep(30)


def main(queue, running):
    state = json.load(open(HERE + "/e6_driver_state.json")) if os.path.exists(HERE + "/e6_driver_state.json") else {}
    for r in running: state.setdefault(r, {"start": time.time()})
    def save(): json.dump(state, open(HERE + "/e6_driver_state.json", "w"), indent=1)
    threading.Thread(target=map_worker, daemon=True).start()
    log("start: queue", queue, "| watching", running)
    while queue or running:
        for r in list(running):
            st = status(r)
            if st == "QUEUED":
                QSINCE.setdefault(r, time.time())
                if time.time() - QSINCE[r] > 600 and r not in QWARNED: QWARNED.add(r); log(r, "STILL QUEUED for", int((time.time() - QSINCE[r]) / 60), "min")
            if st == "RUNNING" and r in QSINCE: log(r, "started RUNNING after", int((time.time() - QSINCE.pop(r)) / 60), "min queued")
            if st in ("RUNNING", "QUEUED") or st.startswith("UNKNOWN"): continue
            state[r]["end"] = time.time(); state[r]["status"] = st; save()
            log(r, "finished:", st, f"{(state[r]['end'] - state[r]['start']) / 3600:.2f} h since push")
            running.remove(r)
            if st != "CANCEL": threading.Thread(target=download, args=(r,)).start()   # download in the background: the slot is used at once
            QSINCE.pop(r, None); QWARNED.discard(r)
            if st == "CANCEL" and RETRIES.get(r, 0) < 5:   # user cancels of kernels stuck in QUEUED
                RETRIES[r] = RETRIES.get(r, 0) + 1; queue.append(r); log(r, f"re-queued at the back after {st} (re-push {RETRIES[r]} of 5)")
        while queue and len(running) < MAX_GPU and not os.path.exists(STOP_FILE):
            r = queue.pop(0)
            out = kg("kernels", "push", "-p", os.path.join(HERE, f"rogii2-e6-{r.lower()}"))
            log(r, "push:", out[-160:])
            if "successfully" not in out:
                queue.insert(0, r); log(r, "push refused, back in the queue"); break
            state[r] = {"start": time.time()}; save(); running.append(r)
        time.sleep(120)
    log("queue done")


if __name__ == "__main__":
    args = sys.argv[1:]
    run_now = [a[1:] for a in args if a.startswith("@")]      # @S0a = already running, just watch + download
    main([a for a in args if not a.startswith("@")], run_now)
