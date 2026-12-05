"""ROGII 2 Submission Gate: a local web app that decides whether a candidate is worth a submission.

Run:   .venv/bin/python repo/Tools/rogii_gate/server.py            (from the project folder)
Open:  http://127.0.0.1:8790

What it does
- Gate: compares a candidate's per-well local scores with a baseline's on the SAME wells (paired). Mean gain overall,
  on DEV and on CONFIRM (and per batch when known), paired bootstrap probability that the gain is real, the share of
  wells that get worse, and a correction for pipeline parts whose local gain overestimates the LB (the learned curve
  filter: -0.04 to -0.06 in E9). The verdict protects the PRIVATE board (70 % of the test wells): a candidate passes
  only when the gain holds on both independent splits, not just on average.
- Score: upload a predictions CSV (id,curves) for b12 wells; it is scored with the official metric against the local
  train_curves_b12.csv and saved as a per-well file the gate can use.
- Kaggle: submissions, leaderboard top, your kernels (cached; credentials are read from token.txt into the child
  process environment only, never sent to the browser).
- Submit: only after a SUBMIT verdict and a typed confirmation; the file must pass validate_submission.py first.
"""
import csv, glob, io, json, math, os, random, re, subprocess, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PROJ = os.path.dirname(REPO)
KAGGLE = os.path.join(PROJ, ".venv", "bin", "kaggle")
PY = os.path.join(PROJ, ".venv", "bin", "python")
COMP = "rogii-2-wellbore-curve-tracing"
SCORED_DIR = os.path.join(REPO, "Tools", "rogii_gate", "scored")
os.makedirs(SCORED_DIR, exist_ok=True)
DEADLINE = "2026-12-20T23:00:00Z"
MIN_GAIN = 0.010                               # smallest local gain worth a submission (seed noise ~0.016 on 45 wells)
_cache, _lock = {}, threading.Lock()


# ---------------------------------------------------------------- per-well files
def per_well_files():
    pats = [os.path.join(REPO, "Experiments", "**", "per_well*.csv"), os.path.join(SCORED_DIR, "*.csv"),
            os.path.join(PROJ, "work", "**", "per_well*.csv")]
    out = []
    for p in pats:
        for f in glob.glob(p, recursive=True):
            out.append(os.path.relpath(f, PROJ))
    return sorted(set(out))


def read_rows(rel):
    path = os.path.join(PROJ, rel)
    if not os.path.abspath(path).startswith(PROJ):
        raise ValueError("path outside the project")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def configs(rel):
    """the (cfg, keep) groups inside a per-well file"""
    rows = read_rows(rel)
    if not rows:
        return []
    keys = {}
    for r in rows:
        k = (r.get("cfg", "") or "", r.get("keep", "") or "")
        keys[k] = keys.get(k, 0) + 1
    return [{"cfg": c, "keep": k, "n": n} for (c, k), n in sorted(keys.items())]


def series(rel, cfg, keep):
    out = {}
    for r in read_rows(rel):
        if (r.get("cfg", "") or "") != cfg or (r.get("keep", "") or "") != keep:
            continue
        s = r.get("score", r.get("S", ""))
        try:
            v = float(s)
        except ValueError:
            continue
        if math.isnan(v):
            continue
        out[r["id"]] = {"score": v, "split": r.get("split", ""), "part": r.get("part", "")}
    return out


# ---------------------------------------------------------------- gate statistics
def gate(base, cand, correction=0.0, n_boot=4000, seed=0):
    ids = sorted(set(base) & set(cand))
    if len(ids) < 5:
        return {"error": f"only {len(ids)} common wells: the two files must score the same wells"}
    d = [cand[i]["score"] - base[i]["score"] for i in ids]
    split = {i: (cand[i]["split"] or base[i]["split"]) for i in ids}
    part = {i: (cand[i]["part"] or base[i]["part"]) for i in ids}
    rng = random.Random(seed)

    def summary(sel):
        x = [d[k] for k, i in enumerate(ids) if sel(i)]
        if not x:
            return None
        m = sum(x) / len(x)
        boots = []
        for _ in range(n_boot):
            s = 0.0
            for _ in range(len(x)):
                s += x[rng.randrange(len(x))]
            boots.append(s / len(x))
        boots.sort()
        b = [base[i]["score"] for i in ids if sel(i)]; c = [cand[i]["score"] for i in ids if sel(i)]
        return {"n": len(x), "base": sum(b) / len(b), "cand": sum(c) / len(c), "delta": m,
                "delta_adj": m - correction, "p_gain": sum(v > correction for v in boots) / n_boot,
                "ci90": [boots[int(0.05 * n_boot)] - correction, boots[int(0.95 * n_boot)] - correction],
                "win": sum(v > 0.005 for v in x) / len(x), "loss": sum(v < -0.005 for v in x) / len(x),
                "worst": min(x)}

    res = {"n": len(ids), "all": summary(lambda i: True), "groups": {}}
    for name in sorted({v for v in split.values() if v}):
        res["groups"][name] = summary(lambda i, n=name: split[i] == n)
    for name in sorted({v for v in part.values() if v}):
        res["groups"][name] = summary(lambda i, n=name: part[i] == n)
    a = res["all"]
    groups = [g for g in res["groups"].values() if g]
    # verdict: the private board is 70 % of the test wells; demand the gain on every independent split
    # Calibrated on our own LB history: E9 A1 vs B was +0.006 locally (P 0.93) but -0.011 on the LB, so a small
    # positive mean is not enough. Demand a gain above the noise floor and a CI that excludes zero.
    reasons = []
    if a["delta_adj"] < MIN_GAIN:
        reasons.append(f"gain after correction {a['delta_adj']:+.3f} < {MIN_GAIN:+.3f} (noise floor)")
    if a["ci90"][0] <= 0:
        reasons.append(f"90% CI lower bound {a['ci90'][0]:+.3f} is not above zero")
    if a["p_gain"] < 0.95:
        reasons.append(f"bootstrap P(gain) {a['p_gain']:.2f} < 0.95")
    for name, g in res["groups"].items():
        if g and g["delta_adj"] < 0:
            reasons.append(f"{name} drops by {g['delta_adj']:+.3f}")
    if a["loss"] > 0.35:
        reasons.append(f"{a['loss']:.0%} of wells get worse")
    if not reasons:
        verdict = "SUBMIT"
    elif a["delta_adj"] > 0 and a["p_gain"] >= 0.80 and not any("drops" in r for r in reasons):
        verdict = "BORDERLINE"
    else:
        verdict = "DO NOT SUBMIT"
    res["verdict"], res["reasons"] = verdict, reasons
    res["wells"] = [{"id": i, "split": split[i], "part": part[i], "base": base[i]["score"],
                     "cand": cand[i]["score"], "delta": d[k]} for k, i in enumerate(ids)]
    res["correction"] = correction
    return res


# ---------------------------------------------------------------- scoring an uploaded predictions file (b12 only)
def score_predictions(csv_text, name):
    sys.path.insert(0, os.path.join(PROJ, "data"))
    import metric  # official metric
    import pandas as pd
    sol = pd.read_csv(os.path.join(PROJ, "data", "train_curves_b12.csv"), dtype={"id": str}).set_index("id")
    sub = pd.read_csv(io.StringIO(csv_text), dtype={"id": str})
    if not {"id", "curves"} <= set(sub.columns):
        return {"error": "the CSV needs columns id,curves"}
    rows, skipped = [], 0
    for wid, cell in zip(sub.id, sub.curves):
        if wid not in sol.index:
            skipped += 1; continue
        gt = metric._parse_curves(sol.at[wid, "curves"], ValueError, wid)
        pc = metric._parse_curves(cell if isinstance(cell, str) else "[]", metric.ParticipantVisibleError, wid)
        r = metric.score_well(gt, pc, metric._parse_zone(sol.at[wid, "zone"]), details=True, chunk=metric.WINDOW)
        if r is not None:
            rows.append({"cfg": name, "keep": "", "id": wid, "split": "", "part": "b12", "score": r[0],
                         "pairs": r[1], "missed": r[2], "spurious": r[3]})
    if not rows:
        return {"error": f"no b12 wells scored ({skipped} ids are not b12 wells with local ground truth)"}
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:60] or "upload"
    out = os.path.join(SCORED_DIR, f"per_well_{safe}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return {"file": os.path.relpath(out, PROJ), "n": len(rows), "skipped": skipped,
            "mean": sum(r["score"] for r in rows) / len(rows)}


# ---------------------------------------------------------------- kaggle (credentials only in the child env)
def kaggle(args, timeout=120):
    env = dict(os.environ)
    tok = os.path.join(PROJ, "token.txt")
    if os.path.exists(tok):
        env["KAGGLE_API_TOKEN"] = open(tok).read().strip()
    p = subprocess.run([KAGGLE] + args, capture_output=True, text=True, timeout=timeout, env=env)
    return p.returncode, p.stdout, p.stderr


def cached(key, ttl, fn):
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
    val = fn()
    with _lock:
        _cache[key] = (time.time(), val)
    return val


def parse_csv(text):
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith(("Warning", "Next Page Token"))]
    try:
        return list(csv.DictReader(lines))
    except Exception:
        return []


def submissions():
    rc, out, err = kaggle(["competitions", "submissions", "-c", COMP, "--csv"])
    return {"rows": parse_csv(out) if rc == 0 else [], "error": err.strip()[-300:] if rc else ""}


def leaderboard():
    rc, out, err = kaggle(["competitions", "leaderboard", COMP, "-s", "--csv"])
    rows = parse_csv(out) if rc == 0 else []
    return {"rows": rows[:25], "error": err.strip()[-300:] if rc else ""}


def kernels():
    rc, out, err = kaggle(["kernels", "list", "--mine", "--sort-by", "dateRun", "--page-size", "15", "--csv"])
    rows = parse_csv(out) if rc == 0 else []
    rows = [r for r in rows if "rogii" in (r.get("ref", "") + r.get("title", "")).lower()][:10]
    for r in rows:
        rc2, o2, _ = kaggle(["kernels", "status", r["ref"]], timeout=60)
        m = re.search(r'status "?KernelWorkerStatus\.(\w+)', o2)
        r["status"] = m.group(1) if m else "?"
    return {"rows": rows, "error": err.strip()[-300:] if rc else ""}


def experiments():
    """experiment log table from the team README"""
    rows = []
    try:
        for line in open(os.path.join(REPO, "README.md")):
            m = re.match(r"^\| (\d+) \| (.+?) \| (.+?) \| (.+?) \| (.+?) \| (.+?) \| (.+?) \|$", line.strip())
            if m:
                rows.append(dict(zip(["n", "name", "date", "status", "cv", "lb", "takeaway"], m.groups())))
    except OSError:
        pass
    return rows


def submit(rel, message, confirm, verdict):
    if confirm != "SUBMIT":
        return {"error": "type SUBMIT to confirm"}
    if verdict != "SUBMIT":
        return {"error": "the gate verdict for this candidate is not SUBMIT"}
    path = os.path.abspath(os.path.join(PROJ, rel))
    if not path.startswith(PROJ) or not os.path.isfile(path):
        return {"error": "file not found inside the project"}
    v = subprocess.run([PY, "-I", os.path.join(PROJ, "validate_submission.py"), path,
                        os.path.join(PROJ, "data", "sample_submission.csv"), os.path.join(PROJ, "data")],
                       capture_output=True, text=True, timeout=1800)
    if not v.stdout.startswith("PASS"):
        return {"error": "validation failed: " + (v.stdout + v.stderr)[-400:]}
    rc, out, err = kaggle(["competitions", "submit", "-c", COMP, "-f", path, "-m", message[:480]], timeout=1800)
    with _lock:
        _cache.pop("subs", None)
    return {"ok": rc == 0, "output": (out + err).strip()[-400:]}


# ---------------------------------------------------------------- http
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
            if u.path == "/api/files":
                return self._send(200, {"files": per_well_files()})
            if u.path == "/api/configs":
                return self._send(200, {"configs": configs(q["file"][0])})
            if u.path == "/api/overview":
                return self._send(200, {"deadline": DEADLINE, "experiments": experiments()})
            if u.path == "/api/submissions":
                return self._send(200, cached("subs", 300, submissions))
            if u.path == "/api/leaderboard":
                return self._send(200, cached("lb", 900, leaderboard))
            if u.path == "/api/kernels":
                return self._send(200, cached("kern", 180, kernels))
            if u.path == "/api/zips":
                zs = sorted(os.path.relpath(f, PROJ) for f in glob.glob(os.path.join(PROJ, "**", "*.csv.zip"), recursive=True)
                            if "/.venv/" not in f)
                return self._send(200, {"zips": zs[-200:]})
            return self._send(404, {"error": "not found"})
        except Exception as e:
            return self._send(500, {"error": repr(e)[:400], "trace": traceback.format_exc()[-800:]})

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            if u.path == "/api/gate":
                b = series(body["base_file"], body.get("base_cfg", ""), body.get("base_keep", ""))
                c = series(body["cand_file"], body.get("cand_cfg", ""), body.get("cand_keep", ""))
                return self._send(200, gate(b, c, float(body.get("correction", 0.0))))
            if u.path == "/api/score":
                return self._send(200, score_predictions(body["csv"], body.get("name", "upload")))
            if u.path == "/api/submit":
                return self._send(200, submit(body["file"], body.get("message", ""), body.get("confirm", ""),
                                              body.get("verdict", "")))
            return self._send(404, {"error": "not found"})
        except Exception as e:
            return self._send(500, {"error": repr(e)[:400], "trace": traceback.format_exc()[-800:]})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8790))
    print(f"ROGII Submission Gate on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
