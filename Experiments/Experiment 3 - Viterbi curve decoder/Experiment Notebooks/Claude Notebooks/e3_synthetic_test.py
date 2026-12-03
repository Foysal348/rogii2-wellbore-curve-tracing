# Synthetic test: y-monotone curves with crossings, a noisy probability map with gaps and blobs; host linking vs E3 decoder.
import sys, os, json, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "../../../../Resources/competition_files"))
import metric, host_linking as HL, e3_decoder as E3

COLS = np.array([[220, 30, 30], [30, 30, 220], [20, 150, 20], [0, 0, 0], [200, 0, 200], [230, 140, 0], [0, 160, 160], [120, 60, 0]])

def make_well(seed, H=8000, W=700, n=6):
    rng = np.random.default_rng(seed); y = np.arange(H)
    prob = np.zeros((H, W), np.float32); img = np.full((H, W, 3), 255, np.uint8); gts = []
    for k in range(n):
        y0 = int(rng.integers(0, H // 4)) if rng.random() < 0.4 else 0; y1 = H - (int(rng.integers(0, H // 4)) if rng.random() < 0.4 else 0)
        yy = y[y0:y1]
        x = (rng.uniform(80, W - 80) + rng.uniform(-0.03, 0.03) * (yy - y0)
             + rng.uniform(20, 120) * np.sin(yy / rng.uniform(200, 900) + rng.uniform(0, 6))
             + rng.uniform(5, 30) * np.sin(yy / rng.uniform(40, 120) + rng.uniform(0, 6)))
        x = np.clip(x, 5, W - 6)
        gts.append(np.column_stack([x, yy])[::5].round(1).tolist() + [[float(x[-1]), float(yy[-1])]])
        on = np.ones(len(yy), bool)
        for _ in range(int(rng.integers(3, 10))):                     # gaps in the probability map
            a = int(rng.integers(0, len(yy))); on[a:a + int(rng.integers(5, 150))] = False
        dashed = rng.random() < 0.25
        if dashed: on &= (np.arange(len(yy)) % 30) < 20
        for d in (-1, 0, 1):
            xi = np.clip(np.rint(x + d).astype(int), 0, W - 1)
            v = rng.uniform(0.5, 1.0, len(yy)) * (1.0 if d == 0 else 0.7)
            prob[yy[on], xi[on]] = np.maximum(prob[yy[on], xi[on]], v[on])
            img[yy, xi] = COLS[k % len(COLS)]
        # steep parts: fill horizontally between rows so the line stays connected
        xi = np.rint(x).astype(int)
        for r in np.flatnonzero(np.abs(np.diff(xi)) > 1):
            if on[r]:
                a, b = sorted((xi[r], xi[r + 1])); prob[yy[r], a:b + 1] = np.maximum(prob[yy[r], a:b + 1], 0.8)
    for _ in range(H // 100):                                         # blobs (text, grid) and speckle
        cy, cx = int(rng.integers(0, H - 20)), int(rng.integers(0, W - 20)); h, w = rng.integers(3, 15, 2)
        prob[cy:cy + h, cx:cx + w] = np.maximum(prob[cy:cy + h, cx:cx + w], rng.uniform(0.3, 0.9))
    prob += rng.normal(0, 0.08, prob.shape).astype(np.float32)
    prob = (np.clip(prob, 0, 1) * 255).round().astype(np.uint8)
    return prob, img, gts

def host_curves(prob, img, thr=0.35, dx=60):
    P = dict(HL.HOST, THRESHOLD=thr, DX_BASE=dx)
    return HL.stage_b(HL.stage_a(prob >= int(thr * 255), img, P["MIN_LINK"]), P)

def evaluate(fn, wells):
    sol, sub, t = [], [], 0.0
    for k, (prob, img, gts) in enumerate(wells):
        t0 = time.time(); c = fn(prob, img); t += time.time() - t0
        H, W = prob.shape
        sol.append(dict(id=str(k), curves=json.dumps(gts), zone=json.dumps([[0, 0, W, H]]), Usage="Public"))
        sub.append(dict(id=str(k), curves=json.dumps(c, separators=(",", ":"))))
    det = metric.score_per_well(pd.DataFrame(sol), pd.DataFrame(sub), "id", details=True, n_jobs=1)
    d = np.array([v for v in det.values() if v is not None])
    return d.mean(0), t / len(wells)

if __name__ == "__main__":
    N = int(os.environ.get("N_SYN", 8))
    wells = [make_well(s, n=4 + s % 5) for s in range(N)]
    E3.curves_from_prob(wells[0][0][:200], wells[0][1][:200])          # numba compile
    for name, fn in [("host E2 (thr .35, dx 60)", host_curves), ("E3 decoder", E3.curves_from_prob)]:
        (s, p, m, sp), t = evaluate(fn, wells)
        print(f"{name:26s} score {s:.4f} | pairs {p:.2f} missed {m:.2f} spurious {sp:.2f} | {t:.2f} s/well", flush=True)
