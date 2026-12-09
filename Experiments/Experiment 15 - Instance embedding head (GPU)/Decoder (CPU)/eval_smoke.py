"""E15 decoder check on the smoke run's val wells: colour_rows c5 (thr 0.4, merge_px 10 / far 5) on the E15 prob map,
without and with the instance embedding (emb_w = px cost per unit embedding distance, emb_veto = merge veto).
Raw score (no filter) with the official metric, plus the miss kinds of work/e7diag/e7_where.py.
Usage: .venv/bin/python work/e15dec/eval_smoke.py <prob dir> <emb dir> [regress]
"""
import os, sys, json, glob, importlib.util
from multiprocessing import Pool
import numpy as np, pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "data"), os.path.join(ROOT, "src"), os.path.join(ROOT, "work", "e7diag")]
Image.MAX_IMAGE_PIXELS = None
import metric, colour_rows  # noqa: E402

PROB, EMB = sys.argv[1], sys.argv[2]
KW = dict(merge_px=10, merge_px_far=5)
CFGS = {"CR": {}, "E_w40_v1.0": dict(emb_w=40, emb_veto=1.0),
        "S1.0": dict(emb_split=1.0), "S1.0_w40_v1.0": dict(emb_split=1.0, emb_w=40, emb_veto=1.0),
        "S0.7_w40_v1.0": dict(emb_split=0.7, emb_w=40, emb_veto=1.0), "S1.5_w40_v1.0": dict(emb_split=1.5, emb_w=40, emb_veto=1.0)}
if os.environ.get("EMB_R"):
    for v in CFGS.values():
        v["emb_r"] = int(os.environ["EMB_R"])
E7 = os.environ.get("E7")          # optional E7 val_prob dir: adds CR on the E7 map (baseline of the team pipeline)


def load(wid):
    z = np.load(os.path.join(PROB, f"{wid}.npz")); p = z["prob"]
    x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
    if p.shape != (h, w):
        f = np.zeros((h, w), np.uint8); f[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p; p = f
    e = np.load(os.path.join(EMB, f"{wid}.npz"))
    img = np.asarray(Image.open(os.path.join(ROOT, "data", "train_images_b12", f"{wid}.tif")).convert("RGB"))
    return p, (e["y"], e["x"], e["e"].astype(np.float32) / 16), img


def score(gt, zone, curves, wid):
    pc = metric._parse_curves(json.dumps(curves, separators=(",", ":")), metric.ParticipantVisibleError, wid)
    return metric.score_well(gt, pc, zone, details=True, chunk=metric.WINDOW)


def run(job):
    wid, gt_cell, zone_cell = job
    p, emb, img = load(wid)
    if os.environ.get("MAP"):                       # score on another map (e.g. E7), embedding still from EMB
        z = np.load(os.path.join(os.environ["MAP"], f"{wid}.npz")); q = z["prob"]
        x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
        if q.shape != (h, w):
            f = np.zeros((h, w), np.uint8); f[y0:y0 + q.shape[0], x0:x0 + q.shape[1]] = q; q = f
        p = q
    gt, zone = metric._parse_curves(gt_cell, ValueError, wid), metric._parse_zone(zone_cell)
    out = {"id": wid}
    if E7:
        z = np.load(os.path.join(E7, f"{wid}.npz")); q = z["prob"]
        x0, y0 = (int(a) for a in z["offset"]); h, w = (int(a) for a in z["shape"])
        if q.shape != (h, w):
            f = np.zeros((h, w), np.uint8); f[y0:y0 + q.shape[0], x0:x0 + q.shape[1]] = q; q = f
        r = score(gt, zone, colour_rows.colour_row_curves(q >= 102, img, **KW), wid); out["CR_E7"] = r[0]
    for name, kw in CFGS.items():
        c = colour_rows.colour_row_curves(p >= 102, img, emb=emb, **KW, **kw)
        r = score(gt, zone, c, wid)
        out[name] = r[0]; out[name + "_n"] = len(c)
    return out


def regress(job):
    """without emb the patched colour_rows must give exactly the original output"""
    wid = job[0]
    p, emb, img = load(wid)
    spec = importlib.util.spec_from_file_location("cr0", sys.argv[4]); cr0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(cr0)
    a = colour_rows.colour_row_curves(p >= 102, img, **KW); b = cr0.colour_row_curves(p >= 102, img, **KW)
    c = colour_rows.colour_row_curves(p >= 102, img, emb=emb, **KW)       # emb given but emb_w 0 and no veto: same
    return wid, a == b, a == c


if __name__ == "__main__":
    sol = pd.read_csv(os.path.join(ROOT, "data", "train_curves_b12.csv"), dtype={"id": str}).set_index("id")
    ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(EMB, "*.npz")))
    ids = [i for i in ids if i in sol.index and os.path.exists(os.path.join(ROOT, "data", "train_images_b12", f"{i}.tif"))]
    jobs = [(i, sol.at[i, "curves"], sol.at[i, "zone"]) for i in ids]
    print("wells", len(ids), flush=True)
    with Pool(int(os.environ.get("PROCS", 5))) as pool:
        if sys.argv[3:4] == ["regress"]:
            for r in pool.map(regress, jobs[:3]):
                print("regress", r, flush=True)
            sys.exit()
        res = pd.DataFrame(pool.map(run, jobs))
    res.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("OUT", "eval_smoke.csv")), index=False)
    if "CR_E7" in res:
        d = res["CR"] - res["CR_E7"]; print(f"CR on E15 map vs CR on E7 map: {res['CR'].mean():.4f} vs {res['CR_E7'].mean():.4f} ({d.mean():+.4f})")
    for k in CFGS:
        d = res[k] - res["CR"]
        print(f"{k:12s} S {res[k].mean():.4f}  vs CR {d.mean():+.4f}  wins {(d > 1e-9).sum()} losses {(d < -1e-9).sum()}  curves {res[k + '_n'].mean():.1f}")
