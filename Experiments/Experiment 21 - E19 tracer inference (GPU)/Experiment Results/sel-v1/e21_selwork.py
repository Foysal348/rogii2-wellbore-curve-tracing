
import sys, json, numpy as np, pandas as pd, cv2
def work(a):
    sys.path[:0] = a["paths"]; import e3_decoder as E3, metric
    prob = cv2.imread(a["prob"], cv2.IMREAD_GRAYSCALE); img = cv2.cvtColor(cv2.imread(a["img"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    sol = pd.DataFrame({"id": [a["id"]], "curves": [a["gt"]], "zone": [a["zone"]], "Usage": ["Public"]}); rows = []
    for g, P in enumerate(a["grid"]):
        try:
            ch = E3.curves_from_prob(prob, img, **P)
            d = metric.score_per_well(sol, pd.DataFrame({"id": [a["id"]], "curves": [json.dumps(ch[:300])]}), "id", details=True)[a["id"]]
            rows.append(dict(id=a["id"], g=g, score=d[0], missed=d[2], spurious=d[3], n=len(ch)))
        except Exception as e: rows.append(dict(id=a["id"], g=g, score=float("nan"), err=repr(e)[:200]))
    return rows
