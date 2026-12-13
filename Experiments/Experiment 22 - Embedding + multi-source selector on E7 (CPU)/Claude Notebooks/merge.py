"""Merge rogii2-e22-test-k1..k5 shards per policy -> work/e22/sub/<policy>.csv.zip (1000 wells, sample order)."""
import glob, json, os, sys, zipfile, pandas as pd

def rint(cell):   # metric wants whole-number coords; window-boundary points are interpolated floats
    return json.dumps([[None if q is None else [int(round(q[0])), int(round(q[1]))] for q in c] for c in json.loads(cell)], separators=(',', ':'))
B = "work/e22/test"; OUTD = "work/e22/sub"; os.makedirs(OUTD, exist_ok=True)
sample = pd.read_csv("data/sample_submission.csv", dtype={"id": str})
pols = sorted({os.path.basename(f)[6:-4] for f in glob.glob(f"{B}/k*/shard_*.csv")})
for p in pols:
    fs = sorted(glob.glob(f"{B}/k*/shard_{p}.csv")); assert len(fs) == 5, (p, fs)
    sh = [pd.read_csv(f, dtype={"id": str}) for f in fs]
    al = pd.concat(sh).drop_duplicates("id").set_index("id").curves     # each shard holds only its own ids
    miss = [w for w in sample.id if w not in al.index]; assert not miss, (p, len(miss))
    df = pd.DataFrame({"id": sample.id, "curves": [rint(al[w]) for w in sample.id]})
    f = f"{OUTD}/{p}.csv.zip"
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z: z.writestr("submission.csv", df.to_csv(index=False))
    print(p, len(df), f, os.path.getsize(f) // 2**20, "MB")
