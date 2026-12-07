# Builds the 4 E19 phase-1 CPU kernels from phase1_src.py with the E8 build_nb.write (cells_from / metadata unchanged).
# Usage: python build_phase1.py
import os, sys, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
import glob; E8 = glob.glob(os.path.abspath(os.path.join(HERE, "../../..")) + "/Experiment 8 *")[0] + "/Experiment Notebooks/Claude Notebooks"; sys.path.insert(0, E8)
import build_nb as b8
b8.HERE = HERE; b8.DATA = ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"]
SP = pd.read_csv(os.path.join(HERE, "../../../../Data split/split_v1.csv"), dtype={"id": str})
EVAL = SP[SP.split.isin(["DEV", "CONFIRM"])]
TRN = pd.concat([d.sample(min(20, len(d)), random_state=0) for _, d in SP[SP.split == "TRAIN"].groupby("kind")])
SRC = open(os.path.join(HERE, "phase1_src.py"), encoding="utf-8").read()
def src(wells, part, shard):
    s = SRC.replace('PART, SHARD = "PART_VALUE", "SHARD_VALUE"', f'PART, SHARD = "{part}", "{shard}"')
    return s.replace("WELLS = pd.read_csv(io.StringIO(WELLS_CSV)", f'WELLS_CSV = """{wells.to_csv(index=False)}"""\nWELLS = pd.read_csv(io.StringIO(WELLS_CSV)', 1)
FILES = ("e8_ceil.py", "donor_aug.py")
if __name__ == "__main__":
    b8.write("rogii2-e19-p1-a-dev", src(EVAL, "A", "DEV"), FILES)
    b8.write("rogii2-e19-p1-a-conf", src(EVAL, "A", "CONFIRM"), FILES)
    b8.write("rogii2-e19-p1-b", src(EVAL, "B", "ALL"), FILES)
    b8.write("rogii2-e19-p1-c", src(TRN, "C", "ALL"), FILES)
    print("eval wells", len(EVAL), EVAL.split.value_counts().to_dict(), "| C wells", len(TRN), TRN.kind.value_counts().to_dict())
