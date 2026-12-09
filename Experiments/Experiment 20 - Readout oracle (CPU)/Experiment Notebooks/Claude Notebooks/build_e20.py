# Builds the E20 CPU kernels (DEV, CONFIRM) from e20_src.py with the E8 build_nb.write (cells_from / metadata unchanged).
# Usage: python build_e20.py
import os, sys, glob, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
E8 = glob.glob(os.path.abspath(os.path.join(HERE, "../../..")) + "/Experiment 8 *")[0] + "/Experiment Notebooks/Claude Notebooks"; sys.path.insert(0, E8)
import build_nb as b8
b8.HERE = HERE; b8.DATA = ["asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"]
SP = pd.read_csv(os.path.join(HERE, "../../../../Data split/split_v1.csv"), dtype={"id": str})
EVAL = SP[SP.split.isin(["DEV", "CONFIRM"])]
SRC = open(os.path.join(HERE, "e20_src.py"), encoding="utf-8").read()
def src(shard, half=0):
    s = SRC.replace('SHARD = "SHARD_VALUE"', f'SHARD = "{shard}"').replace('HALF = int("HALF_VALUE")', f'HALF = int("{half}")')
    return s.replace("WELLS = pd.read_csv(io.StringIO(WELLS_CSV)", f'WELLS_CSV = """{EVAL.to_csv(index=False)}"""\nWELLS = pd.read_csv(io.StringIO(WELLS_CSV)', 1)
if __name__ == "__main__":
    for sh, nm in (("DEV", "dev"), ("CONFIRM", "conf")):   # [E20-v4] 4 kernels
        for h in (0, 1): b8.write(f"rogii2-e20-oracle-{nm}{h}", src(sh, h), ("e8_ceil.py",))
