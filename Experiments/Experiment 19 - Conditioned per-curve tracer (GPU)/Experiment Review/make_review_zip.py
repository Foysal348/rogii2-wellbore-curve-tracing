# Builds E19_full_run_review.zip (repo-relative paths, so build_e19.py rebuilds the notebook from the unzipped tree).
import os, glob, zipfile, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(ROOT); E = "Experiments/Experiment 19 - Conditioned per-curve tracer (GPU)/"
L = []
def add(p):
    p = p.replace("\\", "/")
    if os.path.isfile(p) and os.path.getsize(p) < 3e6 and "__pycache__" not in p and p not in L: L.append(p)
G = lambda pat: [add(p) for p in glob.glob(pat, recursive=True)]
G("Experiments/*/Experiment Notebooks/Claude Notebooks/**/*.py"); G("Experiments/*/Experiment Notebooks/Claude Notebooks/**/*.diff")
G("Experiments/Experiment 11*/Resources/run1_convnextv2_ecg3rd/**/*")                          # ECG 3rd place donor as used (E11)
for d in ["physionet-ecg-image-digitization-3rd-place", "kaggle_ecg_digitization/src", "kaggle_ecg_digitization/configs", "PhysioNet-Competition/src", "PhysioNet-Competition/configs"]:   # 3rd / 5th / 7th place own code (no third_party)
    for ext in ("py", "md", "yaml", "yml", "txt", "cfg", "json"): G(f"Resources/ECG_digitization_code/{d}/**/*.{ext}")
for p in ["Resources/ECG_digitization_code/kaggle_ecg_digitization/README.md", "Resources/ECG_digitization_code/PhysioNet-Competition/README.md"]: add(p)
for p in [E + "Experiment Notebooks/Claude Notebooks/rogii2-e19-train/rogii2-e19-train.ipynb", E + "Experiment Notebooks/Claude Notebooks/rogii2-e19-train/kernel-metadata.json",
          E + "Experiment Notebooks/Claude Notebooks/rogii2-e19-train-smoke/rogii2-e19-train-smoke.ipynb", E + "README.md", E + "Experiment Review/REVIEW_README.md",
          "Data split/split_v1.csv", "Data split/README.md", "Data split/make_split.py", "Resources/competition_files/metric.py", "Resources/competition_files/competition_pages.md",
          "Write-up/PLAN.md", "Write-up/FINDINGS.md", "Resources/TECHNIQUES_MASTER.md", "Resources/ECG_digitization_for_ROGII2.md", "CLAUDE.md"]: add(p)
G(E + "Experiment Results/*.log"); G(E + "Experiment Results/smoke-v*/**/*.log"); G(E + "Experiment Results/smoke-v*/**/*.json")
G(E + "Experiment Results/guide-stats-v1/*.log"); G(E + "Experiment Results/guide-stats-v1/*.json")
L = [p for p in L if "teammate_repo" not in p and not re.search(r"kaggle\.json|channels_url|\.env$", p)]
BAD = re.compile(r"@gmail|KAGGLE_KEY|kkb-production|eyJhbGci", re.I)
for p in L:
    try: assert not BAD.search(open(p, encoding="utf-8", errors="ignore").read()), p
    except AssertionError as e: print("SECRET? skipped", e); L.remove(p)
out = E + "Experiment Review/E19_full_run_review.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in L: z.write(p, "repo/" + p)
print(len(L), "files", os.path.getsize(out) // 1024, "KB ->", out)
