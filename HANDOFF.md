# Handoff: ROGII 2 — Wellbore Curve Tracing (state on 2026-11-26)

Competition: https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing. Deadline 2026-12-20 23:00 UTC, 5 submissions per day.

## Task in one line
The input is a scanned well-log TIFF (about 1,700 px wide, up to 280k px tall). The output is every curve as a polyline. The metric is Curve-PQ: 4 px tolerance, Hungarian matching inside 1,600-row windows, scored only inside the annotated zone.
Read `Resources/competition_files/AGENTS.md` first. The full rules are in `Resources/competition_files/competition_pages.md`.

## Working rules (agreed with the team lead, do not break)
1. **Start from the host baseline** `asimandia/rogii-baseline-unet-2gpu-local` and make **minimal, one-at-a-time changes** adapted from ROGII-1 top solutions. Do not design a new pipeline from scratch.
2. **All EDA and all runs happen in Kaggle notebooks**, pushed with `kaggle kernels push`. Do not download the training data locally.
3. **Data in notebooks:** the competition data cannot be attached. Use the datasets `asimandia/rogii-wellbore-train` and `asimandia/rogii-wellbore-test` (`dataset_sources` in kernel-metadata). Submit by uploading the file.
4. **GPU quota is limited.** The full host baseline takes **about 6.5 h** on 2×T4 (crops 10 min, training 14 × 14.4 min, validation 13 min, test 2.7 h). Before a long run, do a cheap smoke test, and estimate time from real logs, not from notebook descriptions.
5. After every experiment, update `README.md` (status and log), `Write-up/FINDINGS.md`, and the experiment's own `README.md`.

## Where things are
| Path | What |
|---|---|
| `README.md` | Project status, best scores, experiment log |
| `Write-up/FINDINGS.md` | All findings for the final write-up |
| `Advanced EDA/` | EDA notebook (`eda_src.py` → `rogii2-advanced-eda.ipynb`), report `EDA_v1_report.md`, outputs and figures in `output_v3/eda/` |
| `Resources/competition_files/` | AGENTS.md, metric.py, metric_native.rs, sample_submission.csv, competition_pages.md (rules, data, evaluation) |
| `Resources/ROGII2_public_notebooks/` | Host baseline notebook, `baseline_summary.md` (how it works and its weak points), `baseline_output/` (log, unet.pt) |
| `Resources/ROGII1_vs_ROGII2_comparison.md` | How the two competitions differ and what transfers |
| `Resources/ROGII1_writeups/` | About 65 ROGII-1 solution write-ups (full markdown) |
| `Resources/ROGII1_writeups_summary.md` | Top-10 summary and transferable ideas |
| `Resources/ROGII1_techniques_catalog.md` | All models and techniques across all write-ups, ranked for adoption in ROGII-2 |
| `Resources/ROGII1_top_code/` | Public code of ROGII-1 solutions (`INDEX.md`). Git repos are not committed; run `clone_repos.sh` |
| `Resources/kaggle_api_tools/` | Scripts that read Kaggle pages, rules and write-ups through `kagglesdk` (web fetch cannot render Kaggle) |
| `Experiments/_TEMPLATE .../` | Folder template for a new experiment |
| `Experiments/Experiment 1 - Host baseline + ROGII-1 minimal adaptations/` | Current experiment (see below) |

Experiment folder layout: `README.md`; `Experiment Notebooks/Claude Notebooks/` (notebooks + `kernel-metadata.json`); `Experiment Notebooks/GPT Notebooks/` (GPT material); `Experiment Results/vN/` (Kaggle outputs); `Experiment Review/` (zips for review).

## Scores so far
| Run | Local b12 (60 wells) | Public LB |
|---|---|---|
| Host baseline, unchanged | 0.4323 | 0.4161 |
Public LB top on 2026-11-21: 0.894.

## Key findings to use
- **Metric sensitivity** (EDA section 7, b12):
  - **Fragmentation inside a 1,600-row window is the most expensive error.** Cutting every 800 rows inside windows scores 0.32; cutting every 200 rows scores 0.02.
  - Merging is milder: neighbouring curves merged in pairs score 0.76.
  - Bridging gaps with straight lines costs almost nothing (0.98).
  - Shifts up to ±3 px are free; 5 px scores 0.58.
  - ⇒ Linking pieces into long curves is the main lever.
- Curves are y-monotone (0% backtracking). 69% of wells have crossings; b11 has the most and b12 very few, so b12 is an easy validation set.
- About 18% of images are binary or palette (no colour). A third of curves share a colour with another curve in the same well.
- 9 GT curves exceed the 2,000,000 px submission limit. Submissions must split long curves and drop curves with fewer than 2 points, or the metric rejects the file.
- ROGII-1 top lessons, by priority (details in `ROGII1_techniques_catalog.md`):
  1. Fresh samples every epoch.
  2. Bigger pretrained encoder (1st place ConvNeXt; 26th place EffNetV2 took RMSE 7.5 → 5.1).
  3. Flip TTA, then seed averaging.
  4. Synthetic data, mixed about 50% into training.
  5. Per-row distribution head with DP / forward-backward decoding.
  6. Choose final submissions by CV, not public LB.

## Experiment 1 status
Folder: `Experiments/Experiment 1 - Host baseline + ROGII-1 minimal adaptations/Experiment Notebooks/Claude Notebooks/`
- **v1** `e1-v1-baseline-allbatches.ipynb`: the 500 training wells come evenly from b01–b11 instead of b01 only, plus submission safety (`safe_split`). Pushed once and cancelled by the team lead, so it has no score.
- **v2** `e1-v2-fresh-wells-per-epoch.ipynb` (`kernel-metadata.json` points to it): v1 plus **a different 500 wells every epoch** (about 5,500 wells over 14 epochs). The next epoch's crops are built in CPU workers (`map_async`) while the GPU trains. Changes are tagged `[E1v1]` and `[E1v2]` in the code.
  - GPU smoke run (`foysalemonshanto/rogii2-e1-v2-gpu-timing`, cancelled at about 8 min): no errors up to the start of training. Crops took 456 s for 500 wells, and both GPUs were detected.
  - Not verified yet: the per-epoch "waited N s" line, peak RAM (two crop pools plus a concatenation, estimated 13–19 GB), and the end-to-end run.
  - A CPU smoke run (`foysalemonshanto/rogii2-e1-v2-smoke`: 20 wells, 3 epochs) may still be running. Check its log for errors.
  - Expected full runtime is about 6.5–7.5 h: crop building (10 min per epoch) should hide behind training (14.4 min per epoch).

## Next steps: strictly in this order
All notebooks are in `Experiments/Experiment 1 - Host baseline + ROGII-1 minimal adaptations/Experiment Notebooks/Claude Notebooks/`. Each subfolder has its own `kernel-metadata.json`, so push from inside that folder.

1. **Profiling run:** `profile/profile.ipynb`, about 10–15 min GPU. Uses 60 wells of crops. It measures:
   - the host training step split into CPU index / host-to-device / augmentation / forward / backward+step, with `DataParallel` on 2 GPU and with 1 GPU;
   - GPU utilisation during the host loop;
   - inference on 3 b12 wells split into decode / GPU predict / CPU skeleton+link.

   Reason: host training takes about 1.7 s per step for a 1.56M-parameter U-Net (expected 0.1–0.2 s), and test inference takes 2.7 h.
2. **Optimise from the profile, without changing results:** apply to the v2 notebook only the speed fixes the profile proves are needed. Candidates: drop `DataParallel` or use 1 GPU, prefetch or pinned memory for batches, more CPU workers for post-processing. Tag the changes `[E1v2-speed]`.
3. **Smoke run:** `smoke_gpu/gpu_timing.ipynb` (v2 with 500 wells, 3 epochs, 10 val and 10 test wells, a peak-RAM monitor). Rebuild it from the optimised v2 first (it is v2 plus one setup cell at the top and one RAM print at the end). Check for:
   - no errors;
   - the `epoch 2: fresh crops ... waited N s` line (N should be small);
   - the per-epoch time;
   - peak RAM under about 28 GB.

   `smoke_kaggle/smoke.ipynb` is the CPU version (20 wells), for logic only.
4. **Full run:** `e1-v2-fresh-wells-per-epoch.ipynb` (the parent folder's `kernel-metadata.json` points to it). Estimate the run time from the smoke log before pushing. Compare with the host baseline: local 0.4323, public LB 0.4161. Save outputs to `Experiment Results/v2/` and update the READMEs and FINDINGS.

Later, one change per version: flip TTA → seed ensemble → pretrained encoder → linking tuned against fragmentation.

## Kaggle CLI notes
`python -m kaggle ...` with `KAGGLE_CONFIG_DIR` pointing at your own `kaggle.json`. Credentials are never committed.
- Every `kernel-metadata.json` has `"id": "foysalemonshanto/..."`. If you push from your own Kaggle account, change the username part. The kernels mentioned above are private to that account.
- `kernels list --competition` returns "Not found" for this competition; use `kernels list -s rogii`.
- Competition forum topics return 403 through the API; the search API in `Resources/kaggle_api_tools/` works.
