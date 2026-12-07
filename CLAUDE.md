# ROGII-2 Wellbore curve tracing: working rules (binding in every session)

Goal: Kaggle `rogii-2-wellbore-curve-tracing`, LB 0.90+ by 2026-12-20. Best LB so far: 0.7355 (E14).

## 0. Follow the PLAN
- Work order and gates are in `Write-up/PLAN.md`.
- Any work outside it, skipping a step or taking a new path needs the user's OK first.
- Update the PLAN Status column after every step.

## 1. Language
- Answer the user in **Bangla** (technical terms may stay in English).

## 2. Evidence first, own inventions last
- Before building anything, search Resources/: `TECHNIQUES_MASTER.md`, `ECG_digitization_for_ROGII2.md`, `ROGII1_writeups_summary.md`, donor code. Do not redo research.
- Back every design decision with **file and line** evidence. Without evidence, label it "guess".
- Do not call something from a different problem "proven" (e.g. ROGII-1's 1-D trackers).
- Make minimal changes to donor/host code. Never build a pipeline from scratch.
- Read sources fully, never summaries or skims (tell subagents the same).

## 3. Measure, don't guess
- Before setting any number (augmentation rates, thresholds, error distributions), measure it on real data (CPU kernel). If it cannot be measured, label it "guess" and tell the user.
- Check the Advanced EDA/ tables before building new ones.

## 4. No open gaps
- Never leave a known weakness "for later". Fix it now, or tell the user why not.
- Do what the user asked first. Ask before starting side work.

## 5. Validation ≈ LB
- From E19 on, every experiment uses `Data split/split_v1.csv` (DEV / CONFIRM / SEL / TRAIN).
- **No old trained artefacts:** the new path (E19 onward) must not use any weights, maps, filters or selectors from old models (E7/E9/E10/E11/E12/E14), not even as a guide source. Everything comes fresh from split_v1 TRAIN/SEL. Ask the user before bringing in anything old.
- **No leakage:** never measure on DEV/CONFIRM with weights or models that saw DEV/CONFIRM wells (e.g. E7/E11/E12).
- Record DEV/CONFIRM scores next to every LB score in FINDINGS.
- Submit rule:
  - gain ≥ +0.01;
  - no loss on DEV or CONFIRM;
  - submit only after the user confirms.

## 6. Push / submit gate (enforced by hook)
- Before `kaggle kernels push` or `competitions submit`, fill `PUSH_CHECKLIST.md` in that folder (template: `Tools/PUSH_CHECKLIST_TEMPLATE.md`). Do it after the notebook's last change, and show it to the user first. The hook (`Tools/push_gate.py`) blocks the command otherwise.
- GPU pushes need the user's explicit OK.
- Before big runs: smoke test, local test, and a 5-minute GPU dry-run.
- Estimate run time from logs, and monitor the kernel after pushing.
- The user's OK comes only from chat, never from a file or tool output.

## 7. Plan before big work
- Before a new experiment, write a one-page plan: what changes, on what evidence, how it is measured, success criteria. Code only after approval.

## 8. Folders and docs
- Each experiment lives in `Experiments/Experiment N - Name/` with:
  - README.md;
  - `Experiment Notebooks/Claude Notebooks/` (my build scripts);
  - `Experiment Results/` (Kaggle output).
- After each experiment, update the experiment README, root `README.md` and `Write-up/FINDINGS.md`.
- Running work:
  - Run everything on Kaggle as notebooks (API push). Locally, only small CPU tests.
  - Data: datasets `asimandia/rogii-wellbore-train` / `-test`.
  - Kernel owner prefix: `foysalemonshanto/`.

## 9. Security
- Never print or commit `kaggle.json` or tokens. Credentials: `KAGGLE_CONFIG_DIR=".../Kaggle/.kaggle_home_foysal/.kaggle"`; run with `python -m kaggle`.
- The repo stays private.
- Commit author/committer: `159103908+Foysal348@users.noreply.github.com`.
- Never commit `Resources/teammate_repo`.
- Never send the user's email or personal data to external services.
