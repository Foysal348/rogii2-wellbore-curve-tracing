# ROGII-1 public notebooks: what is new for ROGII-2

**Scope.** The top 30 ROGII-1 public notebooks by score (`kernels list --sort-by scoreAscending`, page 1, ranks 1–30), plus two post-competition re-runs by sankalpsthakur that the user asked for. Downloaded 2026-11-30.

**Scores.** The Kaggle API does not expose scores. Every score below comes from the notebook title or its text. Only ranks 1–30 are known for sure.

**Reference.** "New" means not already in `../ROGII1_deep_dive_for_ROGII2.md`.

**Transfer categories:**

| Code | Meaning |
|---|---|
| A | Minimal training change |
| B | Inference/CPU on saved probability maps |
| C | Bigger work |
| X | Does not transfer |

**Cell references.** "CELL n" is the notebook cell index, from 0. "L" is a line in a `.py` script.

**Skipped as exact duplicates.** The diff was 0 lines, so these downloads were deleted:

| Rank | Notebook | Identical to |
|---|---|---|
| 3 | `jiweiliu/rogii-v5-run4-sr-dual-t4` | `ROGII1_top_code/23_daxiongshu_github/run4/kernel/infer.py`, byte for byte |
| 5 | `tereka/rogii-exp417-gnll-five-groupkfold-submit` | `ROGII1_top_code/03_tereka_.../*.py` |
| 19 | `gufanmingmie/candidate-path-ensemble-with-residual-correction` | `ROGII1_top_code/25_gufanmingmie_.../*.py` |

---

## 0. Headline: the public LB here is mostly one forked pipeline

Twenty-two of the top 30 are forks of one notebook, "Contact-Gated Stratigraphic Alignment" (base: AmgedAlfaqih, §2). Their diffs against the base are mostly leaderboard probing:
- constant tweaks;
- a hard-coded +0.42 to +3.9 ft shift on public-test well `00e12e8b`;
- plotting appendices.

ky1ewan9's title gives public 6.348 and private 9.413 for the same notebook, and zhexinjiang, romanrozen and yaroslav probed single wells. Treat the public ranks as **overfit**.

The "contact override" in the base is a train/test same-well leak. pawanmali (CELL 7) quotes the host: the hidden test does not reuse train wells, so the leak does nothing on private.

The real strong entries are:
- 6th, k256net;
- 14th, keithtyser;
- the 1st- and 2nd-place re-runs by sankalpsthakur (private 5.639 and 5.570);
- pilkwang's private infrastructure;
- ahmad's PF group scoring.

---

## 1. Must-reads

### sankalpsthakur/rogii-u-net-anchor-dp-blend-5-570-private: private 5.570, public 5.912 (post-competition, user-requested)

**What it is.** A blend of two pipelines in one T4 session:
- the 1st-place pipeline (Ruby, `w5833946/submit-reproduce`), private 5.639;
- the 2nd-place pipeline (`tatamikenn/rogii-2nd-place-inference`), private 5.802.

**It is not the 23rd-place U-Net.** The attached datasets are Ruby's seven `w5833946/rogii-*` model sets plus `tatamikenn/rogii-2nd-place-weights`.

**Diff against the code we already have** (I checked both diffs myself):
- **CELLs 1–21** are Ruby's notebook, cell for cell. The only change is a mount-layout path resolver, `R()`/`RC()` in CELL 2.
- **CELLs 26–30** are the tatamikenn notebook. Exactly three lines differ in c001:
  - the two `kagglehub` downloads become the resolver;
  - the output path becomes `OUT_CSV = sub_2nd.csv`.
  - All model and decoding code is unchanged.
- **New code:**
  - **CELL 22** copies the 1st-place `submission.csv` to `sub_1st.csv`, then `globals().pop` + `gc.collect()` frees the 1st-place frames before the 2nd-place run loads its wells.
  - **CELL 25** defines a `%%second_place` cell magic. Each 2nd-place cell runs under try/except; after a failure the remaining cells are skipped and the 1st-place submission stays.
  - **CELL 32** blends with fixed weights `w1 = (1/5.639²)/(1/5.639² + 1/5.802²) = 0.5142` and `w2 = 0.4858`, i.e. inverse MSE of the **published private scores**. Before writing it:
    - checks the id set, order and finiteness;
    - computes sanity stats: correlation relative to an anchor, per-well RMS difference at q50/q90/max;
    - writes atomically (`tmp` then `os.replace`) and records the outcome in `blend_status.json`.

**Why it scores better (5.639 → 5.570).** Only because it averages two strong, partly decorrelated models. The text says per-well errors correlate 0.79 on random wells and 0.90 on the worst ones. No model or decoder changes.

**Caveat.** The weights come from private-LB scores, so this is a post-hoc choice, though it fits only one scalar.

**New vs the deep dive:**
- Cross-family averaging of the 1st and 2nd place gives about −0.07 RMSE.
- The fail-safe pattern for running two pipelines in one session.

**Transfer:**
- **B, process:** the guarded second pipeline, atomic write, status JSON and freeing memory between pipelines. This fits our RAM lesson.
- **X** for the coordinate averaging itself: it makes phantom curves under PQ.

### sankalpsthakur/rogii-alignment-u-net-re-run-5-639-private: private 5.639, public 5.980 (post-competition)

**What it is.** A verbatim re-run of Ruby's 1st-place inference. I checked the diff myself: the only changes are the `R()`/`RC()` resolver (CELL 2) replacing hard-coded `/kaggle/input/datasets/...` paths, and the markdown.

**Why its score differs.** It doesn't: it reproduces the original private 5.639 / public 5.980 exactly. CV 4.627, about 12 minutes on one T4.

**Facts not in the deep dive:**
- Kaggle mounts inputs under two layouts, `/kaggle/input/<slug>` (legacy, through the API) and `/kaggle/input/datasets/<owner>/<slug>`. Hard-coding one broke the first `cp`.
- BF16 is required to *train* ConvNeXt + BatchNorm, so a T4 cannot train it.

**Transfer: A (process).** Resolve every input path under both layouts and fail fast.

### k256net/public20th-private6th-pf-pf-pf-pf-and-bagging: private 6th, public 20th (rank 1)

**Method.** Many particle filters, fused by learned candidate selection:
- 3 PF families (v96, v97, v100);
- × 4–6 parameter banks;
- × 5 reference "representations": the typewell, the well's own prefix, ≤3 nearest neighbour wells, the top-5 wells by GR correlation, and the prefix grafted onto the typewell;
- × {plain, affine, dec10, anchor-free}.

That gives 91–103 candidate paths. They are fused by:
- an **L5 per-row attention selector** over candidate tokens;
- a TCN with an MDN-2 head.

The result is blended with a GR-free geometry anchor (BiGRU) and goes through an expansion de-shrink. There are two submit modes (A/B). Full read: 6,849 lines.

**Key techniques:**

**Batched GPU PF, `_smoother_core` (CELL 8/12):**
- Likelihood is GR `|d|^p`, optionally Student-t and tempered, × a rate prior × an anchor × `exp(w_nn·sim)`, where `sim` is a learned-embedding cosine emission (CELL 6, ±45 ft band, `w_nn` 0.01–0.02).
- **Genealogy full smoother:** stores int16 ancestors plus the fp32 delta at every step, then does one backward sweep.
- `ps_combo` reweights seeds by their distance to the anchor.
- Multi-GPU round-robin.
- Chunks are **length-sorted and sized against a VRAM budget**: `(nw+1)·S·Tmax·N·6 B ≤ FULL_VRAM_GB`.

**dec10 (CELL 17):** block-average the inputs by 10, run the PF, `np.interp` back. It is used both as a speed-up and as a *decorrelated ensemble member*.

**Seqfeat + L5 (CELL 16, model in CELLs 18–19):**
- Stride-16 bins.
- Each candidate token carries reliability slots (loglik, deviation from the typewell path, sibling diff, agreement).
- A **name-keyed sidecar `.cand.json`** keeps train/test candidate order in parity.
- An assert bans leaky columns.

**Ops:**
- Every stage is a subprocess.
- Per-(split, rep, bank) resume caches.
- `IMP_CACHE`: train structures are pickled once.
- Parquet is merged in streamed batches of 300k rows.
- Checkpoints are loaded one at a time.
- `os._exit(0)` avoids a CUDA teardown crash.
- A missing blend leg aborts the run.

**New vs the deep dive:**
- Candidate diversity comes from *input representations*, not only from parameters.
- A learned **per-row soft selector** over K tracks with per-candidate reliability tokens. The deep dive's B7 had only GBM/HMM rankers.
- dec-k as an ensemble member.
- Genealogy smoother.
- The VRAM-budget chunk sizing.

**Transfer:**

| Technique | Category | How it maps to ROGII-2 |
|---|---|---|
| Per-y-strip learned selector among candidate polylines | C | Viterbi under several priors, linker outputs, TTA maps. Targets identity swaps at crossings. |
| Reliability tokens without a net | B | Score each candidate by mean probability-map log-likelihood and by disagreement with consensus, then pick per segment. |
| Several emission transforms of the saved maps (raw, contrast-normalised, row-decimated) | B | Decode each and **select**, never average. |
| Length-sorted, budget-sized batching of windows | A (process) | Direct RAM/OOM fix. |
| MDN mixture-mean readout | X | Phantom curve. |
| Expansion de-shrink | X | RMSE artefact. |

### keithtyser/private-14th-rogii-construction-a-v1-submit: private 14th, 6.329 (rank 4)

**Method.** The submitted "Construction A" recipe, read in full (780 lines, `.py`). Per outer fold f:
1. `p0` = fixed-weight mix of 6 U-Net member families (`FOLD_P0_WEIGHTS`, L46).
2. A row XGBoost with 143 features and `base_margin = p0` (L642–647).
3. A per-well **gate V2** chooses XGB vs `p0` per well (L653–671).
4. Add `c96_f · (p96_block16 − p48_block16)`: a **scale-difference direction** between width-96 and width-48 U-Nets, with a negative coefficient of about −0.11 to −0.17 (L435–436).
5. Add `c64_f · (mean of W64 seeds − gated)`, with c ≈ 0.34–0.52 (L682–683).
6. Average the 5 fold formulas.

**Differences from the GitHub repo we have.** `14_keithtyser_github/submissions/recipes/construction_a.json` documents the same coefficients and roster. The notebook adds the deploy code:
- sha256 manifests on every dataset (L213–222);
- assertions that the recipe constants are reproduced, including that the standardised and raw coefficient conventions agree (L442–453, L485–508);
- a 2-GPU spawn shard with a sequential fallback that recomputes everything on `cuda:0` (L573–585);
- a note that a spawn child re-imports by module name, so the code directory must be on `sys.path` (L518–526);
- a decode temperature of 2.0 (L273).

**New vs the deep dive:** the "direction" stacking. Instead of averaging models, add a fitted multiple of the *difference* between two model variants (wide minus narrow, seed mean minus base).

**Transfer:**
- **X** for the coordinate version under PQ.
- **B**, possibly: in probability space, `p + c·(p_big − p_small)` on saved maps is cheap to try before decoding.
- **A (process):** hashed manifests and constant-reproduction asserts.

### pilkwang/rogii-development-tests (rank 2)

**Method.** The PF-family base (§2) plus six frozen private-dataset overlays (Spatial-SASN, Legendre temporal router, graph-TCN, datum head, dual BiMamba, structural field). Each overlay moves the trajectory by a tiny clipped "dose". CV ladder 15.91 → 9.21 (CELL 48). Full read: 8,641 lines.

**New techniques:**
- **Adaptive likelihood temperature from residual autocorrelation (CELL 15):** `n_eff = n(1−ρ1)/(1+ρ1)`, `T = clip(2/n_eff, 0.25, 4)`. This is a closed-form version of the deep dive's 21st-place "correlated emissions are overconfident".
- Seed-likelihood weighting at scales 3/5/8/12, plus an exact 1-D two-cluster split (CELL 15/41) used as a **bimodality detector**.
- Two-minimum offset scan with prefix trust (CELL 15).
- Disagreement-gated correction `gmax/(1+(d/s)²)`, auto-off when p95 > 25 (CELL 55).
- Oracle ladder plus worst-decile SSE share as a ceiling diagnostic (CELL 16).
- Legendre-coefficient residual heads (CELLs 60–65).
- FFT single-peak notch (CELL 15, off).

**Infrastructure:**
- A dependency vault: zip blobs with a sha256 manifest, safe extraction, stamp files (CELL 7).
- An **overlapped GPU subprocess on GPU 1** that runs while the CPU builds features (CELL 13, joined in CELL 57).
- Offline `mamba_ssm` wheels (CELL 67).

**Transfer:**
- **B:** the n_eff temperature for Viterbi path scores and candidate rescoring.
- **B:** bimodality as an "ambiguous crossing" flag.
- **B:** disagreement-gated fusion of two models' maps.
- **B, validation:** the oracle ladder for the post-processing ceiling.
- **A/B, minor:** FFT notch against grid lines in colourless scans.
- **A (process):** overlapped GPU subprocess and the vault.
- **C:** Legendre heads.

---

## 2. The PF-family base

### AmgedAlfaqih/high-scoring-reproducible (rank 26)

The base that the 22 forks copy. Read in full: 5,987 lines, CELLs 0–56.

**Pipeline:**
- **CELL 11, selector:**
  - PF with MOM 0.998, VN 0.002, PN 0.005, gs = clipped prefix residual std × 1.3, run as 128 seeds × 500 particles and weighted by `softmax(ll/scale)`;
  - 14-config beam;
  - a 6-code well selector.
- **CELL 14:** about 200 features from 2 numba PFs, 7 beams, multi-scale NCC (half-windows 8/15/25), and formation and dense kNN priors.
- **CELLs 15–25:** ridge stack over 3 LGB + 2 CatBoost, τ = 85 ft warm-up, SG(17, 3).
- **CELL 26:** selector, with the contact leak.
- **CELL 30:** robust IRLS degree-3 projection of U = TVT + Z, Cauchy weights, blended 0.75.
- **CELLs 33–43:** learned branch. It can be **any id-exact `submission.csv` from another dataset**.
- **CELL 48:** contact override (leak).
- **CELL 50:** visible-prefix "gold" self-calibration. It hides 50/65/75% of the prefix tail, scores about 150 candidates by `median + 0.1·std`, applies margin and consistency gates, and makes a ramped, clipped move.
- **CELL 51:** model-package gate `gmax/(1+(d/s)²)`.
- **CELL 52:** PF seed-branch midpoint hedge, mass ≥ 0.25, separation 4–40 ft.

**New:**
- Temperature-weighted selection of whole stochastic decodes.
- The ρ1/n_eff temperature, at L1116–1124.
- 2-cluster bimodality detection plus a decoy-shift prefix-trust test.
- Cauchy disagreement-gated fusion.
- Wheel-tag-checked offline install with a pickle-compatible fallback class shim (CELL 8).

**Transfer:**
- **B:** select among candidate decodes by tempered path log-likelihood.
- **B:** the n_eff correction.
- **B:** the ambiguity flag.
- **X:** the midpoint hedge (phantom), the contact leak, the geology stacks.

---

## 3. Per-notebook table: forks and others in the top 30

"Fork" means a diff against §2. Unless stated, the transfer is **X** (leaderboard probing or RMSE-only).

| Rank | Notebook (owner/slug) | Stated score | What changed vs the base, and what is new | Transfer |
|---|---|---|---|---|
| 6 | ahmadabdoumalickdiop/rogii-inference-offset-neighbor-v4 | LB 6.915 reference; OOF 8.17 → 7.39 | Not a fork; see §4. **Group-level PF scoring** with roughness and NCC, an offset-neighbour lever, gamma expansion. | B (see §4) |
| 7 | ayodejiibrahimlateef/rogii-v618-gs130-a142-b160-prefixwide | – | Fork. Gold α ×1.42 (CELL 50), hedge cap 1.6 (CELL 52). | X |
| 8 | ky1ewan9/public-score-6-348-private-9-413 | 6.348 public / 9.413 private | Fork. **CELL 53:** robust degree-4 polynomial with no intercept, so it passes through the last known point; Tukey-bisquare IRLS. **CELL 54:** boundary "fade", `−clip(gap, ±8)·exp(−Δ/τ)` with τ = 480, chosen by a 673-well sweep. Note: "the guards and fade moved the score more than any model". The public/private gap is an overfitting warning. | B, weak: an exp(−Δy/τ) continuity pull at tile or fragment seams |
| 9 | evgendvorkin/rogii-physics-lb-7-872-v48 | 7.872 | Fork plus Russian markdown. Tuned weights, gs ×1.6, PF averaged over 4 seeds, Q0522 probe; bug `EED=42`. Markdown: physics ≈ 7.87, ML ≈ 10.42. | X |
| 10 | daniilkrasnovvv/rogii-solution-on-6-390-in-lb | 6.390 | Fork. Hedge cap 3.5 plus a +0.42 ft shift on `00e12e8b`, guards disabled. | X |
| 11 | evansussex/rogii-public-score-frontier-lab-visuals | parent 6.568 | Fork. Q0522 with active guards, visuals. | X |
| 12 | my0705/rogii-stacked-ensemble-highscoring-6-391 | 6.391 | Fork. gs ×1.5, `w_sub1` 0.50, α ×1.75, Q0522. | X |
| 13 | romanrozen/rogii-smartest-solution | parent 6.568 | Fork. Hedge 1.8/4, +0.522 ft probe, guards commented out. | X |
| 14 | raunakdey07/rogii-robust-ensemble-v3 | – | Identical in content to evansussex. | X |
| 15 | raunakdey07/rogii-physics-informed-stacked-ensemble-v2 | – | Fork plus markdown. gs ×1.4, Q0522. Markdown describes "A27" but the code is Q0522. | X; the 2-cluster seed split is a B ambiguity flag (already in §2) |
| 16 | navazshfathi/best-score-roggi | (6.390 per blacklions) | Fork. gs ×1.5, `w_sub1` 0.55, a blind ±0.18 ft tilt, α ×2, Q0522. | X |
| 17 | kaiwalyaatulraut/rogii-solution | – | Fork with comments stripped, Q0522, visuals. | X |
| 18 | tamerlanomralinov/hahaha-det-agi | parent 6.568 | Fork with real engineering. **numba keeps a per-thread RNG seeded from OS entropy**, so threaded `@njit` was non-reproducible. Fix: `np.random.seed(sha256(id\|tag))` inside each kernel, plus a bitwise self-check (CELLs 11–18, 40–42). Backtests each post-layer in the regime it actually changes, enabled only if gain ≥ 0.25 over ≥ 25 wells (CELLs 53–55). **Offset-profile residual features**: misfit at 21 offsets around the prior, smoothed at 121/601 rows, giving argmin, gain and the profile (CELLs 56–58). Provenance report (CELL 72). | B: determinism; per-layer backtest; offset-profile features for a curve refiner or reranker |
| 20 | leonidzaporozhets/new-strategy-score-6-213 | 6.213 | Fork. Balanced cap 0.36, clip 28 (CELL 50); that is the whole diff. | X |
| 21 | iaztec/top-pf-config-branch-conservative-visuals | – | Fork with EDA (CELLs 3–12) and the cap tweak. Hold-last ≈ 15.9. | X |
| 22 | zhexinjiang/rogii-shift-275 | base 6.484 | Fork. +0.75 ft on one public well (CELL 57). | X |
| 23 | pawanmali/rogii-clean-ensemble-1 | – | Fork with the leak switched off (CELL 7). Quotes the host: the hidden test has no train wells. | X (useful fact only) |
| 24 | yaroslavkholmirzayev/rogii-contact-and-u-restore | R(0) 6.455, R(2.522) 6.419 | Fork. Explicit LB probing: R(s)² = R(0)² + p(s² − 2μs) gives the hidden mean residual. | X |
| 25 | raunakdey07/rogii-ultra-sub-6-rmse | 6.594 (header) | Fork. **CELLs 45–46:** blend weights that depend on distance since the anchor, fitted per bin by cross-fit over 773 wells. The markdown and code disagree. | B, weak: trust weights by distance from a seed or junction, as gating only |
| 27 | blacklions/well-level-gbdt-gate | anchor 6.390 | Fork plus CELLs 49–52: a GBR predicts per-well shift and slope coefficients. **Shrinkage by seed spread**, `1/(1+std/0.75)`. **Gate on mean and p90/median per-well** non-degradation. | B (process): accept a post-processing change only if p90 and median don't get worse; shrink corrections by seed disagreement |
| 28 | gerogezjz/rogii-guarded-pf-private-lb-8-798 | private 8.809 (rank 408) | Fork. **CELL 13:** "pseudo-typewell", which blends the well's own confident prefix GR into the emission template at weight 0.8 with a taper. **CELL 55:** confidence-scaled correction from PF spread. **CELL 9:** isolated `pip --target` install from one wheel that fails hard instead of falling back. **CELL 59:** output-root hygiene. | **B: self-calibrate the emission from the image's own confident segments** (ink colour and width per curve; for colourless pages, the stroke grey and width profile). Scale moves by seed/TTA spread. A (process): install hygiene |
| 29 | prvsiyan/rogii-public-frontier-blend-research-visuals | ref 6.390 | Fork. A probe generalised without IDs (CELL 48). **CELL 1:** a resolver that raises unless exactly one complete cache exists, which avoids a silent multi-hour fallback. Diagnostics capped in size for hidden-scale runs. | A (process): fail fast on a missing artifact |
| 30 | yusuketogashi/rogii-another-approch-2nd | – | Fork. A31 single-well tilt (CELL 54), sha256-asserted upstream output. | X (the hash-assert pattern is minor B10 hygiene) |

---

## 4. ahmadabdoumalickdiop/rogii-inference-offset-neighbor-v4 (rank 6, read in full: 869 lines, `.py`)

**Method.** A PF in the vertical-section coordinate (VS, not MD) with a dip state (L255–351):
- the dip prior averages a Theil-Sen local dip and an azimuth regression (L506–532);
- 3 configs × 6 regime/trend combos × 4 seeds = **72 groups of 800 particles**.

**Key idea: score the groups, not the particles** (header L4–20, L400–428). Each group is collapsed to its mean path, and only the 72 group means are scored:
- `raw = softmax(mean_ll, T = 0.007)`;
- `hybrid = softmax(z(ll) + 1.0·z(−roughness) + 0.5·z(windowed NCC), T = 0.5)`;
- `pred = raw + 0.75·(hybrid − raw)`.

Supporting details:
- Roughness is the mean |second difference| of the path.
- NCC is computed in non-overlapping 30-row windows.
- The header says never to use roughness or NCC to arbitrate single particles.
- The group dispersion is returned as an uncertainty, with Spearman 0.56 against |error| (L420–428).

**Offset-neighbour lever (L599–808).** Transfers a neighbour well's surface; leak guards exclude the same id, a centroid < 50 ft, or a path distance < 100 ft. The weight is the product of:
- `exp(−d/1400)`;
- a sigmoid of the PF dispersion;
- a sigmoid of the disagreement among the top-3 neighbours;

plus a hard cutoff at 2500 ft and a down-weight for extrapolation. Validated on 40 splits.

**Blending in increments, not levels** (L752–761): `anchor + cumsum((1−w)·Δp + w·Δq)`.

**Safety net:** a fallback `submission.csv` is written before each lever (L564–593, L798–852).

**New:**
- Hybrid scoring of candidate paths by likelihood + smoothness + windowed correlation, done on candidate means.
- Dispersion of the candidate pool as a confidence signal.
- Increment-space blending.
- Write the fallback submission first.

**Transfer:**
- **B, strongest single idea here:** rank candidate curve decodes by `z(path log-prob) + λ·z(−curvature) + μ·z(windowed agreement with the probability map / ink)`, picking the argmax rather than averaging.
- **B:** pool dispersion as an ambiguity/confidence feature.
- **B:** stitch fragments in increment space so seams don't jump.
- **A (process):** write a safe submission early, then overwrite it after each improvement.
- **X:** neighbour-well geology, the gamma 1.05 expansion.

---

## 5. Top new transferable findings, ranked

| # | Finding | Source | Category |
|---|---|---|---|
| 1 | Score candidate decodes by z(log-prob) + z(−curvature) + z(windowed map agreement), temperature-softmax, then **select** | ahmad L400–428; AmgedAlfaqih CELL 11 | B |
| 2 | n_eff = n(1−ρ1)/(1+ρ1) temperature for path scores built from correlated row emissions | pilkwang/Amged CELL 15, L1116–1124 | B |
| 3 | Learned per-row or per-strip selector over K candidate tracks, with reliability tokens | k256 CELL 16/18 | C (B without the net) |
| 4 | Candidate diversity from input representations and decimation (dec-k), not only parameters; select, don't average | k256 CELLs 8, 17 | B |
| 5 | Self-calibrate the emission from the image's own confident segments (per-curve ink model; colourless pages) | gerogezjz CELL 13 | B |
| 6 | Bimodality/ambiguity flag from 2-cluster splits of seed/TTA decodes; shrink moves by seed disagreement | Amged CELL 11/52; blacklions CELL 51 | B |
| 7 | Disagreement-gated fusion `w/(1+(d/s)²)` with a global off-switch at p95 | Amged CELL 51; pilkwang CELL 55 | B |
| 8 | Accept post-processing only if mean, p90 and median per-image do not degrade; backtest each layer in the regime it changes | blacklions CELL 51; tamerlan CELLs 53–55 | B (validation) |
| 9 | Seed numba RNG inside each `@njit` kernel; threads otherwise give nondeterministic decodes | tamerlan CELLs 11–18 | B (decode parity) |
| 10 | RAM/runtime ops: length-sorted VRAM-budget batching, a subprocess per stage, resume caches, overlapped GPU subprocess, fallback submission first, guarded second pipeline with atomic write, path resolver for both mount layouts | k256, pilkwang CELL 13, ahmad, sankalp 5.570 CELLs 22/25/32 | A (process) |
| 11 | Cross-family blend: 1st + 2nd place give private 5.639 → 5.570 with inverse-MSE weights. Families with per-well error correlation 0.79–0.90 still give a small gain | sankalp 5.570 | X as a coordinate average under PQ; the lesson is to ensemble across families in probability space |

**Still unaddressed:** recall (missed curves) and the colourless images. No public notebook touches curve count or instance detection. The only partial help for colourless pages is #5.
