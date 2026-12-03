# Experiment 1: Host baseline + ROGII-1 minimal adaptations

**Status:** done. full_11h50 died of OOM at epoch 44/47 (6.9 h); the epoch-43 checkpoint scores b12 **0.4838** with host linking (host 0.4323). Not submitted. **Reference:** host baseline local 0.4323 / public LB 0.4161 (host run 6.5 h on 2×T4).

## Idea
Start from the host notebook `asimandia/rogii-baseline-unet-2gpu-local` and add only minimal changes adapted from ROGII-1 top solutions, one change per version.

## Versions
| Version | Change (tag in code) | ROGII-1 source | Local b12 | LB |
|---|---|---|---|---|
| v1 | `[E1v1]` 500 training wells evenly from b01-b11 (was b01 only) + submission safety (split curves over 2M px, drop curves with fewer than 2 points) | data diversity (5th, 8th, 26th) | — (cancelled) | — |
| v2 | `[E1v2]` a fresh 500 wells every epoch (about all 5,498 wells over 14 epochs); the next epoch's crops are prefetched in CPU workers. Same RAM. | new samples every epoch (1st `SeqUNetDataset`, 2nd on-the-fly, 24th resampled jitter; 8th's memorisation lesson) | — | — |

## Planned next (one change each)
flip TTA (9th, 26th) → seed ensemble (4th, 26th) → pretrained encoder (1st ConvNeXt, 26th EffNetV2) → linking tuned against fragmentation (EDA: fragmentation inside windows is the costliest error)

## Folders
Claude notebooks in `Experiment Notebooks/Claude Notebooks/`; GPT notebooks in `Experiment Notebooks/GPT Notebooks/`; Kaggle outputs in `Experiment Results/vN/`; GPT review zips in `Experiment Review/`.

## Profiling run (2026-11-26, `hosen42/rogii2-e1-profile`, 7 min GPU, log in `Experiment Results/profile/`)
Training step (batch 64, 60 wells of crops, 30 timed steps after 5 warm-up):

| Setup | Step | index | h2d | aug | forward | backward+step | Epoch (500 steps) |
|---|---|---|---|---|---|---|---|
| Host: DataParallel 2×T4 | 1.61 s | 4 ms | 4 ms | 1 ms | 203 ms | 1,401 ms | ~807 s |
| 1 GPU, no DataParallel | 3.39 s | 4 ms | 4 ms | 1 ms | 453 ms | 2,924 ms | ~1,693 s |
| Host loop (util sampled) | 1.73 s | | | | 231 ms | 1,485 ms | ~863 s (host log: 864 s) |

GPU utilisation during the host loop: 98.9 % / 92.1 %. Data handling is under 1 % of a step; DataParallel is a 2.1× speed-up (keep it).
The step is GPU-compute bound and ~10× slower than expected for a 1.56M-parameter U-Net.

Inference, host weights, 1 GPU: f0341602 26k rows: decode 0.6 s, GPU predict 6.6 s, CPU post 4.3 s; f0380104 57k rows: 0.9 / 14.0 / 8.4 s; f03a9c39 98k rows: 2.7 / 25.6 / 18.3 s. GPU predict is the larger part. 4 CPU cores.

Diagnosis (hypothesis, to be confirmed by the smoke run): `amp = bfloat16 if torch.cuda.is_bf16_supported()`. A T4 (compute capability 7.5) has no native bf16, but `is_bf16_supported()` also returns True for emulation, so every conv runs on a slow path.
Fix `[E1v2-speed]`: bfloat16 only when compute capability >= 8, otherwise float16 (+ the GradScaler that was already there). The dtype is printed in the log. Nothing else changed (model, loss, data, post-processing, DataParallel, workers). fp16 vs bf16 is a numeric-precision change: results should be close, not bit-identical.

## GPU smoke run of optimised v2 (2026-11-26, `hosen42/rogii2-e1-v2-gpu-timing`, 37 min, outputs in `Experiment Results/v2-smoke/`)
500 wells per epoch, 3 epochs, 10 val + 10 test wells. No errors.
- `[E1v2-speed] autocast dtype: torch.float16 | GPU compute capability: (7, 5)`: the fix is active.
- First crops: 458 s for 500 wells. Epoch 1 training 492 s (host 807 s, so about 1.6× faster, not the ~10× hoped for: bf16 was one cause, not the only one).
- `epoch 2: fresh crops ... waited 117 s`, `epoch 3: ... waited 130 s`. Crop building (~458 s on 4 cores) is now about as long as training and competes with it for CPU.
- Epoch wall times: 492 s, 607 s, 471 s. Peak RAM 27.6 GB of 33.7 GB (close to the ~28 GB budget).
- 10 val wells: 85 s, score 0.4963 (3 epochs, 10 wells: not comparable with 0.4323). 10 test wells: 77 s.
- Full-run estimate from this log: crops 8 min + 14 epochs ~2.2 h + 60 val ~9 min + 1000 test ~2.1 h ≈ 4.5–5 h on 2×T4 (host: 6.5 h).

## Full run v2, version 1 (2026-11-26, `hosen42/rogii2-e1-v2-fresh-wells-per-epoch`, FAILED after 1 h 51 min; log in `Experiment Results/v2/`)
- Pushed 07:59 UTC, status ERROR at 10:09 UTC. First crops 449 s; epochs 1–10 trained normally (481 s each, waits for fresh crops 79–149 s; loss 1.497 → 0.452).
- During epoch 11: `DeadKernelError: Kernel died`, no Python traceback. No outputs (`unet.pt` was only saved after the last epoch).
- Cause (most likely, from the code; RAM was not logged per epoch): out of RAM. The main process kept this epoch's crops (32,000 × 256 × 256 × 4 B = 8.4 GB) plus the prefetched next epoch (another 8.4 GB) as ordinary memory, on top of CUDA and 4 workers holding whole well images. The smoke run already peaked at 27.6 of 33.7 GB; a set of large wells is enough to cross the limit.
- Fix `[E1v2-mem]` (data, order, model, loss and post-processing unchanged):
  - the workers write each well's crops into two memmap files on disk (slots A/B, alternating per epoch; well k → rows k·64 …); training reads its batches from them. Checked locally with stand-in crops: the arrays are identical to the old `np.concatenate` for 4 epochs of A/B swapping, and the files are removed afterwards;
  - `unet.pt` saved after every epoch, so a crash keeps the weights;
  - RAM used/available printed after every epoch;
  - the crop files go to the first non-tmpfs disk with room (`/kaggle/temp`, `/tmp/crops`, `/kaggle/working/crops`); the choice is printed.
- `smoke_gpu/gpu_timing.ipynb` rebuilt from the patched v2 (identical apart from the setup and RAM cells).

## full_11h50 notebook (2026-11-27): v2 (teammate's fp16 + memmap) + time guard + data selection
Path: `Experiment Notebooks/Claude Notebooks/full_11h50/` (own kernel-metadata, `foysalemonshanto/rogii2-e1-v2-full-11h50`).
- `[E1v2-budget]` no early stops. Only guard: test inference starts no new wells after 11 h 30 min (the rest are written as `[]`, so the zip is always written). A failed well is written as `[]`.
- `[E1v3-mode]` wells per epoch are drawn weighted by image mode so the training mix matches test: test is ~19% binary + ~18% palette vs ~5% + ~5% in train (EDA section 1).
- `[E1v3-zone]` crops are centred inside the annotated zone only. Positives use mask pixels inside the zone; background uses a random point of a zone rectangle. Fallback to host behaviour if a well has no zone. Checked locally on a synthetic well: no crop touches a curve outside the zone.
- Zones and image modes are read once at start in 4 processes (expected a few minutes; not yet timed on Kaggle).
- EPOCHS is still 14. Set it to 45–50 for a ~10 h run (see the time table in the chat notes / HANDOFF).

## full_11h50 run (2026-11-27, `foysalemonshanto/rogii2-e1-v2-full-11h50`, EPOCHS 47, log + checkpoints in `Experiment Results/v2-full-11h50/`)
- Setup: zones + modes 241 s; crop files in `/kaggle/temp`; epoch-1 mix colour 0.682 / binary 0.174 / palette 0.144 (train 0.904/0.052/0.044, test 0.624/0.192/0.184); 5,303 of 5,498 wells seen; first crops 396 s.
- Training: epoch 519 s at first, ~575–600 s by epochs 30–43; prefetch wait 0–1 s every epoch; loss 1.556 → 0.418 (epoch 43).
- RAM (psutil used) 4.3 GB after epoch 1 → 23.8 GB after epoch 43, about +0.47 GB per epoch, from the start. The kernel died in epoch 44: `DeadKernelError` in the log; the web Logs tab says "Your notebook tried to allocate more memory than is available". psutil still showed 9.4 GB available: the cgroup limit also counts memmap page cache and the long-lived Pool workers (likely leak: workers opening huge TIFFs). Fix carried to E4: `Pool(maxtasksperchild=50)`, cgroup RAM log, `posix_fadvise(DONTNEED)`.
- Outcome: checkpoints `unet_ep01.pt` … `unet_ep43.pt` saved (uploaded as private dataset `foysalemonshanto/rogii2-e1-checkpoints`). Only ~15–20 min of GPU (epochs 44–47) plus the final inference was really lost.
- ep43 + host linking: b12 0.4838 (E2 log, 60 b12 wells). +0.05 over the host from the training changes alone.
- A CPU inference smoke with ep43 produced a submission with only 3 test wells (TEST_LIMIT). Never submit it. CPU inference is ~3–4 min per well.

## Key lessons
- Estimate runtime only from real logs; project RAM to the last epoch plus test; any monotonic RAM growth is a blocker.
- Checkpoint every epoch.
