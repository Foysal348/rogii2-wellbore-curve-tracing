# Experiment 7: full run (S1 decoy + S5 thin GT + S7 photometric, final decoder) with the host-RAM leak fixed

## What it is
`Experiment Notebooks/Claude Notebooks/build_e7.py` builds two notebooks from the E6 screen protocol (`build_e6.make_s0`, base E4b):
- `rogii2-e7-full`: TRAIN_WELLS 500 per epoch drawn from all b01-b11 wells (the 30 b11 validation wells removed; the 60 b12 are never trained on), EPOCHS 26, S1 + S5 + S7 combined, every epoch checkpoint kept (`checkpoints/unet_epNN.pt`), validation on the 90 E5 DEV/CONFIRM wells with E3 defaults and the final decoder (E3, MIN_TRACK 1200, ACCEPT 12, DX_BASE 90), val prob maps saved, host linking off (`E6_HOST_SPLITS` env turns it back on), test inference + `submission.csv.zip` with the final decoder, `e7_summary.json`.
- `rogii2-e7-smoke`: same code, 40 wells x 3 epochs, 10 validation wells, 10 test wells.
- Combination detail: the decoy (S1) is applied with the mask PNG (it needs the stroke width and protects label pixels), then the label is replaced by the 1-px thin GT (S5). Decoy RNG and crop positions are identical to S1.
- `diffs/E7_vs_E6S0.diff`: every change against E6 S0a. Tags: `[E7]` full-run settings, `[E6-S1/S5/S7]` training changes, `[E7-mem]` memory fix.
- `e7_local_test.py <ipynb> <epochs> [wells] [full]`: CPU run on the E6 fake data, one MEM line per epoch.

## The RAM leak (E1, E4, all E6 screens)
Evidence from the logs (`Experiment 6 .../Experiment Results/*/*.log`):
- psutil 7 `used` = total - MemAvailable, i.e. anonymous memory, not page cache. It rose in every E6 variant, 4.2-5.3 GB after epoch 1 to 10.5-14.0 GB after epoch 6 (~+1.3-1.5 GB per 200-well epoch). The variant barely matters (S0a/S0b without any change grew as much), so it is not S1/S5 code. cgroup `memory.current` rose less (+0.3-1.1/epoch) only because the kernel evicted page cache to make room.
- Epoch 6 has no crop prefetch (workers idle) and still adds +0.7 GB in 133 s, about the same rate per second as the other epochs: the training loop of the main process grows, plus extra growth in the workers while they cut crops.
- E1 (small U-Net) grew +0.47 GB/epoch the same way and died at epoch 44 (`used` 23.8 GB).
- No Python-level accumulation exists: locally (fake data, serial pool) tracemalloc's Python heap and the process memory stay flat per epoch (numbers below). So the growth is native heap.

Root cause (most probable; it cannot be reproduced on this Windows machine, glibc only): glibc malloc retention/fragmentation. The training loop allocates 1-30 MB numpy buffers every step (batch read from the crop memmap 9.4 MB + 3 MB label, torch.from_numpy copies) and the workers decode 100-600 MB TIFFs/PNGs and 16 MB crop arrays. After the first large free, glibc raises its dynamic mmap threshold (up to 32 MB), so these buffers come from the heap afterwards and freed space is not returned. `nn.DataParallel` starts 2 new threads every step (`parallel_apply`), which spreads allocations over up to 8 x cores arenas. The workers (maxtasksperchild=50 with chunksize 4 = 200 wells) live ~4 screen epochs and keep their heaps.

## Fix ([E7-mem])
1. `mallopt` at the top of the notebook (inherited by every forked worker): `M_MMAP_THRESHOLD` fixed at 1 MB (all big buffers mmap'ed and unmapped on free, dynamic threshold off), `M_ARENA_MAX` 2, `M_TRIM_THRESHOLD` 1 MB; `MALLOC_ARENA_MAX=2` in the env for exec'ed children.
2. `trim()` = gc.collect + `malloc_trim(0)` at the end of every epoch (main) and `malloc_trim` after every well in the workers (no gc there, it would copy every inherited object).
3. `DPPool`: `nn.DataParallel` whose replicas run on 2 persistent threads (grad mode, device and stream as in torch's parallel_apply) instead of 2 new threads per step. If it fails on the warm-up batch, plain DataParallel, then one GPU.
4. Workers recycled every 20 tasks (80 wells, ~6 times per 500-well epoch) and `gc.freeze()` before the pool forks.
5. Per-epoch memory line `[E7-mem]`: cgroup total/anon/file/shmem (memory.stat), main-process RssAnon, sum of worker RssAnon; slopes from epoch 2 at the end of training (`<-- RISING` if main + workers > 0.1 GB/epoch). These go into `e7_summary.json`.

## Local verification (CPU, fake data, serial pool)
`python e7_local_test.py rogii2-e7-smoke/rogii2-e7-smoke.ipynb 3 6 full` (tu-resnet18, 6 wells/epoch, BS 8; log `D:/DevCache/e7_smoke_full.log`): all cells ran, from training through validation (6 wells, both decoders, prob maps), test inference (3 wells) and the submission zip, in 1567 s.
| epoch | Python heap (tracemalloc) | process USS | private |
|---|---|---|---|
| 1 | 268.32 MB | 881 MB | 2015 MB |
| 2 | 268.35 MB | 663 MB | 1650 MB |
| 3 | 268.35 MB | 853 MB | 1985 MB |
The Python heap is flat (+0.03 MB). USS goes up and down with the Windows allocator, so it shows no trend in either direction. An 8-epoch before/after probe of the unfixed S5 notebook was also started; it died after epoch 1 when the machine ran low on RAM (both runs at once on 16.9 GB), so I have no local "before" curve. The "before" evidence is the Kaggle logs above.
Fake-data caveats: e3final scores 0.17 because the fake wells are shorter than MIN_TRACK 1200 rows. The submission has 0 rows because the fake sample_submission is empty.

Search of the winner code under `Resources/` (requested): none of the sources uses mallopt, malloc_trim or MALLOC_ARENA_MAX. The proven pattern there is DistributedDataParallel, one process per GPU (`ECG_digitization_code/Kaggle-2025-PhysioNet/src/train.py:190`, `PhysioNet-Competition/src/models/utils.py:103`, `PhysioNet_Digitization_of_ECG_Images/train_predictor_ddp.py:31`), plus torch DataLoader with `persistent_workers=True` (`physionet-ecg-image-digitization-3rd-place/train.py:137-143`, `PhysioNet-Competition/src/data/utils.py:117-127`) and gc.collect between phases (`PhysioNet-Competition/src/training/train_digi.py:396,473`). ROGII-1 top code only calls gc.collect (`ROGII1_top_code/03_tereka.../...submit.py:30`). So the allocator settings and DPPool are my own changes. Moving to DDP + DataLoader would be the proven route, but it is a larger rewrite of the memmap/prefetch pipeline. It is the fallback if the smoke still shows main-process growth.

What this does and does not show: it proves there is no Python-object leak (lists, caches, tensors kept) and that the E7 notebook runs end to end (training, validation with both decoders, prob maps, test inference, submission). It cannot show the glibc effect (Windows allocator, no fork, no CUDA/DataParallel). **The smoke run on Kaggle is the check:** the `[E7-mem]` lines must show main anon and workers anon flat after epoch 2 (slope < ~0.05 GB/epoch).

## Projection for the full run
Measured (E6 logs, 2 x T4, 200 wells/epoch): epoch 228-280 s with prefetch, 126-140 s without; epoch-1 crops 146-170 s for 200 wells; setup (zones/modes) 146-268 s; GT cache 63-65 s per 1019 wells; E4b smoke test 8.6 s/well (5 wells, flip TTA, E3).
Extrapolated (linear in wells):
| phase | estimate |
|---|---|
| setup + GT cache (~5000 wells) + epoch-1 crops (500 wells) | ~0.3 h |
| 25 epochs x ~640 s + last epoch ~340 s | ~4.5 h |
| validation 90 wells (E3 + final, no host) | ~0.2 h |
| test 1000 wells at 8.6-12 s/well | 2.4-3.3 h |
| **total** | **~7.4-8.3 h of the 11 h 50 min budget** (the test loop stops new wells at 11 h 30 and writes `[]`) |

RAM: without the fix, growth is ~5.5 MB per second of training (E6) -> ~3.5 GB per 500-well epoch; from ~5 GB `used` after epoch 1 the container (~24 GB anon where E1 died) would be reached around epoch 6. The fix is only worth pushing if the smoke shows flat anon. With a flat slope: anon ~5 GB in training, page cache of the 2 crop slots (2 x 8.4 GB at 500 wells, reclaimable, dropped with fadvise) and test-phase workers (4 x decoded images, < 4 GB) -> peak well under the limit. If the smoke still shows a slope s GB/epoch at 40 wells, scale it by 12.5 (500/40 wells) and multiply by 26: anything above ~0.7 GB/epoch at 500 wells is a blocker.

## Status
Built and tested locally only. Nothing pushed, nothing submitted. Next: push `rogii2-e7-smoke` (GPU), check the `[E7-mem]` slopes, then the full run.
