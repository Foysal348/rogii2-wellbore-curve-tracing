# Experiment 1: Host baseline + ROGII-1 minimal adaptations

**Status:** v1 cancelled by the user (no score); v2 built, waiting to be pushed. **Reference:** host baseline local 0.4323 / public LB 0.4161.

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
