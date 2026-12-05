# E12 resources: HRNet-W48 + Coord-U-Net (ECG 14th place)

The code is in `Resources/run2_hrnet_coord_ecg14th/` (full training code). The companion experiment is E11 (ConvNeXtV2).

## Run 2: HRNet + Coord-U-Net (ECG 14th place, plus the 3rd-place variant)

### Main source: `Resources/run2_hrnet_coord_ecg14th/` (14th-place code)

**Model** (`stage2_model.py:426` `Net`):
- Encoder: `hrnet_w48.ms_in1k`, with `num_classes=0, global_pool=''`.
  - The 4 parallel branches are read by `encode_with_hrnet` (line 253).
  - Channels are [48, 96, 192, 384] at strides /4 to /32.
- Decoder: `MyCoordUnetDecoder` (line 114).
  - 4 stages, `[256,128,64,32]`.
  - Every block adds x/y coordinate channels running from -2 to 2.
- Final upsample: Conv3×3(32→128), then PixelShuffle(2), then ReLU. This takes /2 back to /1.
- Head: concat [decoder output, coordy, raw normalised RGB] = 36 channels, then two (Conv3×3 → ReLU) layers, then a 1×1 conv.
  - The head is gradient-checkpointed during training.
- Loss: BCE, `pos_weight = 10`.
- Options:
  - BN → GroupNorm swap (`norm_type='group'`) for small batches.
  - Encoder/decoder checkpointing.
- Trainer: `train_predictor_ddp.py` (DDP) and `predictor_trainer.py`.

**Evidence:** 14th-place writeup, ablation table:
- ResNet → HRNet-W48: Public LB went from ~18.22 to ~20.90 (+2.7).
- Higher resolution: +2.9.
- RGB skip + PixelShuffle + fusion head: +0.24.

### Lighter variant: 3rd place `Stage2HRNet` (`E11 Resources/run1_convnextv2_ecg3rd/models/stage2_net.py:190`)

- Encoder `hrnet_w32.ms_in1k` via `features_only`.
- `CoordUnetDecoder` with 4 stages.
- Config `stage2.py:71`: batch 2, 40 epochs, lr 1e-4, `use_coord_conv = True`.

### CoordUnetDecoder, other copies

- `Resources/coord_unet_ecg2nd/src/models/whole_model.py` (ECG 2nd place, which used hengck23's `MyCoordUnetDecoder`).
- 13th place also used a CoordConv-style U-Net.

## Writeups (`Resources/writeups/`)

1st, 2nd, 3rd, 13th and 14th place.

## Adapting to our pipeline (minimal change)

- **Kept as is:** E7 data, crops, S1/S5/S7 augmentation, DPPool, the RAM fixes, the E3 decoder, colour_rows and the filter.
- **Swapped:** only `model = ...`.
  - Their models take `batch['image']` uint8 RGB and return a sigmoid map.
  - Our output has **1 channel**, so `num_output_channels = 1`.
- **Loss:** E7 currently uses its own loss. Compare it with theirs (BCE, `pos_weight = 10`) in the smoke run. Their loss is the proven one.
- **Smoke run first:** about 5 min on Kaggle T4×2.
  - Measure VRAM, RAM and epoch time.
  - HRNet-W48 at full resolution is heavy. If it does not fit, fall back to W32 (3rd place) and/or checkpointing, both of which are in their code.
- Nothing goes to GPU without the user's OK.
