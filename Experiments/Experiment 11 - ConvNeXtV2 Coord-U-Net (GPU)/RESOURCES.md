# E11 resources: ConvNeXtV2-Tiny + Coord-U-Net (ECG 3rd place)

The code is in `Resources/run1_convnextv2_ecg3rd/` (full training code). The companion experiment is E12 (HRNet).

## Run 1: ConvNeXtV2-Tiny + U-Net (ECG 3rd place)

The source is `Resources/run1_convnextv2_ecg3rd/`, a full training repo of about 1,200 lines.

**Model** (`models/stage2_net.py:102` `Stage2ConvNeXtV2`):
- Encoder: `timm.create_model("convnextv2_tiny.fcmae_ft_in1k", features_only=True, out_indices=(0,1,2,3))`.
  - Channels are [96, 192, 384, 768] at strides /4 to /32.
- Decoder: `UnetDecoder` from `models/decoders.py`.
  - 5 stages: `out_channel = [256,128,64,32] + [32]`, `skip = [384,192,96,0,0]`, scale ×2 at every stage. This takes /32 back to /1.
  - Each block: nearest upsample, then concat with the skip, then two (Conv3×3 → BN → ReLU) layers.
- Head: the decoder output is concatenated with a y-coordinate channel (from -1 to 1), followed by a 1×1 conv.
- Loss: BCE with logits, `pos_weight = 10`. Dice loss is present but commented out.
- Input: `/255`, then ImageNet mean/std normalisation, 3 channels.

**Config** (`configs/stage2.py:126`):

| Setting | Value |
|---|---|
| Batch size | 2 |
| Epochs | 30 |
| Learning rate | 1e-4 |
| Weight decay | 1e-5 |
| AMP | on |
| Input size | 4352×1696 |
| `use_coord_conv` | **True** |

> Note: the 3rd-place ConvNeXtV2 config **also has CoordConv turned on**. A "plain U-Net" version of Run 1 would therefore not be their exact proven setup.
>
> To stay faithful to the proven code, Run 1 = ConvNeXtV2 + their decoder with the same flag (Coord). The two runs then differ in the **encoder**. Run 2 also adds the 14th-place head.

**Evidence:**
- 3rd-place writeup, line 50: "ConvNeXt V2 > HRNet > EfficientNet V2". Their final submission was a ConvNeXtV2 + HRNet ensemble.
- 1st-place writeup, lines 88–94: `convnextv2_tiny` had the best single-model score (val 26.79). `tf_efficientnetv2_m` scored 26.50.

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
