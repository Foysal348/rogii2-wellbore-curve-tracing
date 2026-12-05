# E11: ConvNeXtV2-Tiny Coord-U-Net (ECG 3rd place code)

Status: built, not pushed. Next: Kaggle smoke run `rogii2-e11-smoke` (needs the user's OK), then the 12 h run `rogii2-e11-full`.

Sources and evidence: `RESOURCES.md`. Builder: `Experiment 11 .../Claude Notebooks/build_donor.py` (builds E11 and E12).

## What was changed in the donor code (forced changes only)

```
E11 / E12 builder: donor training code (ECG 3rd place ConvNeXtV2 Coord-U-Net / ECG 14th place HRNet-W48 Coord-U-Net)
on the E7 notebook. Rule: the donor source stays the same; only what this competition forces is changed.

Kept from E7 (competition-specific, already proven on Kaggle): data reading, train/val split (90 val wells held out),
  crop sampler + memmap epochs + RAM fixes, E3 final decoder, validation with the competition metric, test + submission.
Taken from the donor, files written verbatim into donor/ inside the kernel: model, decoder, loss (BCE pos_weight 10
  inside the model), optimizer, scheduler, AMP, augmentation, (E12) grad clip 1.0 + EMA 0.999, (E11) best-by-val-loss.
Forced changes (each marked [DONOR-ADAPT] in the notebook):
  1. dataset: our wells instead of ECG pages -> crops from E7's sampler; label = 1-px GT line (E7 thin GT, = donor
     pixel_thickness 1). Crop 512 (wells are up to ~100k rows, a whole page does not fit), 16 crops/well.
  2. output channels 4 (ECG leads) -> 1 (curve). E11: cfg.num_output_channels = 1; E12: pixel_out Conv2d(32, 4) -> (32, 1).
  3. E12 only: segment-aware augmentation off (ECG segment ids do not exist here); the base ECGAugmentation runs with the
     donor yaml values. E11: albumentations pipeline verbatim (incl. its flips).
  4. epochs / batch: an "epoch" = 500 fresh wells x 16 crops (E7). Batch in pixels close to the donor (E11 2 pages,
     E12 1 page of 1696x4352 = 7.4 Mpx): E11 BS 28, E12 BS 14 crops of 512^2; epochs set to fit 12 h (from the smoke run).
  5. 2 x T4: nn.DataParallel (E7 DPPool) instead of the donor's single GPU / DDP; the loss of the replicas is averaged.
  6. E11: E7 decoy (S1), photometric (S7), scan_aug removed (not donor). E12: same.
  7. Per-step train metrics of the donor loop are not computed (logging only, 30 MB GPU->CPU per step).
  8. inference: E7 predict() calls the model on 0..1 floats and wants logits -> a wrapper gives the donor model 0..255
     ('image' as in the donor) and returns logits (E11: logit of the donor's sigmoid output; E12: donor 'pixel_logit').
```
