# PhysioNet ECG Image Digitization

A deep learning solution for converting ECG images back into digital waveforms. This 3-stage pipeline handles diverse image sources including scans, mobile photos, and damaged documents.

## Overview

The pipeline consists of three stages:
1. **Stage 0**: Marker detection and image normalization
2. **Stage 1**: Grid detection and perspective rectification
3. **Stage 2**: Waveform prediction using HRNet-W48

## Requirements

- Python 3.10.16
- CUDA-capable GPU (at least 48GB+ VRAM for training)
- Strong CPU recommended (data loading and augmentation can bottleneck training)

> **Note**: Inference/prediction can run on a Kaggle P100 GPU with no issues.

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Structure

Download the dataset from: https://www.kaggle.com/competitions/physionet-ecg-image-digitization/data

The dataset consists of ECG images with corresponding waveform CSV files:

```
datasets/
├── train.csv                        # Training metadata (id, fs, sig_len)
├── test.csv                         # Test metadata
├── train/
│   └── [id]/
│       ├── [id].csv                 # Raw time-series for 12 leads
│       │                            # Columns: I, II, III, aVR, aVL, aVF, V1-V6
│       ├── [id]-0001.png            # Original color ECG (ECG-image-kit)
│       ├── [id]-0003.png            # Printed color, scanned color
│       ├── [id]-0004.png            # Printed color, scanned B&W
│       ├── [id]-0005.png            # Mobile photo of color print
│       ├── [id]-0006.png            # Mobile photo of laptop screen
│       ├── [id]-0009.png            # Mobile photo, stained/soaked print
│       ├── [id]-0010.png            # Mobile photo, extensively damaged
│       ├── [id]-0011.png            # Scanned with mold (color)
│       └── [id]-0012.png            # Scanned with mold (B&W)
└── test/
    └── [id].png
```

**Metadata fields in train.csv:**
- `id`: Sample identifier
- `fs`: Sampling frequency of the ECG signal
- `sig_len`: Full sequence length (10 seconds × fs for competition data)

## Quick Start: Inference with Pre-trained Model

If you just want to run inference using my trained model:

### 1. Download Pre-trained Checkpoints

Download the Stage 2 checkpoint:
- **Stage 2 (HRNet-W48)**: [Download from Kaggle](https://www.kaggle.com/datasets/sshiyu/2convs-epoch60)

Stage 0 and Stage 1 checkpoints are included in `archive/weight/`.

### 2. Generate Predictions

```bash
python demo-submission.py \
    --test_csv datasets/test.csv \
    --data_dir datasets \
    --rectify_stage0_checkpoint archive/weight/stage0-last.checkpoint.pth \
    --rectify_stage1_checkpoint archive/weight/stage1-last.checkpoint.pth \
    --stage2_checkpoint path/to/checkpoint_best.pth \
    --config config_predictor.yaml \
    --output submission.csv \
    --device cuda \
    --disable_cache
```

Options:
- `--no_tta`: Disable test-time augmentation (faster but slightly lower accuracy)
- `--no_einthoven`: Disable Einthoven's law correction for limb leads (II = I + III)

---

## Training from Scratch

If you want to train your own Stage 2 model:

### Step 1: Preprocess & Rectify Images

Rectify training images using the Stage 0 + Stage 1 pipeline:

```bash
python preprocess_rectify.py \
    --csv_file datasets/train.csv \
    --data_dir datasets \
    --output_dir ./rectified_images \
    --stage0_checkpoint archive/weight/stage0-last.checkpoint.pth \
    --stage1_checkpoint archive/weight/stage1-last.checkpoint.pth \
    --device cuda
```

### Step 2: Train Stage 2 Model

Train the waveform prediction model using Distributed Data Parallel (DDP):

```bash
OMP_NUM_THREADS=8 torchrun --nproc_per_node=8 train_predictor_ddp.py \
    --config config_predictor.yaml \
    --csv_file datasets/train.csv \
    --data_dir datasets \
    --rectified_dir rectified_images \
    --output_dir output_stage2 \
    2>&1 | tee training.log
```

**Parameter explanations:**
- `OMP_NUM_THREADS`: Number of OpenMP threads per process for CPU operations (data loading, augmentation). Set based on your CPU cores.
- `--nproc_per_node`: Number of GPU processes to launch. Set to your number of available GPUs.

> **Note**: Adjust these parameters based on your instance specifications. A common configuration is `OMP_NUM_THREADS = total_cpu_cores / num_gpus`.

### Step 3: Generate Predictions

```bash
python demo-submission.py \
    --test_csv datasets/test.csv \
    --data_dir datasets \
    --rectify_stage0_checkpoint archive/weight/stage0-last.checkpoint.pth \
    --rectify_stage1_checkpoint archive/weight/stage1-last.checkpoint.pth \
    --stage2_checkpoint output_stage2/checkpoint_best.pth \
    --config config_predictor.yaml \
    --output submission.csv \
    --device cuda \
    --disable_cache
```

## Project Structure

```
├── stage0_model.py          # Stage 0: Marker detection
├── stage0_common.py         # Stage 0: Inference utilities
├── stage1_model.py          # Stage 1: Grid detection
├── stage1_common.py         # Stage 1: Rectification utilities
├── stage2_model.py          # Stage 2: HRNet-W48 waveform predictor
├── predictor_dataset.py     # Training dataset with augmentations
├── predictor_trainer.py     # Training loop with EMA
├── train_predictor_ddp.py   # DDP training script
├── augmentations.py         # Segment-aware augmentation pipeline
├── augmentation_cache.py    # Memory-mapped cache for augmentations
├── preprocess_rectify.py    # Image rectification preprocessing
├── demo-submission.py       # Inference and submission generation
├── config_predictor.yaml    # Training configuration
├── requirements.txt         # Python dependencies
├── kaggle_writeup.md        # Detailed solution writeup
└── archive/
    └── weight/
        ├── stage0-last.checkpoint.pth
        └── stage1-last.checkpoint.pth
```

## Configuration

Key settings in `config_predictor.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_input_size` | [1696, 4352] | Input resolution (H, W) |
| `batch_size` | 1 | Per-GPU batch size |
| `epochs` | 80 | Training epochs |
| `lr` | 0.0001 | Learning rate |
| `use_ema` | true | Exponential moving average |
| `augment` | true | Enable augmentations |

## Model Checkpoints

Pre-trained Stage 0/1 checkpoints are required in `archive/weight/`:
- `stage0-last.checkpoint.pth` - Marker detection model
- `stage1-last.checkpoint.pth` - Grid detection model

Stage 2 checkpoints are saved to `output_stage2/`:
- `checkpoint_best.pth` - Best validation SNR
- `checkpoint_latest.pth` - Latest epoch

## Acknowledgements

This solution builds upon the excellent work shared by the Kaggle community:

- [hengck23/demo-submission](https://www.kaggle.com/code/hengck23/demo-submission) — Original low resolution baseline
- [wasupandceacar/physio-v2-3-public](https://www.kaggle.com/code/wasupandceacar/physio-v2-3-public) — High resolution baseline reference
- [tonylica/physionet-ecg-streamlined-inference](https://www.kaggle.com/code/tonylica/physionet-ecg-streamlined-inference) — Einthoven's law correction idea

### References

- Shivashankara KK, Deepanshi, Shervedani AM, Reyna MA, Clifford GD, Sameni R. ECG-Image-Kit: a synthetic image generation toolbox to facilitate deep learning-based electrocardiogram digitization. Physiological Measurement 2024; 45:055019. DOI: 10.1088/1361-6579/ad4954
- Reyna MA, Deepanshi, Weigle J, Koscova Z, Campbell K, Shivashankara KK, Saghafi S, Nikookar S, Motie-Shirazi M, Kiarashi Y, Seyedi S, Hassannia M, Bjørnstad AM, Stenhede E, Ranjbar A, Clifford GD, and Sameni R. ECG-Image-Database: A dataset of ECG images with real-world imaging and scanning artifacts; a foundation for computerized ECG image digitization and analysis, 2024. DOI: 10.48550/arXiv.2409.16612.
- Reyna MA, Deepanshi, Weigle J, Koscova Z, Campbell K, Seyedi S, Elola A, Bahrami Rad A, Shah AJ, Bhatia NK, Clifford GD, Sameni R. Digitization and Classification of ECG Images: The George B. Moody PhysioNet Challenge 2024; Computing in Cardiology 2024; 51: 1-4.
- Matthew A. Reyna, Deepanshi, James Weigle, Zuzana Koscova, Kiersten Campbell, Salman Seyedi, Andoni Elola, Ali Bahrami Rad, Amit J Shah, Neal K. Bhatia, Yao Yan, Sohier Dane, Addison Howard, Gari D. Clifford, and Reza Sameni. PhysioNet - Digitization of ECG Images. https://kaggle.com/competitions/physionet-ecg-image-digitization, 2025. Kaggle.

## License

MIT License
