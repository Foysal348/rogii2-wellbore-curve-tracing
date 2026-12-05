import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
import pandas as pd
import random
import torch
import torch.nn.functional as F
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader

# Import augmentation module
try:
    from augmentations import ECGAugmentation, SegmentAwareAugmentation
    _HAS_AUGMENTATIONS = True
except ImportError:
    ECGAugmentation = None
    SegmentAwareAugmentation = None
    _HAS_AUGMENTATIONS = False


DEFAULT_SEGMENTS = ['0001', '0003', '0004', '0005', '0006', '0009', '0010', '0011', '0012']

# Default geometry (canonical crop coords) - can be overridden via config
DEFAULT_ZERO_MV = [703.5, 987.5, 1271.5, 1531.5]  # pixel y positions for 0 mV per channel
DEFAULT_MV_TO_PIXEL = 78.5  # pixels per mV
DEFAULT_TIMESPAN = (235, 4161)  # (t0, t1)
DEFAULT_PIXEL_THICKNESS = 2


def _load_train_metadata(csv_file: str) -> pd.DataFrame:
    df = pd.read_csv(csv_file)
    if 'id' not in df.columns or 'sig_len' not in df.columns or 'fs' not in df.columns:
        raise ValueError(f"Expected columns ['id','fs','sig_len'] in {csv_file}, got {list(df.columns)}")
    return df


def _load_cluster_to_segments_mapping(cluster_csv: str) -> Dict[str, List[str]]:
    """
    Load cluster-to-segments mapping from cluster assignments CSV.
    
    Returns:
        Dict mapping cluster_id -> list of segments (repeated by frequency)
    """
    df = pd.read_csv(cluster_csv)
    
    # Find column names
    if 'cluster_hierarchical' in df.columns:
        cluster_col = 'cluster_hierarchical'
    elif 'cluster' in df.columns:
        cluster_col = 'cluster'
    else:
        raise ValueError("Cluster CSV must have 'cluster_hierarchical' or 'cluster' column")
    
    if 'segment' not in df.columns:
        raise ValueError("Cluster CSV must have 'segment' column")
    
    # Build mapping: cluster -> list of segments
    cluster_to_segments: Dict[str, List[str]] = defaultdict(list)
    
    for _, row in df.iterrows():
        cluster = str(row[cluster_col])
        segment = str(int(row['segment'])).zfill(4)  # Ensure 4-digit format
        
        # Skip noise cluster
        if cluster == '-1':
            continue
            
        cluster_to_segments[cluster].append(segment)
    
    return dict(cluster_to_segments)


def _read_waveform_4series(data_dir: Path, image_id: str) -> np.ndarray:
    """
    Load waveform from datasets/train/[id]/[id].csv and construct 4 series:
      series0 = I + aVR + V1 + V4
      series1 = II + aVL + V2 + V5
      series2 = III + aVF + V3 + V6
      series3 = II-rhythm (copy of II; with same NaN handling pattern)
    """
    csv_path = data_dir / 'train' / image_id / f'{image_id}.csv'
    df = pd.read_csv(csv_path)

    df['II-rhythm'] = df['II']
    df.loc[df['I'].isna(), 'II'] = np.nan
    df.fillna(0, inplace=True)

    series0 = (df['I'] + df['aVR'] + df['V1'] + df['V4']).values
    series1 = (df['II'] + df['aVL'] + df['V2'] + df['V5']).values
    series2 = (df['III'] + df['aVF'] + df['V3'] + df['V6']).values
    series3 = df['II-rhythm'].values

    waveforms = np.stack([series0, series1, series2, series3], axis=0).astype(np.float32)
    return waveforms


def _read_waveform_4series_with_mask(data_dir: Path, image_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load waveform from CSV and construct 4 series, also returning a validity mask.
    
    Returns:
        waveforms: (4, L) float32 array with NaNs filled to 0
        valid_mask: (4, L) bool array indicating finite ground truth values
    """
    csv_path = data_dir / 'train' / image_id / f'{image_id}.csv'
    df = pd.read_csv(csv_path)

    # Store II-rhythm before any modification
    df['II-rhythm'] = df['II'].copy()
    
    # Compute series BEFORE fillna to track validity
    # series0: I + aVR + V1 + V4 (valid where I is valid)
    # series1: II + aVL + V2 + V5 (valid where I is valid, since II becomes NaN where I is NaN)
    # series2: III + aVF + V3 + V6 (valid where I is valid)
    # series3: II-rhythm (always valid where II is originally valid)
    
    df.loc[df['I'].isna(), 'II'] = np.nan
    
    # Compute validity masks by checking individual leads
    # Series 0: I + aVR + V1 + V4
    valid0 = (~df['I'].isna() | ~df['aVR'].isna() | ~df['V1'].isna() | ~df['V4'].isna()).values
    
    # Series 1: II + aVL + V2 + V5 (Note: II is modified by I's NaNs in original code, but for validity we check original columns)
    # However, to be safe and match the summing logic, we should check the columns that contribute.
    # The original code did: df.loc[df['I'].isna(), 'II'] = np.nan. 
    # This implies 'II' in Series 1 is only valid where 'I' was valid (first quarter). 
    # But aVL, V2, V5 are valid in their own quarters.
    valid1 = (
        (~df['I'].isna() & ~df['II'].isna()) |  # II contribution (gated by I as per original logic)
        ~df['aVL'].isna() | 
        ~df['V2'].isna() | 
        ~df['V5'].isna()
    ).values
    
    # Series 2: III + aVF + V3 + V6
    valid2 = (~df['III'].isna() | ~df['aVF'].isna() | ~df['V3'].isna() | ~df['V6'].isna()).values
    
    # Series 3: II-rhythm (always valid where original II is valid)
    valid3 = ~df['II-rhythm'].isna().values
    
    # Now fill NaNs for waveform values
    df.fillna(0, inplace=True)

    series0 = (df['I'] + df['aVR'] + df['V1'] + df['V4']).values
    series1 = (df['II'] + df['aVL'] + df['V2'] + df['V5']).values
    series2 = (df['III'] + df['aVF'] + df['V3'] + df['V6']).values
    series3 = df['II-rhythm'].values

    waveforms = np.stack([series0, series1, series2, series3], axis=0).astype(np.float32)
    valid_mask = np.stack([valid0, valid1, valid2, valid3], axis=0)
    
    return waveforms, valid_mask


def _rasterize_waveform_to_pixel_mask(
    waveform: np.ndarray,  # (4, L) in mV
    valid_mask: np.ndarray,  # (4, L) bool
    H: int,
    W: int,
    zero_mv: List[float],
    mv_to_pixel: float,
    t0: int,
    t1: int,
    thickness: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rasterize waveform values into a pixel mask (4, H, W).
    
    For each channel j:
        y_px = zero_mv[j] - mv * mv_to_pixel
        
    The waveform spans x-axis columns [t0, t1) in the output.
    
    Args:
        waveform: (4, L) waveform in mV
        valid_mask: (4, L) validity mask
        H, W: output image dimensions
        zero_mv: list of 4 y-pixel positions for 0 mV baseline
        mv_to_pixel: pixels per mV
        t0, t1: start and end x-columns for the timespan
        thickness: line thickness for drawing
        
    Returns:
        pixel_target: (4, H, W) float32 in [0, 1]
        pixel_valid: (4, W) float32 mask indicating valid columns
    """
    num_channels = 4
    L = waveform.shape[1]
    
    pixel_target = np.zeros((num_channels, H, W), dtype=np.float32)
    pixel_valid = np.zeros((num_channels, W), dtype=np.float32)
    
    # Timespan width in pixels
    span_w = t1 - t0
    if span_w <= 0:
        return pixel_target, pixel_valid
    
    for j in range(num_channels):
        wave_j = waveform[j]  # (L,)
        mask_j = valid_mask[j]  # (L,)
        
        # Create single-channel mask image
        mask_img = np.zeros((H, W), dtype=np.uint8)
        
        # Resample waveform to span_w points
        if L != span_w:
            indices = np.linspace(0, L - 1, span_w).astype(np.float32)
            wave_resampled = np.interp(indices, np.arange(L), wave_j)
            mask_resampled = np.interp(indices, np.arange(L), mask_j.astype(np.float32)) > 0.5
        else:
            wave_resampled = wave_j
            mask_resampled = mask_j
        
        # Convert mV to pixel y
        y_px = zero_mv[j] - wave_resampled * mv_to_pixel
        y_px = np.clip(y_px, 0, H - 1).astype(np.int32)
        
        # Draw polyline segments
        for i in range(len(y_px) - 1):
            if not (mask_resampled[i] and mask_resampled[i + 1]):
                continue
            x0_px = t0 + i
            x1_px = t0 + i + 1
            y0_px = int(y_px[i])
            y1_px = int(y_px[i + 1])
            cv2.line(mask_img, (x0_px, y0_px), (x1_px, y1_px), 1, thickness=thickness)
        
        pixel_target[j] = mask_img.astype(np.float32)
        
        # Mark valid columns (within timespan and where mask is valid)
        for i in range(span_w):
            if mask_resampled[i]:
                pixel_valid[j, t0 + i] = 1.0
    
    return pixel_target, pixel_valid


def _resize_rgb(image_rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    return cv2.resize(image_rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


class Stage2WaveformDataset(Dataset):
    """
    Stage2 predictor training dataset.

    Inputs:
      - rectified ECG image: rectified_dir/[id]/[id]-[segment].rectified.png
      - waveform CSV: data_dir/train/[id]/[id].csv

    Output:
      - image: uint8 tensor (3, H_in, W_in) in [0..255]
      - waveform: float32 tensor (4, sig_len) in mV units
      - pixel_target: (optional) float32 tensor (4, H, W) pseudo pixel mask
      - pixel_valid: (optional) float32 tensor (4, W) validity mask for columns
    """
    def __init__(
        self,
        csv_file: str,
        data_dir: str,
        rectified_dir: str,
        waveform_length: Optional[int] = None,
        model_input_size: Tuple[int, int] = (1696, 2176),  # (H, W)
        rectified_ref_size: Tuple[int, int] = (1700, 2200),  # (H, W)
        crop_ref: Tuple[int, int, int, int] = (0, 2176, 0, 1696),  # x0,x1,y0,y1 in ref coords
        segments: Optional[List[str]] = None,
        target_segment: Optional[str] = None,
        samples: Optional[List[Dict]] = None,
        augment: bool = False,
        cluster_csv: Optional[str] = None,
        target_cluster: Optional[str] = None,
        exclude_cluster: Optional[str] = None,
        # Pixel target generation parameters
        generate_pixel_target: bool = False,
        zero_mv: Optional[List[float]] = None,
        mv_to_pixel: Optional[float] = None,
        timespan: Optional[Tuple[int, int]] = None,
        pixel_thickness: int = DEFAULT_PIXEL_THICKNESS,
        augmentation_config: Optional[Dict[str, Any]] = None,
    ):
        self.data_dir = Path(data_dir)
        self.rectified_dir = Path(rectified_dir)

        self.waveform_length = int(waveform_length) if waveform_length is not None else None

        self.model_input_h, self.model_input_w = model_input_size
        self.ref_h, self.ref_w = rectified_ref_size
        self.crop_x0_ref, self.crop_x1_ref, self.crop_y0_ref, self.crop_y1_ref = crop_ref

        self.segments = segments or DEFAULT_SEGMENTS
        if target_segment is not None:
            self.segments = [str(target_segment).zfill(4)]
        
        # Handle 'SYN' segment: expand to include all synthetic samples
        self.include_synthetic = 'SYN' in self.segments if self.segments else False
        if self.include_synthetic:
            # Remove 'SYN' from segments list (we'll handle it separately)
            self.segments = [s for s in self.segments if s != 'SYN']
        
        # Load cluster-to-segments mapping for synthetic augmentation
        # This allows sampling a segment from the cluster distribution
        self.cluster_to_segments = None
        if cluster_csv and self.include_synthetic:
            try:
                self.cluster_to_segments = _load_cluster_to_segments_mapping(cluster_csv)
                print(f"[predictor_dataset] Loaded cluster-to-segments mapping for {len(self.cluster_to_segments)} clusters")
            except Exception as e:
                print(f"[predictor_dataset] Warning: Failed to load cluster-to-segments mapping: {e}")

        self.augment = augment
        
        # Pixel target generation settings
        self.generate_pixel_target = generate_pixel_target
        self.zero_mv = zero_mv if zero_mv is not None else DEFAULT_ZERO_MV
        self.mv_to_pixel = mv_to_pixel if mv_to_pixel is not None else DEFAULT_MV_TO_PIXEL
        self.timespan = timespan if timespan is not None else DEFAULT_TIMESPAN
        self.pixel_thickness = pixel_thickness
        
        # Advanced augmentation (Perlin noise, texture noise, perspective warp, etc.)
        self.ecg_augmentation = None
        self.segment_aware_augmentation = None
        self.use_segment_aware = bool(augmentation_config.get('segment_aware', True)) if augmentation_config else False
        if augment and _HAS_AUGMENTATIONS and augmentation_config is not None:
            aug_cfg = augmentation_config
            self.ecg_augmentation = ECGAugmentation(
                # Perlin noise
                perlin_prob=float(aug_cfg.get('perlin_prob', 0.5)),
                perlin_intensity=float(aug_cfg.get('perlin_intensity', 0.1)),
                perlin_min_intensity=float(aug_cfg.get('perlin_min_intensity', 0.0)),
                perlin_octaves=int(aug_cfg.get('perlin_octaves', 4)),
                perlin_cache_size=int(aug_cfg.get('perlin_cache_size', 32)),  # cache for faster noise
                # Texture noise
                texture_prob=float(aug_cfg.get('texture_prob', 0.3)),
                texture_intensity=float(aug_cfg.get('texture_intensity', 0.05)),
                texture_min_intensity=float(aug_cfg.get('texture_min_intensity', 0.0)),
                # Perspective warp
                perspective_prob=float(aug_cfg.get('perspective_prob', 0.3)),
                perspective_max_warp=float(aug_cfg.get('perspective_max_warp', 0.03)),
                # Color jittering
                color_prob=float(aug_cfg.get('color_prob', 0.5)),
                brightness=float(aug_cfg.get('brightness', 0.1)),
                contrast=float(aug_cfg.get('contrast', 0.1)),
                saturation=float(aug_cfg.get('saturation', 0.1)),
                hue=float(aug_cfg.get('hue', 0.05)),
                # Rotation
                rotation_prob=float(aug_cfg.get('rotation_prob', 0.3)),
                max_rotation=float(aug_cfg.get('max_rotation', 3.0)),
                # === New Phase 2 augmentations ===
                # Gaussian blur
                blur_prob=float(aug_cfg.get('blur_prob', 0.0)),
                blur_sigma_max=float(aug_cfg.get('blur_sigma_max', 2.0)),
                blur_sigma_min=float(aug_cfg.get('blur_sigma_min', 0.5)),
                # JPEG artifacts
                jpeg_prob=float(aug_cfg.get('jpeg_prob', 0.0)),
                jpeg_quality_min=int(aug_cfg.get('jpeg_quality_min', 40)),
                jpeg_quality_max=int(aug_cfg.get('jpeg_quality_max', 85)),
                # Shadow overlay
                shadow_prob=float(aug_cfg.get('shadow_prob', 0.0)),
                shadow_intensity=float(aug_cfg.get('shadow_intensity', 0.3)),
                shadow_min_intensity=float(aug_cfg.get('shadow_min_intensity', 0.1)),
                # Gaussian noise
                gaussian_noise_prob=float(aug_cfg.get('gaussian_noise_prob', 0.0)),
                gaussian_noise_std=float(aug_cfg.get('gaussian_noise_std', 0.05)),
                gaussian_noise_min_std=float(aug_cfg.get('gaussian_noise_min_std', 0.01)),
                # Paper texture
                paper_texture_prob=float(aug_cfg.get('paper_texture_prob', 0.0)),
                paper_texture_intensity=float(aug_cfg.get('paper_texture_intensity', 0.1)),
                paper_texture_min_intensity=float(aug_cfg.get('paper_texture_min_intensity', 0.03)),
                # === New Phase 3 augmentations (segment-specific) ===
                # Grayscale conversion (0004, 0012)
                grayscale_prob=float(aug_cfg.get('grayscale_prob', 0.0)),
                grayscale_add_tint=bool(aug_cfg.get('grayscale_add_tint', True)),
                # Vignetting (0005, 0006)
                vignetting_prob=float(aug_cfg.get('vignetting_prob', 0.0)),
                vignetting_intensity=float(aug_cfg.get('vignetting_intensity', 0.3)),
                vignetting_radius=float(aug_cfg.get('vignetting_radius', 0.8)),
                # Moiré pattern (0006)
                moire_prob=float(aug_cfg.get('moire_prob', 0.0)),
                moire_intensity=float(aug_cfg.get('moire_intensity', 0.1)),
                moire_frequency=float(aug_cfg.get('moire_frequency', 0.02)),
                # Screen glare (0006)
                screen_glare_prob=float(aug_cfg.get('screen_glare_prob', 0.0)),
                screen_glare_intensity=float(aug_cfg.get('screen_glare_intensity', 0.3)),
                # Water stain (0009)
                water_stain_prob=float(aug_cfg.get('water_stain_prob', 0.0)),
                water_stain_intensity=float(aug_cfg.get('water_stain_intensity', 0.4)),
                water_stain_num=int(aug_cfg.get('water_stain_num', 2)),
                # Fold crease (0010)
                fold_crease_prob=float(aug_cfg.get('fold_crease_prob', 0.0)),
                fold_crease_intensity=float(aug_cfg.get('fold_crease_intensity', 0.3)),
                fold_crease_num=int(aug_cfg.get('fold_crease_num', 1)),
                # Mold patches (0011, 0012)
                mold_prob=float(aug_cfg.get('mold_prob', 0.0)),
                mold_intensity=float(aug_cfg.get('mold_intensity', 0.3)),
                mold_num_patches=int(aug_cfg.get('mold_num_patches', 3)),
                # Color bleeding (0009)
                color_bleeding_prob=float(aug_cfg.get('color_bleeding_prob', 0.0)),
                color_bleeding_intensity=float(aug_cfg.get('color_bleeding_intensity', 0.3)),
                color_bleeding_blur=float(aug_cfg.get('color_bleeding_blur', 5.0)),
            )
            
            # Create segment-aware augmentation wrapper if enabled
            if self.use_segment_aware and SegmentAwareAugmentation is not None:
                segment_aug_prob = float(aug_cfg.get('segment_aug_prob', 0.7))
                self.segment_aware_augmentation = SegmentAwareAugmentation(
                    base_augmentation=self.ecg_augmentation,
                    segment_aug_prob=segment_aug_prob,
                )
        elif augment and augmentation_config is not None and not _HAS_AUGMENTATIONS:
            print("[warn] augmentations.py not found; advanced augmentations disabled.")

        if samples is not None:
            # Use provided sample list (must match this dataset's expectations)
            self.samples = samples
            if len(self.samples) == 0:
                raise ValueError("Provided samples list is empty.")
            return

        df = _load_train_metadata(csv_file)
        df['id'] = df['id'].astype(str)

        cluster_samples = None
        excluded_samples = None
        excluded_subject_ids = set()

        if cluster_csv and (target_cluster is not None or exclude_cluster is not None):
            cdf = pd.read_csv(cluster_csv)
            if 'cluster_hierarchical' in cdf.columns:
                label_col = 'cluster_hierarchical'
            elif 'cluster_level_0' in cdf.columns:
                label_col = 'cluster_level_0'
            else:
                raise ValueError("Cluster CSV must contain 'cluster_hierarchical' or 'cluster_level_0'")

            cdf[label_col] = cdf[label_col].astype(str)

            def get_cluster_sample_set(cluster_id: str):
                subset = cdf[cdf[label_col] == str(cluster_id)]
                ss = set()
                for _, row in subset.iterrows():
                    sid = str(row['subject_id'])
                    seg = str(row['segment']).zfill(4)
                    ss.add((sid, seg))
                return ss

            if target_cluster is not None:
                cluster_samples = get_cluster_sample_set(target_cluster)
            if exclude_cluster is not None:
                excluded_samples = get_cluster_sample_set(exclude_cluster)
                excluded_subject_ids = {s[0] for s in excluded_samples}

        self.samples: List[Dict] = []
        for _, row in df.iterrows():
            image_id = str(row['id'])
            sig_len = int(row['sig_len'])
            fs = int(row['fs'])
            
            # Check if this is a synthetic sample
            is_synthetic = image_id.startswith('SYN_')
            
            # Determine which segments to check for this sample
            if is_synthetic and self.include_synthetic:
                # Synthetic samples: read segments from CSV 'segments' column
                if 'segments' in row and pd.notna(row['segments']):
                    # Parse comma-separated segments list from CSV
                    # Handle both string ("0006") and float ("6.0") formats
                    segments_str = str(row['segments'])
                    segments_to_check = []
                    for s in segments_str.split(','):
                        s = s.strip()
                        try:
                            # Convert to int first to handle floats like "6.0"
                            seg_int = int(float(s))
                            segments_to_check.append(str(seg_int).zfill(4))
                        except ValueError:
                            # If conversion fails, use as-is with zfill
                            segments_to_check.append(s.zfill(4))
                else:
                    # Fallback to '0001' if segments column missing - this shouldn't happen!
                    print(f"[predictor_dataset] WARNING: Synthetic sample '{image_id}' missing 'segments' column in CSV. "
                          f"This indicates malformed synthetic data. Falling back to segment='0001'.")
                    segments_to_check = ['0001']
            elif is_synthetic and not self.include_synthetic:
                # Skip synthetic samples if not including them
                continue
            else:
                # Regular samples use configured segments
                segments_to_check = self.segments

            for seg in segments_to_check:
                if cluster_samples is not None and (image_id, seg) not in cluster_samples:
                    continue
                if excluded_samples is not None:
                    if (image_id, seg) in excluded_samples:
                        continue
                    if image_id in excluded_subject_ids:
                        continue

                rect_path = self.rectified_dir / image_id / f"{image_id}-{seg}.rectified.png"
                if rect_path.exists():
                    sample_dict = {
                        'image_id': image_id,
                        'segment': seg,
                        'fs': fs,
                        'sig_len': sig_len,
                        'rect_path': str(rect_path),
                    }
                    
                    # For synthetic samples, store augmenter_cluster if available
                    # Handle both old 'augmenter_cluster' and new 'augmenter_clusters' (comma-separated) format
                    if is_synthetic:
                        if 'augmenter_clusters' in row and pd.notna(row['augmenter_clusters']):
                            # New format: comma-separated list, take first for primary cluster
                            clusters = str(row['augmenter_clusters']).split(',')
                            sample_dict['augmenter_cluster'] = clusters[0]
                        elif 'augmenter_cluster' in row and pd.notna(row['augmenter_cluster']):
                            # Old format: single value
                            sample_dict['augmenter_cluster'] = str(row['augmenter_cluster'])
                    
                    self.samples.append(sample_dict)

        if len(self.samples) == 0:
            raise ValueError(
                "No rectified samples found. Check rectified_dir, segments/target_segment, and preprocessing output."
            )
        
        # Log summary statistics for synthetic samples and segment-aware augmentation
        synthetic_samples = [s for s in self.samples if s['image_id'].startswith('SYN_')]
        if synthetic_samples:
            with_cluster = sum(1 for s in synthetic_samples if 'augmenter_cluster' in s)
            without_cluster = len(synthetic_samples) - with_cluster
            print(f"[predictor_dataset] Synthetic samples: {len(synthetic_samples)} total, "
                  f"{with_cluster} with augmenter_cluster, {without_cluster} without")
            
            if without_cluster > 0:
                print(f"[predictor_dataset] WARNING: {without_cluster} synthetic samples missing 'augmenter_cluster' column in CSV. "
                      f"These will use segment='0001' for augmentation instead of cluster-based sampling.")
            
            if self.cluster_to_segments:
                # Count how many clusters are represented
                clusters_found = set(s.get('augmenter_cluster') for s in synthetic_samples if 'augmenter_cluster' in s)
                clusters_in_mapping = clusters_found & set(self.cluster_to_segments.keys())
                clusters_missing = clusters_found - set(self.cluster_to_segments.keys())
                print(f"[predictor_dataset] Cluster coverage: {len(clusters_in_mapping)}/{len(clusters_found)} clusters have segment mappings")
                if clusters_missing:
                    print(f"[predictor_dataset] WARNING: Clusters missing from segment mapping: {sorted(clusters_missing)[:10]}{'...' if len(clusters_missing) > 10 else ''}")
            elif self.use_segment_aware:
                print(f"[predictor_dataset] WARNING: segment_aware=True but cluster_to_segments not loaded. "
                      f"Synthetic samples will use segment='0001' for augmentation.")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_rectified_rgb(self, rect_path: str) -> np.ndarray:
        bgr = cv2.imread(rect_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {rect_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb

    def _canonical_crop(self, rectified_rgb: np.ndarray) -> np.ndarray:
        """
        Convert arbitrary rectified image resolution into canonical crop size:
          1) scale crop box from canonical ref (1700x2200) into actual image coords
          2) crop
          3) resize crop to model_input_size (default 1696x2176)
        """
        H, W = rectified_rgb.shape[:2]
        sx = W / float(self.ref_w)
        sy = H / float(self.ref_h)

        x0 = int(round(self.crop_x0_ref * sx))
        x1 = int(round(self.crop_x1_ref * sx))
        y0 = int(round(self.crop_y0_ref * sy))
        y1 = int(round(self.crop_y1_ref * sy))

        x0 = max(0, min(W - 1, x0))
        x1 = max(0, min(W, x1))
        y0 = max(0, min(H - 1, y0))
        y1 = max(0, min(H, y1))

        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Invalid crop after scaling: {(x0,x1,y0,y1)} for image {(H,W)}")

        crop = rectified_rgb[y0:y1, x0:x1]
        crop = _resize_rgb(crop, self.model_input_h, self.model_input_w)
        return crop

    def __getitem__(self, idx: int) -> Dict:
        import time
        import os
        
        # Timing instrumentation - only log if any operation takes > 1 second
        t_start = time.time()
        timings = {}
        
        s = self.samples[idx]
        image_id = s['image_id']
        sig_len = s['sig_len']
        fs = int(s.get('fs', max(int(sig_len // 10), 1)))
        segment = s['segment']

        t0 = time.time()
        rectified_rgb = self._load_rectified_rgb(s['rect_path'])
        timings['load_image'] = time.time() - t0
        
        t0 = time.time()
        crop_rgb = self._canonical_crop(rectified_rgb)
        timings['crop'] = time.time() - t0

        # Track if we flipped for augmentation (needed for pixel target)
        did_flip = False
        
        # Optional simple augmentations in canonical coords
        if self.augment:
            # Horizontal flip augmentation
            if np.random.rand() > 0.5:
                crop_rgb = np.fliplr(crop_rgb).copy()
                did_flip = True
            
            t0 = time.time()
            # Advanced augmentations with segment awareness
            if self.segment_aware_augmentation is not None:
                # For synthetic samples, sample a segment from the augmenter cluster's distribution
                aug_segment = segment
                sampled_from_cluster = False
                if image_id.startswith('SYN_'):
                    augmenter_cluster = s.get('augmenter_cluster')
                    if self.cluster_to_segments and augmenter_cluster:
                        if augmenter_cluster in self.cluster_to_segments:
                            # Sample a segment from this cluster's segment distribution
                            aug_segment = random.choice(self.cluster_to_segments[augmenter_cluster])
                            sampled_from_cluster = True
                        else:
                            # Log first occurrence per cluster (avoid spamming)
                            if not hasattr(self, '_logged_missing_clusters'):
                                self._logged_missing_clusters = set()
                            if augmenter_cluster not in self._logged_missing_clusters:
                                print(f"[predictor_dataset] DEBUG: Cluster '{augmenter_cluster}' not in cluster_to_segments mapping")
                                self._logged_missing_clusters.add(augmenter_cluster)
                    elif not augmenter_cluster:
                        # Log first occurrence (avoid spamming)
                        if not hasattr(self, '_logged_missing_augmenter_cluster'):
                            self._logged_missing_augmenter_cluster = True
                            print(f"[predictor_dataset] DEBUG: Synthetic sample '{image_id}' missing 'augmenter_cluster', using segment='{segment}'")
                
                # Use segment-aware augmentation (applies base aug + segment-specific aug)
                crop_rgb = self.segment_aware_augmentation(crop_rgb, segment=aug_segment)
            elif self.ecg_augmentation is not None:
                # Fallback to base augmentation only
                crop_rgb = self.ecg_augmentation(crop_rgb)
            timings['augmentation'] = time.time() - t0

        # Load waveform (with validity mask if generating pixel targets)
        t0 = time.time()
        if self.generate_pixel_target:
            wave, valid_mask = _read_waveform_4series_with_mask(self.data_dir, image_id)
        else:
            wave = _read_waveform_4series(self.data_dir, image_id)  # (4, L0)
            valid_mask = None
        timings['load_waveform'] = time.time() - t0

        # Resample waveform to a fixed length for batching (preferred),
        # otherwise fall back to per-sample sig_len.
        target_len = self.waveform_length if self.waveform_length is not None else sig_len
        if wave.shape[1] != target_len:
            wt = torch.from_numpy(wave).unsqueeze(0)  # (1,4,L0)
            wt = F.interpolate(wt, size=int(target_len), mode='linear', align_corners=False)
            wave = wt.squeeze(0).numpy()
            
            # Also resample validity mask if present
            if valid_mask is not None:
                vt = torch.from_numpy(valid_mask.astype(np.float32)).unsqueeze(0)
                vt = F.interpolate(vt, size=int(target_len), mode='nearest')
                valid_mask = vt.squeeze(0).numpy() > 0.5

        image_t = torch.from_numpy(np.ascontiguousarray(crop_rgb.transpose(2, 0, 1))).to(torch.uint8)
        wave_t = torch.from_numpy(wave).to(torch.float32)

        result = {
            'image': image_t,          # (3,H,W) uint8
            'waveform': wave_t,        # (4,sig_len) float32 (mV)
            'sig_len': int(target_len),
            'orig_sig_len': int(sig_len),
            'fs': int(fs),
            'image_id': image_id,
            'segment': segment,
        }
        
        # Generate pixel target if enabled
        if self.generate_pixel_target and valid_mask is not None:
            t0 = time.time()
            t0_px, t1_px = self.timespan
            pixel_target, pixel_valid = _rasterize_waveform_to_pixel_mask(
                waveform=wave,
                valid_mask=valid_mask,
                H=self.model_input_h,
                W=self.model_input_w,
                zero_mv=self.zero_mv,
                mv_to_pixel=self.mv_to_pixel,
                t0=t0_px,
                t1=t1_px,
                thickness=self.pixel_thickness,
            )
            timings['pixel_target'] = time.time() - t0
            
            # If we flipped the image, also flip the pixel target
            if did_flip:
                pixel_target = np.flip(pixel_target, axis=2).copy()
                pixel_valid = np.flip(pixel_valid, axis=1).copy()
            
            result['pixel_target'] = torch.from_numpy(pixel_target).to(torch.float32)
            result['pixel_valid'] = torch.from_numpy(pixel_valid).to(torch.float32)
        
        # Log slow operations (> 5 seconds total)
        total_time = time.time() - t_start
        if total_time > 5.0:
            pid = os.getpid()
            slow_ops = {k: f"{v*1000:.1f}ms" for k, v in timings.items() if v > 0.1}
            print(f"[SLOW GETITEM pid={pid}] idx={idx} id={image_id}-{segment} total={total_time*1000:.1f}ms ops={slow_ops}")
        
        return result


def create_dataloaders(
    csv_file: str,
    data_dir: str,
    rectified_dir: str,
    batch_size: int = 2,
    num_workers: int = 4,
    train_split: float = 0.9,
    seed: int = 42,
    waveform_length: Optional[int] = None,
    model_input_size: Tuple[int, int] = (1696, 2176),
    rectified_ref_size: Tuple[int, int] = (1700, 2200),
    crop_ref: Tuple[int, int, int, int] = (0, 2176, 0, 1696),
    segments: Optional[List[str]] = None,
    target_segment: Optional[str] = None,
    augment: bool = False,
    cluster_csv: Optional[str] = None,
    target_cluster: Optional[str] = None,
    exclude_cluster: Optional[str] = None,
    # Pixel target generation parameters
    generate_pixel_target: bool = False,
    zero_mv: Optional[List[float]] = None,
    mv_to_pixel: Optional[float] = None,
    timespan: Optional[Tuple[int, int]] = None,
    pixel_thickness: int = DEFAULT_PIXEL_THICKNESS,
    # Advanced augmentation config
    augmentation_config: Optional[Dict[str, Any]] = None,
    # DataLoader optimization parameters
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
):
    base = Stage2WaveformDataset(
        csv_file=csv_file,
        data_dir=data_dir,
        rectified_dir=rectified_dir,
        waveform_length=waveform_length,
        model_input_size=model_input_size,
        rectified_ref_size=rectified_ref_size,
        crop_ref=crop_ref,
        segments=segments,
        target_segment=target_segment,
        samples=None,
        augment=False,
        cluster_csv=cluster_csv,
        target_cluster=target_cluster,
        exclude_cluster=exclude_cluster,
        generate_pixel_target=False,  # Don't generate for base (just for sample enumeration)
    )

    n = len(base)
    if train_split >= 1.0:
        indices = list(range(n))
        train_idx, val_idx = indices, []
    else:
        # Split by unique image_id to prevent data leakage
        # (same waveform has multiple segments; all segments of a sample must be in same split)
        unique_ids = list(set(s['image_id'] for s in base.samples))
        unique_ids.sort()  # Ensure deterministic ordering
        
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(unique_ids), generator=g).tolist()
        n_train_ids = int(train_split * len(unique_ids))
        train_ids = set(unique_ids[i] for i in perm[:n_train_ids])
        val_ids = set(unique_ids[i] for i in perm[n_train_ids:])
        
        train_idx = [i for i, s in enumerate(base.samples) if s['image_id'] in train_ids]
        val_idx = [i for i, s in enumerate(base.samples) if s['image_id'] in val_ids]
        
        print(f"[predictor_dataset] Split by image_id: {len(train_ids)} train / {len(val_ids)} val samples")
        print(f"[predictor_dataset] Segments: {len(train_idx)} train / {len(val_idx)} val")

    train_ds = Stage2WaveformDataset(
        csv_file=csv_file,
        data_dir=data_dir,
        rectified_dir=rectified_dir,
        waveform_length=waveform_length,
        model_input_size=model_input_size,
        rectified_ref_size=rectified_ref_size,
        crop_ref=crop_ref,
        segments=segments,
        target_segment=target_segment,
        samples=base.samples,
        augment=augment,
        cluster_csv=cluster_csv,
        target_cluster=target_cluster,
        exclude_cluster=exclude_cluster,
        generate_pixel_target=generate_pixel_target,
        zero_mv=zero_mv,
        mv_to_pixel=mv_to_pixel,
        timespan=timespan,
        pixel_thickness=pixel_thickness,
        augmentation_config=augmentation_config,
    )
    train_subset = torch.utils.data.Subset(train_ds, train_idx)

    # Worker init function to preload caches into RAM
    def worker_init_fn(worker_id):
        try:
            from augmentation_cache import attach_shared_memory_caches, set_cache_dir
            # Ensure cache dir is set for this worker
            if augmentation_config and 'augmentation_cache_dir' in augmentation_config:
                set_cache_dir(augmentation_config['augmentation_cache_dir'])
            # Attach to SharedMemory caches
            attach_shared_memory_caches(shape=model_input_size)
        except Exception as e:
            print(f"[worker_init_fn] Warning: failed to preload caches: {e}")

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        worker_init_fn=worker_init_fn if num_workers > 0 and augment else None,
    )

    if len(val_idx) > 0:
        val_ds = Stage2WaveformDataset(
            csv_file=csv_file,
            data_dir=data_dir,
            rectified_dir=rectified_dir,
            waveform_length=waveform_length,
            model_input_size=model_input_size,
            rectified_ref_size=rectified_ref_size,
            crop_ref=crop_ref,
            segments=segments,
            target_segment=target_segment,
            samples=base.samples,
            augment=False,
            cluster_csv=cluster_csv,
            target_cluster=target_cluster,
            exclude_cluster=exclude_cluster,
            generate_pixel_target=generate_pixel_target,
            zero_mv=zero_mv,
            mv_to_pixel=mv_to_pixel,
            timespan=timespan,
            pixel_thickness=pixel_thickness,
        )
        val_subset = torch.utils.data.Subset(val_ds, val_idx)
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
            persistent_workers=persistent_workers if num_workers > 0 else False,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
        )
    else:
        val_loader = None

    return train_loader, val_loader


