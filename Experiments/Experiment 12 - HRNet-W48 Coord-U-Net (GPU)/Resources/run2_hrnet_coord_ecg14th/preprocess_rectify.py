"""
Preprocessing Pipeline: Run Stage 0 and Stage 1 on all images to create rectified dataset

This script processes raw ECG images through:
1. Stage 0: Detect orientation and lead markers, normalize image
2. Stage 1: Detect grid lines, create rectified image

The output is a dataset of rectified images.

Usage:
    python preprocess_rectify.py \
        --csv_file /path/to/train.csv \
        --data_dir /path/to/data \
        --output_dir /path/to/rectified \
        --stage0_checkpoint /path/to/stage0.pth \
        --stage1_checkpoint /path/to/stage1.pth
"""

import argparse
import torch
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mp
from functools import partial

from stage0_model import Net as Stage0Net
from stage0_common import (
    load_net as load_stage0_net,
    image_to_batch as stage0_image_to_batch,
    output_to_predict as stage0_output_to_predict,
    normalise_by_homography
)

from stage1_model import Net as Stage1Net
from stage1_common import (
    load_net as load_stage1_net,
    output_to_predict as stage1_output_to_predict,
    rectify_image,
    HEIGHT as STAGE1_HEIGHT,
    WIDTH as STAGE1_WIDTH
)

# Resolution presets (maintain 1700:2200 aspect ratio)
RESOLUTION_PRESETS = {
    'lowres': (1696, 2176),   # Original low resolution
    'highres': (3116, 4032),  # High resolution (default)
}

# Default target resolution
TARGET_HEIGHT = 3116
TARGET_WIDTH = 4032


def parse_args():
    parser = argparse.ArgumentParser(description='Preprocess images to create rectified dataset')
    
    parser.add_argument('--csv_file', type=str, required=True,
                       help='Path to train.csv')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to data directory')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for rectified images')
    parser.add_argument('--stage0_checkpoint', type=str, required=True,
                       help='Path to Stage 0 checkpoint')
    parser.add_argument('--stage1_checkpoint', type=str, required=True,
                       help='Path to Stage 1 checkpoint')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for processing')
    parser.add_argument('--segments', nargs='+', 
                       default=['0001', '0003', '0004', '0005', '0006', '0009', '0010', '0011', '0012'],
                       help='Segments to process')
    parser.add_argument('--visualize', action='store_true',
                       help='Save visualization images')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum number of samples to process (for testing)')
    parser.add_argument('--resolution', type=str, default='highres',
                       choices=['lowres', 'highres'],
                       help='Output resolution preset: lowres (1696x2176) or highres (3116x4032)')
    
    return parser.parse_args()


class RectificationPipeline:
    """
    Pipeline for rectifying ECG images using Stage 0 and Stage 1.
    """
    def __init__(self, stage0_net, stage1_net, device='cuda', target_height=3116, target_width=4032):
        self.stage0_net = stage0_net
        self.stage1_net = stage1_net
        self.device = device
        self.target_height = target_height
        self.target_width = target_width
        
        # Move models to device
        self.stage0_net.to(device)
        self.stage1_net.to(device)
        
        # Set to eval mode
        self.stage0_net.eval()
        self.stage1_net.eval()
    
    @torch.no_grad()
    def process_image(self, image_path):
        """
        Process a single image through Stage 0 and Stage 1.
        
        Args:
            image_path: path to input image
        
        Returns:
            rectified_image: (H, W, 3) rectified image, or None if failed
            info: dict with processing information
        """
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            return None, {'error': 'Failed to read image'}
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        try:
            # ===========================
            # Stage 0: Normalize image
            # ===========================
            batch0 = stage0_image_to_batch(image)
            
            # Inference
            output0 = self.stage0_net(batch0)
            
            # Post-process to get normalized image
            rotated, keypoint = stage0_output_to_predict(image, batch0, output0)
            normalised, keypoint, homo = normalise_by_homography(rotated, keypoint)
            
            # Check if normalization succeeded
            if normalised is None or normalised.size == 0:
                return None, {'error': 'Stage 0 normalization failed'}
            
            # ===========================
            # Stage 1: Rectify image
            # ===========================
            
            # Resize to Stage 1 input size
            H1, W1 = normalised.shape[:2]
            if (H1, W1) != (STAGE1_HEIGHT, STAGE1_WIDTH):
                stage1_input = cv2.resize(normalised, (STAGE1_WIDTH, STAGE1_HEIGHT), 
                                         interpolation=cv2.INTER_LINEAR)
            else:
                stage1_input = normalised
            
            # Create batch
            image_tensor = torch.from_numpy(
                stage1_input.transpose(2, 0, 1)
            ).unsqueeze(0).byte().to(self.device)
            
            batch1 = {'image': image_tensor}
            
            # Inference
            output1 = self.stage1_net(batch1)
            
            # Post-process to get grid points
            gridpoint_xy, more = stage1_output_to_predict(stage1_input, batch1, output1)

            # ===========================
            # Output Generation at Target Resolution
            # ===========================
            # 1. Normalize original image to target size
            normalised_target, _, _ = normalise_by_homography(
                rotated, keypoint, target_size=(self.target_height, self.target_width)
            )

            # 2. Scale grid points to match target size
            # The gridpoint_xy corresponds to stage1_input size (STAGE1_HEIGHT, STAGE1_WIDTH)
            scale_x = self.target_width / STAGE1_WIDTH
            scale_y = self.target_height / STAGE1_HEIGHT
            
            # Clone and scale grid points
            gridpoint_scaled = gridpoint_xy.copy()
            gridpoint_scaled[..., 0] *= scale_x
            gridpoint_scaled[..., 1] *= scale_y
            
            # 3. Rectify using target-res input and scaled grid points
            rectified = rectify_image(
                normalised_target, 
                gridpoint_scaled, 
                target_size=(self.target_height, self.target_width)
            )
            
            # Check if rectification succeeded
            if rectified is None or rectified.size == 0:
                return None, {'error': 'Stage 1 rectification failed'}
            
            info = {
                'success': True,
                'original_shape': image.shape,
                'normalized_shape': normalised_target.shape,
                'rectified_shape': rectified.shape,
            }
            
            return rectified, info
        
        except Exception as e:
            return None, {'error': f'Exception: {str(e)}'}
    
    def process_and_save(self, image_path, output_path, visualize=False):
        """
        Process image and save rectified result.
        
        Args:
            image_path: path to input image
            output_path: path to save rectified image
            visualize: whether to save visualization
        
        Returns:
            success: bool
        """
        rectified, info = self.process_image(image_path)
        
        if rectified is None:
            return False, info
        
        # Create output directory
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save rectified image
        rectified_bgr = cv2.cvtColor(rectified, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), rectified_bgr)
        
        # Optionally save visualization
        if visualize:
            vis_path = output_path.parent / f"{output_path.stem}_vis.png"
            # Add any visualization here if needed
            cv2.imwrite(str(vis_path), rectified_bgr)
        
        return True, info


def process_dataset(args):
    """Main processing function"""
    
    # Get target resolution
    target_height, target_width = RESOLUTION_PRESETS[args.resolution]
    
    # Load metadata
    df = pd.read_csv(args.csv_file)
    
    # Limit samples if specified
    if args.max_samples is not None:
        df = df.head(args.max_samples)
    
    print(f"\n{'='*80}")
    print("Preprocessing Pipeline: Create Rectified Dataset")
    print(f"{'='*80}")
    print(f"CSV file: {args.csv_file}")
    print(f"Data directory: {args.data_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Stage 0 checkpoint: {args.stage0_checkpoint}")
    print(f"Stage 1 checkpoint: {args.stage1_checkpoint}")
    print(f"Device: {args.device}")
    print(f"Resolution: {args.resolution} ({target_height}x{target_width})")
    print(f"Segments: {args.segments}")
    print(f"Number of image IDs: {len(df)}")
    print(f"{'='*80}\n")
    
    # Load models
    print("Loading models...")
    stage0_net = Stage0Net(pretrained=False)
    stage0_net = load_stage0_net(stage0_net, args.stage0_checkpoint)
    
    stage1_net = Stage1Net(pretrained=False)
    stage1_net = load_stage1_net(stage1_net, args.stage1_checkpoint)
    
    print("Models loaded.\n")
    
    # Create pipeline with target resolution
    pipeline = RectificationPipeline(
        stage0_net, stage1_net, 
        device=args.device,
        target_height=target_height,
        target_width=target_width
    )
    
    # Process all images
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    
    # Collect all images to process
    images_to_process = []
    
    for idx, row in df.iterrows():
        image_id = str(row['id'])
        
        for segment in args.segments:
            image_path = data_dir / 'train' / image_id / f"{image_id}-{segment}.png"
            
            if image_path.exists():
                output_path = output_dir / image_id / f"{image_id}-{segment}.rectified.png"
                images_to_process.append((image_path, output_path))
    
    print(f"Total images to process: {len(images_to_process)}\n")
    
    # Process images with progress bar
    success_count = 0
    fail_count = 0
    
    with tqdm(total=len(images_to_process), desc="Processing images") as pbar:
        for image_path, output_path in images_to_process:
            # Skip if already processed
            if output_path.exists():
                pbar.update(1)
                pbar.set_postfix({'Success': success_count, 'Failed': fail_count, 'Skipped': 1})
                continue
            
            success, info = pipeline.process_and_save(
                image_path, output_path, visualize=args.visualize
            )
            
            if success:
                success_count += 1
            else:
                fail_count += 1
                # Log failure
                with open(output_dir / 'failed.txt', 'a') as f:
                    f.write(f"{image_path}: {info.get('error', 'Unknown error')}\n")
            
            pbar.update(1)
            pbar.set_postfix({'Success': success_count, 'Failed': fail_count})
    
    print(f"\n{'='*80}")
    print("Preprocessing completed!")
    print(f"{'='*80}")
    print(f"Successfully processed: {success_count}")
    print(f"Failed: {fail_count}")
    print(f"Output directory: {output_dir}")
    if fail_count > 0:
        print(f"Failed images logged in: {output_dir / 'failed.txt'}")
    print(f"{'='*80}\n")


def main():
    args = parse_args()
    process_dataset(args)


if __name__ == '__main__':
    main()

