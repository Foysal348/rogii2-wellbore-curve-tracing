"""
DDP-enabled training script for Stage2 predictor (waveform-only supervision).

Usage with multiple GPUs:
  torchrun --nproc_per_node=<NUM_GPUS> train_predictor_ddp.py \
    --config config_predictor.yaml \
    --csv_file datasets/train.csv \
    --data_dir datasets \
    --rectified_dir rectified_images \
    --output_dir output_stage2

Single-GPU usage (equivalent to train_predictor.py):
  python train_predictor_ddp.py \
    --config config_predictor.yaml \
    --csv_file datasets/train.csv \
    --data_dir datasets \
    --rectified_dir rectified_images \
    --output_dir output_stage2 \
    --device cuda
"""

import argparse
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import yaml

from predictor_dataset import Stage2WaveformDataset, create_dataloaders
from predictor_trainer import Stage2Trainer
from stage2_model import Net as Stage2Net


# ============================================================================
# DDP DEBUG UTILITIES
# ============================================================================

# Global debug level: 0=off, 1=basic, 2=verbose (includes NCCL INFO)
DDP_DEBUG_LEVEL = 1


def set_ddp_debug_level(level: int):
    """Set the global DDP debug level."""
    global DDP_DEBUG_LEVEL
    DDP_DEBUG_LEVEL = level


def enable_nccl_debug(level: int = 1):
    """
    Enable NCCL debugging environment variables based on level.
    
    Args:
        level: Debug level
            0 = No NCCL debug output
            1 = Basic debug (WARN only, PyTorch debug OFF)
            2 = Verbose debug (INFO, ALL subsystems, DETAIL mode)
    """
    if level >= 2:
        os.environ.setdefault("NCCL_DEBUG", "INFO")
        os.environ.setdefault("NCCL_DEBUG_SUBSYS", "ALL")
        os.environ.setdefault("TORCH_DISTRIBUTED_DEBUG", "DETAIL")
        os.environ.setdefault("TORCH_SHOW_CPP_STACKTRACES", "1")
    elif level >= 1:
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        os.environ.setdefault("TORCH_DISTRIBUTED_DEBUG", "OFF")
    # level 0: no debug env vars set


def log_gpu_memory(rank: int, prefix: str = ""):
    """Log GPU memory usage for the current rank."""
    if DDP_DEBUG_LEVEL < 1:
        return
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3
        print(f"[Rank {rank}] {prefix}GPU Memory: allocated={allocated:.2f}GB, reserved={reserved:.2f}GB, max_allocated={max_allocated:.2f}GB")


def log_all_ranks(rank: int, world_size: int, message: str):
    """Log a message from all ranks (useful for debugging synchronization)."""
    if DDP_DEBUG_LEVEL < 1:
        return
    print(f"[Rank {rank}/{world_size}] {message}")


def timed_barrier(rank: int, world_size: int, name: str = "barrier"):
    """Execute a barrier with timing information."""
    if dist.is_initialized():
        if DDP_DEBUG_LEVEL >= 2:
            start = time.time()
            print(f"[Rank {rank}] Entering {name}...")
            dist.barrier()
            elapsed = time.time() - start
            print(f"[Rank {rank}] {name} completed in {elapsed:.3f}s")
        else:
            dist.barrier()
    elif DDP_DEBUG_LEVEL >= 2:
        print(f"[Rank {rank}] {name} skipped (not distributed)")


def debug_tensor_info(rank: int, tensor: torch.Tensor, name: str):
    """Log tensor information for debugging."""
    if DDP_DEBUG_LEVEL < 2:
        return
    print(f"[Rank {rank}] {name}: shape={tensor.shape}, device={tensor.device}, dtype={tensor.dtype}, mean={tensor.float().mean().item():.4f}")


def setup_ddp(debug_level: int = 1):
    """
    Initialize DDP process group from environment variables set by torchrun.
    
    Args:
        debug_level: 0=off, 1=basic, 2=verbose (NCCL INFO)
    
    Returns:
        tuple: (rank, local_rank, world_size, device)
        Returns (0, 0, 1, cuda:0 or cpu) if not running with torchrun.
    """
    set_ddp_debug_level(debug_level)
    enable_nccl_debug(debug_level)
    
    # Check if launched by torchrun (distributed environment)
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        
        if debug_level >= 1:
            print(f"[DDP DEBUG] Rank {rank}: Setting up DDP (debug_level={debug_level})...")
        if debug_level >= 2:
            print(f"[DDP DEBUG] Rank {rank}: RANK={rank}, LOCAL_RANK={local_rank}, WORLD_SIZE={world_size}")
            print(f"[DDP DEBUG] Rank {rank}: MASTER_ADDR={os.environ.get('MASTER_ADDR', 'not set')}")
            print(f"[DDP DEBUG] Rank {rank}: MASTER_PORT={os.environ.get('MASTER_PORT', 'not set')}")
        
        # Initialize the process group
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if debug_level >= 1:
            print(f"[DDP DEBUG] Rank {rank}: Using backend: {backend}")
        
        init_start = time.time()
        dist.init_process_group(backend=backend, timeout=timedelta(hours=4))
        init_elapsed = time.time() - init_start
        if debug_level >= 1:
            print(f"[DDP DEBUG] Rank {rank}: init_process_group completed in {init_elapsed:.3f}s")
        
        # Set device for this process AFTER init_process_group
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
            if debug_level >= 2:
                print(f"[DDP DEBUG] Rank {rank}: CUDA device set to {device}")
                print(f"[DDP DEBUG] Rank {rank}: GPU name: {torch.cuda.get_device_name(local_rank)}")
                print(f"[DDP DEBUG] Rank {rank}: GPU memory: {torch.cuda.get_device_properties(local_rank).total_memory / 1024**3:.1f} GB")
        else:
            device = "cpu"
        
        # Verify all ranks can communicate
        if debug_level >= 1:
            print(f"[DDP DEBUG] Rank {rank}: Testing all_reduce...")
        test_tensor = torch.tensor([rank], dtype=torch.float32, device=device)
        dist.all_reduce(test_tensor, op=dist.ReduceOp.SUM)
        expected_sum = sum(range(world_size))
        actual_sum = test_tensor.item()
        if debug_level >= 1:
            print(f"[DDP DEBUG] Rank {rank}: all_reduce test: expected={expected_sum}, actual={actual_sum}, passed={expected_sum == actual_sum}")
        
        return rank, local_rank, world_size, device
    else:
        # Not using distributed training
        if debug_level >= 1:
            print("[DDP DEBUG] Not running in distributed mode (no RANK/WORLD_SIZE env vars)")
        if torch.cuda.is_available():
            device = "cuda:0"
        else:
            device = "cpu"
        return 0, 0, 1, device


def cleanup_ddp():
    """Clean up DDP process group."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    """Check if this is the main process (rank 0)."""
    return rank == 0


def parse_args():
    p = argparse.ArgumentParser(description="Train Stage2 predictor with DDP (waveform-only)")
    p.add_argument("--config", type=str, default="config_predictor.yaml")
    p.add_argument("--csv_file", type=str, required=True)
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--rectified_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="./output_stage2")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--device", type=str, default=None, help="Override device (ignored in DDP mode)")
    p.add_argument("--target_segment", type=str, default=None)
    p.add_argument("--cluster_csv", type=str, default=None)
    p.add_argument("--target_cluster", type=str, default=None)
    p.add_argument("--exclude_cluster", type=str, default=None)
    p.add_argument("--ddp_debug_level", type=int, default=None,
                   help="DDP debug verbosity: 0=off, 1=basic (default), 2=verbose (NCCL INFO)")
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def save_config(cfg: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False)


def create_dataloaders_ddp(
    csv_file: str,
    data_dir: str,
    rectified_dir: str,
    rank: int,
    world_size: int,
    batch_size: int = 2,
    num_workers: int = 4,
    train_split: float = 0.9,
    seed: int = 42,
    waveform_length=None,
    model_input_size=(1696, 2176),
    rectified_ref_size=(1700, 2200),
    crop_ref=(0, 2176, 0, 1696),
    segments=None,
    target_segment=None,
    augment=False,
    cluster_csv=None,
    target_cluster=None,
    exclude_cluster=None,
    generate_pixel_target=False,
    zero_mv=None,
    mv_to_pixel=None,
    timespan=None,
    pixel_thickness=2,
    augmentation_config=None,
    # DataLoader optimization parameters
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
):
    """
    Create dataloaders with DistributedSampler for DDP training.
    """
    # Create base dataset to get sample list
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
        generate_pixel_target=False,
    )

    n = len(base)
    if train_split >= 1.0:
        indices = list(range(n))
        train_idx, val_idx = indices, []
    else:
        # CRITICAL: Split by unique image_id to prevent data leakage
        # (same waveform has multiple segments; all segments of a sample must be in same split)
        # ALSO: Only original samples (not synthetic) should be in validation
        
        # Separate original and synthetic samples
        original_ids = list(set(s['image_id'] for s in base.samples if not s['image_id'].startswith('SYN_')))
        synthetic_ids = list(set(s['image_id'] for s in base.samples if s['image_id'].startswith('SYN_')))
        original_ids.sort()  # Ensure deterministic ordering
        synthetic_ids.sort()
        
        # Split only the original samples for val
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(original_ids), generator=g).tolist()
        n_train_ids = int(train_split * len(original_ids))
        train_original_ids = set(original_ids[i] for i in perm[:n_train_ids])
        val_ids = set(original_ids[i] for i in perm[n_train_ids:])
        
        # Train includes: train split of original + ALL synthetic
        train_ids = train_original_ids | set(synthetic_ids)
        
        train_idx = [i for i, s in enumerate(base.samples) if s['image_id'] in train_ids]
        val_idx = [i for i, s in enumerate(base.samples) if s['image_id'] in val_ids]
        
        if rank == 0:
            print(f"[DDP] Original samples: {len(original_ids)}, Synthetic samples: {len(synthetic_ids)}")
            print(f"[DDP] Split by image_id: {len(train_ids)} train ({len(train_original_ids)} orig + {len(synthetic_ids)} syn) / {len(val_ids)} val (orig only)")
            print(f"[DDP] Segments: {len(train_idx)} train / {len(val_idx)} val")

    # Create training dataset with augmentation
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

    # Create DistributedSampler for training
    train_sampler = DistributedSampler(
        train_subset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=seed,
    )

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
            print(f"[worker_init_fn worker={worker_id}] Warning: failed to attach caches: {e}")

    train_loader = torch.utils.data.DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=False,  # DistributedSampler handles shuffling
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        worker_init_fn=worker_init_fn if num_workers > 0 and augment else None,
    )

    val_loader = None
    val_sampler = None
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

        # Validation sampler (no shuffling needed)
        val_sampler = DistributedSampler(
            val_subset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        )

        val_loader = torch.utils.data.DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
            persistent_workers=persistent_workers if num_workers > 0 else False,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
        )

    return train_loader, val_loader, train_sampler, val_sampler


def main():
    args = parse_args()
    cfg = load_config(args.config)
    
    # Determine DDP debug level: CLI arg takes priority, then config, default=1
    ddp_cfg = cfg.get("ddp", {})
    if args.ddp_debug_level is not None:
        ddp_debug_level = args.ddp_debug_level
    else:
        ddp_debug_level = int(ddp_cfg.get("debug_level", 1))
    
    if ddp_debug_level >= 1:
        print(f"[DDP DEBUG] Starting main() at {datetime.now()} (debug_level={ddp_debug_level})")

    # Setup DDP with configured debug level
    rank, local_rank, world_size, device = setup_ddp(debug_level=ddp_debug_level)
    is_main = is_main_process(rank)
    
    # Log from all ranks
    log_all_ranks(rank, world_size, f"DDP setup complete, device={device}")
    log_gpu_memory(rank, "After DDP setup: ")

    # Override device if explicitly specified and not in DDP mode
    if args.device is not None and world_size == 1:
        device = args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, out_dir)

    # Synchronize before proceeding
    timed_barrier(rank, world_size, "post-setup barrier")

    # Print from ALL ranks for debugging (only at level >= 2)
    if ddp_debug_level >= 2:
        print(f"[Rank {rank}] " + "=" * 60)
        print(f"[Rank {rank}] Training Stage2 predictor with DDP (waveform-only)")
        print(f"[Rank {rank}] " + "=" * 60)
        print(f"[Rank {rank}] csv_file:       {args.csv_file}")
        print(f"[Rank {rank}] data_dir:       {args.data_dir}")
        print(f"[Rank {rank}] rectified_dir:  {args.rectified_dir}")
        print(f"[Rank {rank}] output_dir:     {out_dir}")
        print(f"[Rank {rank}] device:         {device}")
        print(f"[Rank {rank}] world_size:     {world_size}")
        print(f"[Rank {rank}] rank:           {rank}")
        print(f"[Rank {rank}] local_rank:     {local_rank}")
        print(f"[Rank {rank}] target_segment: {args.target_segment}")
        print(f"[Rank {rank}] " + "=" * 60 + "\n")

    # Parse geometry and augmentation config
    model_input_size = tuple(cfg.get("model_input_size", [1696, 2176]))
    rectified_ref_size = tuple(cfg.get("rectified_ref_size", [1700, 2200]))
    crop_ref = cfg.get("crop_ref", {})
    crop_tuple = (
        int(crop_ref.get("x0", 0)),
        int(crop_ref.get("x1", 2176)),
        int(crop_ref.get("y0", 0)),
        int(crop_ref.get("y1", 1696)),
    )
    segments = cfg.get("segments", None)
    augment = bool(cfg.get("augment", False))
    augmentation_config = cfg.get("augmentation", None)

    if is_main and augment and augmentation_config:
        print("Advanced augmentations enabled:")
        print(f"  Perlin noise: prob={augmentation_config.get('perlin_prob', 0.5)}, intensity={augmentation_config.get('perlin_intensity', 0.1)}")
        print(f"  Texture noise: prob={augmentation_config.get('texture_prob', 0.3)}")
        print(f"  Perspective warp: prob={augmentation_config.get('perspective_prob', 0.3)}")
        print(f"  Color jitter: prob={augmentation_config.get('color_prob', 0.5)}")

    # Pixel regularizer parameters
    pixel_weight = float(cfg.get("pixel_weight", 0.0))
    js_weight = float(cfg.get("js_weight", 0.0))
    generate_pixel_target = pixel_weight > 0 or js_weight > 0
    zero_mv = cfg.get("zero_mv", None)
    mv_to_pixel = cfg.get("mv_to_pixel", None)
    timespan_cfg = cfg.get("timespan", {})
    timespan = (int(timespan_cfg.get("t0", 118)), int(timespan_cfg.get("t1", 2080))) if timespan_cfg else None
    pixel_thickness = int(cfg.get("pixel_thickness", 2))

    # Pre-warm ALL augmentation caches BEFORE creating DataLoader workers
    # This includes Perlin, texture, mold, water_stain, etc.
    # Caches are saved to mmap files for efficient worker sharing
    # With DDP, each rank computes different caches in parallel for faster startup
    if augment and augmentation_config:
        from augmentation_cache import (
    prewarm_all_augmentation_caches, 
    set_cache_dir, 
    create_shared_memory_caches, 
    cleanup_shared_memory
)       
        print(f"[Rank {rank}] Pre-warming augmentation caches (distributed across {world_size} ranks)...")
        
        # All caches (including Perlin) are now in the unified system
        # Each rank computes its assigned portion in parallel
        prewarm_all_augmentation_caches(
            shape=model_input_size,
            config=augmentation_config,
            rank=rank,
            world_size=world_size,
        )
        
        # Create Shared Memory caching on single rank per node (local_rank 0)
        # This loads ~25GB into RAM shared by all processes on this node
        if local_rank == 0:
            create_shared_memory_caches(shape=model_input_size)
        
        # Wait for SHM creation to complete
        timed_barrier(rank, world_size, "post-SHM-creation barrier")
        
        print(f"[Rank {rank}] All augmentation caches ready.")

    # Create DDP-aware dataloaders
    train_loader, val_loader, train_sampler, val_sampler = create_dataloaders_ddp(
        csv_file=args.csv_file,
        data_dir=args.data_dir,
        rectified_dir=args.rectified_dir,
        rank=rank,
        world_size=world_size,
        batch_size=int(cfg.get("batch_size", 2)),
        num_workers=int(cfg.get("num_workers", 4)),
        train_split=float(cfg.get("train_split", 0.9)),
        seed=int(cfg.get("seed", 42)),
        waveform_length=cfg.get("waveform_length", None),
        model_input_size=model_input_size,
        rectified_ref_size=rectified_ref_size,
        crop_ref=crop_tuple,
        segments=segments,
        target_segment=args.target_segment,
        augment=augment,
        cluster_csv=args.cluster_csv,
        target_cluster=args.target_cluster,
        exclude_cluster=args.exclude_cluster,
        generate_pixel_target=generate_pixel_target,
        zero_mv=zero_mv,
        mv_to_pixel=mv_to_pixel,
        timespan=timespan,
        pixel_thickness=pixel_thickness,
        augmentation_config=augmentation_config,
        # DataLoader optimization
        persistent_workers=bool(cfg.get("persistent_workers", True)),
        prefetch_factor=int(cfg.get("prefetch_factor", 4)),
    )

    # Log DataLoader info from ALL ranks
    print(f"[Rank {rank}] Train batches per GPU: {len(train_loader)}")
    print(f"[Rank {rank}] Val batches per GPU:   {len(val_loader) if val_loader is not None else 0}")
    print(f"[Rank {rank}] Effective batch size:  {int(cfg.get('batch_size', 2)) * world_size}")
    print(f"[Rank {rank}] Train sampler num_samples: {len(train_sampler)}")
    print(f"[Rank {rank}] Train sampler total_size: {train_sampler.total_size}")
    log_gpu_memory(rank, "After DataLoader creation: ")
    
    timed_barrier(rank, world_size, "post-DataLoader barrier")

    # Model setup
    norm_type = str(cfg.get("norm_type", "batch"))
    gn_groups = int(cfg.get("gn_groups", 32))
    use_checkpointing = bool(cfg.get("use_checkpointing", False))
    checkpoint_mode = str(cfg.get("checkpoint_mode", "full"))
    checkpoint_ratio = float(cfg.get("checkpoint_ratio", 1.0))

    if is_main:
        print(f"norm_type: {norm_type}, gn_groups: {gn_groups}")
        if use_checkpointing or checkpoint_mode != 'off':
            print(f"checkpointing: mode='{checkpoint_mode}', ratio={checkpoint_ratio}")
        else:
            print("checkpointing: disabled")

    decoder_dropout = float(cfg.get("decoder_dropout", 0.0))
    if is_main and decoder_dropout > 0:
        print(f"decoder_dropout: {decoder_dropout}")

    model = Stage2Net(
        pretrained=bool(cfg.get("pretrained", True)),
        norm_type=norm_type,
        gn_groups=gn_groups,
        use_checkpointing=use_checkpointing,
        checkpoint_mode=checkpoint_mode,
        checkpoint_ratio=checkpoint_ratio,
        decoder_dropout=decoder_dropout,
    )

    # Move model to device first
    model = model.to(device)

    log_gpu_memory(rank, "After model.to(device): ")
    
    # Wrap with DDP if distributed
    if world_size > 1:
        # Get DDP settings from config
        ddp_cfg = cfg.get("ddp", {})
        find_unused_parameters = bool(ddp_cfg.get("find_unused_parameters", False))
        
        print(f"[Rank {rank}] Wrapping model with DDP...")
        ddp_start = time.time()
        model = DDP(
            model,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            output_device=local_rank if torch.cuda.is_available() else None,
            find_unused_parameters=find_unused_parameters,
        )
        ddp_elapsed = time.time() - ddp_start
        print(f"[Rank {rank}] DDP wrapper completed in {ddp_elapsed:.3f}s")
        print(f"[Rank {rank}] DDP find_unused_parameters={find_unused_parameters}")
        log_gpu_memory(rank, "After DDP wrap: ")

    if is_main:
        print("\n" + "=" * 80)
        print("MODEL ARCHITECTURE")
        print("=" * 80)
        # Print the underlying model (without DDP wrapper)
        base_model = model.module if hasattr(model, 'module') else model
        print(base_model)
        print("=" * 80)

        bn_count = sum(1 for m in base_model.modules() if isinstance(m, torch.nn.BatchNorm2d))
        gn_count = sum(1 for m in base_model.modules() if isinstance(m, torch.nn.GroupNorm))
        print(f"BatchNorm2d layers: {bn_count}")
        print(f"GroupNorm layers:   {gn_count}")
        if norm_type == "group" and bn_count > 0:
            print("WARNING: BatchNorm layers still present despite norm_type=group!")
        print("=" * 80 + "\n")

    # Create trainer with DDP awareness
    trainer = Stage2TrainerDDP(
        model=model,
        config=cfg,
        device=device,
        rank=rank,
        world_size=world_size,
    )

    if is_main:
        use_ema = bool(cfg.get("use_ema", False))
        ema_decay = float(cfg.get("ema_decay", 0.999))
        print(f"EMA: {'enabled' if use_ema else 'disabled'}" + (f" (decay={ema_decay})" if use_ema else ""))

        pixel_pos_weight = float(cfg.get("pixel_pos_weight", 10.0))
        if pixel_weight > 0:
            print(f"Pixel regularizer: enabled (weight={pixel_weight}, pos_weight={pixel_pos_weight}, thickness={pixel_thickness})")
        else:
            print("Pixel regularizer: disabled")

        if js_weight > 0:
            print(f"JS divergence regularizer: enabled (weight={js_weight})")
        else:
            print("JS divergence regularizer: disabled")
        print("=" * 80 + "\n")

    start_epoch = 0
    if args.resume:
        if is_main:
            print(f"Resuming from: {args.resume}")
        start_epoch = trainer.load_checkpoint(args.resume) + 1

    epochs = int(cfg.get("epochs", 50))
    best_val_snr = float("-inf")  # SNR: higher is better
    best_train = float("inf")
    
    # Early stopping
    early_stopping = bool(cfg.get("early_stopping", False))
    early_stopping_patience = int(cfg.get("early_stopping_patience", 10))
    epochs_without_improvement = 0

    metrics_path = out_dir / "metrics.jsonl" if is_main else None

    timed_barrier(rank, world_size, "pre-training barrier")
    print(f"[Rank {rank}] Starting training loop...")
    
    try:
        for epoch in range(start_epoch, epochs):
            epoch_start = time.time()
            print(f"\n[Rank {rank}] ========== EPOCH {epoch+1}/{epochs} START ==========")
            log_gpu_memory(rank, f"Epoch {epoch} start: ")
            
            # CRITICAL: Set epoch for DistributedSampler to ensure proper shuffling
            train_sampler.set_epoch(epoch)
            if val_sampler is not None:
                val_sampler.set_epoch(epoch)
            print(f"[Rank {rank}] Samplers set to epoch {epoch}")

            t0 = datetime.now()
            train_start = time.time()
            train_losses = trainer.train_epoch(train_loader, epoch)
            train_elapsed = time.time() - train_start
            print(f"[Rank {rank}] Training epoch {epoch} completed in {train_elapsed:.1f}s")
            train_total = float(train_losses.get("total_loss", float("inf")))

            val_losses = {}
            val_snr = float("-inf")
            if val_loader is not None:
                val_start = time.time()
                val_losses = trainer.validate(val_loader, data_dir=args.data_dir)
                val_elapsed = time.time() - val_start
                print(f"[Rank {rank}] Validation epoch {epoch} completed in {val_elapsed:.1f}s")
                val_snr = float(val_losses.get("snr", float("-inf")))

            trainer.step_schedulers(val_snr if val_loader is not None else None)

            if val_loader is not None:
                # SNR: higher is better
                is_best = val_snr > best_val_snr
                if is_best:
                    best_val_snr = val_snr
                    trainer.best_loss = val_snr  # Store SNR as "best_loss" for compatibility
                    trainer.best_epoch = epoch
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
            else:
                is_best = train_total < best_train
                if is_best:
                    best_train = train_total
                    trainer.best_loss = train_total
                    trainer.best_epoch = epoch

            # Only rank 0 saves checkpoints
            if is_main:
                trainer.save_checkpoint(epoch, out_dir, is_best=is_best)

            dt = (datetime.now() - t0).total_seconds()
            epoch_elapsed = time.time() - epoch_start
            
            # Log from ALL ranks for debugging
            print(f"\n[Rank {rank}] " + "-" * 60)
            print(f"[Rank {rank}] Epoch {epoch+1}/{epochs} - total={epoch_elapsed:.1f}s, train={train_elapsed:.1f}s")
            print(f"[Rank {rank}] Train: {{{', '.join(f'{k}={v:.6f}' for k, v in train_losses.items())}}}")
            if val_loader is not None:
                print(f"[Rank {rank}] Val: {{{', '.join(f'{k}={v:.6f}' for k, v in val_losses.items())}}}")
            log_gpu_memory(rank, f"Epoch {epoch} end: ")
            print(f"[Rank {rank}] " + "-" * 60 + "\n")
            
            if is_main:
                record = {
                    "epoch": epoch,
                    "train": train_losses,
                    "val": val_losses,
                    "best_val_snr": best_val_snr,
                    "best_train_total_loss": best_train,
                }
                with open(metrics_path, "a") as f:
                    f.write(json.dumps(record) + "\n")

            # Synchronize at end of epoch with timing
            timed_barrier(rank, world_size, f"end-of-epoch-{epoch} barrier")

            # Early stopping check
            if early_stopping and val_loader is not None:
                if epochs_without_improvement >= early_stopping_patience:
                    if is_main:
                        print(f"\n*** EARLY STOPPING: No improvement in val SNR for {early_stopping_patience} epochs ***")
                        print(f"Best val SNR: {best_val_snr:.4f} dB at epoch {trainer.best_epoch}")
                    break

        if is_main:
            print("\nTraining completed.")
            print(f"Best checkpoint: {out_dir / 'checkpoint_best.pth'}")
            if val_loader is not None:
                print(f"Best val SNR: {best_val_snr:.4f} dB")
            else:
                print(f"Best train total_loss: {best_train:.6f}")

    finally:
        if local_rank == 0:
            cleanup_shared_memory()
        cleanup_ddp()


class Stage2TrainerDDP(Stage2Trainer):
    """
    DDP-aware Stage2 trainer that handles distributed training properly.
    """

    def __init__(
        self,
        model,
        config,
        device="cuda",
        rank=0,
        world_size=1,
    ):
        # Store DDP info before parent init
        self.rank = rank
        self.world_size = world_size
        self.is_main = (rank == 0)
        
        # The parent class will move model to device, but we've already done that
        # and wrapped with DDP. We need to handle this carefully.
        
        # Get the base model for parameter access
        self._base_model = model.module if hasattr(model, 'module') else model
        
        # Store model directly (already on device and wrapped)
        self.model = model
        self.device = device
        self.config = config

        # Initialize optimizer and other components (copied from parent, adapted)
        from torch import optim
        from torch.cuda.amp import GradScaler
        
        self.use_amp = bool(config.get("use_amp", True))
        self.scaler = GradScaler(enabled=self.use_amp)

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=float(config.get("lr", 2e-4)),
            weight_decay=float(config.get("weight_decay", 0.01)),
            betas=(0.9, 0.999),
        )

        # Learning rate scheduler
        scheduler_type = str(config.get("scheduler", "CosineAnnealing"))
        if scheduler_type == "ReduceLROnPlateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',  # SNR: higher is better
                factor=float(config.get("scheduler_factor", 0.5)),
                patience=int(config.get("scheduler_patience", 5)),
                min_lr=float(config.get("scheduler_min_lr", 1e-6)),
            )
            self.scheduler_type = "ReduceLROnPlateau"
        else:
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=int(config.get("epochs", 50)),
                eta_min=float(config.get("lr", 2e-4)) * 0.01,
            )
            self.scheduler_type = "CosineAnnealing"

        from predictor_trainer import PixelToWaveConfig, EMA
        
        p2w = config.get("pixel_to_wave", {}) or {}
        self.p2w_cfg = PixelToWaveConfig(
            method=str(p2w.get("method", "sigmoid_norm")),
            softmax_beta=float(p2w.get("softmax_beta", 4.0)),
            eps=float(p2w.get("eps", 1e-6)),
        )

        self.zero_mv_px = torch.tensor(config.get("zero_mv", [703.5, 987.5, 1271.5, 1531.5]), dtype=torch.float32)
        self.mv_to_pixel = float(config.get("mv_to_pixel", 79.0))
        self.t0 = int(config.get("timespan", {}).get("t0", 118))
        self.t1 = int(config.get("timespan", {}).get("t1", 2080))

        self.loss_type = str(config.get("loss_type", "l1")).lower()
        self.smoothness_weight = float(config.get("smoothness_weight", 0.0))

        self.pixel_weight = float(config.get("pixel_weight", 0.0))
        self.pixel_pos_weight = float(config.get("pixel_pos_weight", 10.0))
        self.label_smoothing = float(config.get("label_smoothing", 0.0))
        self.js_weight = float(config.get("js_weight", 0.0))

        self.max_grad_norm = float(config.get("max_grad_norm", 1.0))

        # EMA (use base model for EMA)
        self.use_ema = bool(config.get("use_ema", False))
        self.ema_decay = float(config.get("ema_decay", 0.999))
        self.ema = None
        if self.use_ema:
            self.ema = EMA(self._base_model, decay=self.ema_decay)

        self.best_loss = float("inf")
        self.best_epoch = 0

    def train_epoch(self, train_loader, epoch):
        """Override to add rank-aware logging with detailed timing."""
        from collections import defaultdict
        import numpy as np
        
        epoch_losses = defaultdict(list)
        data_load_times = []
        forward_times = []
        backward_times = []
        step_times = []
        
        data_start = time.time()
        for batch_idx, batch in enumerate(train_loader):
            data_load_time = time.time() - data_start
            data_load_times.append(data_load_time)
            
            step_start = time.time()
            losses = self.train_step(batch)
            step_time = time.time() - step_start
            step_times.append(step_time)
            
            for k, v in losses.items():
                epoch_losses[k].append(v)

            # Log from ALL ranks for debugging (more frequently)
            log_interval = int(self.config.get("log_interval", 10))
            if batch_idx % log_interval == 0:
                log_str = (
                    f"[Rank {self.rank}] Epoch {epoch} [{batch_idx}/{len(train_loader)}] "
                    f"loss={losses.get('total_loss', 0):.4f} reg={losses.get('reg_loss', 0):.4f} "
                    f"data_load={data_load_time*1000:.1f}ms step={step_time*1000:.1f}ms"
                )
                if "pixel_loss" in losses:
                    log_str += f" pixel={losses.get('pixel_loss', 0):.4f}"
                print(log_str)
                
                # Periodic GPU memory check
                if batch_idx % (log_interval * 5) == 0:
                    log_gpu_memory(self.rank, f"Batch {batch_idx}: ")
            
            data_start = time.time()
        
        # Summary statistics from all ranks
        print(f"\n[Rank {self.rank}] Epoch {epoch} timing summary:")
        print(f"[Rank {self.rank}]   Data loading: mean={np.mean(data_load_times)*1000:.1f}ms, max={np.max(data_load_times)*1000:.1f}ms, total={np.sum(data_load_times):.1f}s")
        print(f"[Rank {self.rank}]   Step time: mean={np.mean(step_times)*1000:.1f}ms, max={np.max(step_times)*1000:.1f}ms, total={np.sum(step_times):.1f}s")
        log_gpu_memory(self.rank, f"Epoch {epoch} end: ")

        return {k: float(np.mean(v)) for k, v in epoch_losses.items()}

    def step_schedulers(self, val_metric: float = None):
        """Step the learning rate scheduler.
        
        Args:
            val_metric: Validation metric (SNR) for ReduceLROnPlateau scheduler.
                        Ignored for other schedulers.
        """
        if self.scheduler_type == "ReduceLROnPlateau":
            if val_metric is not None:
                self.scheduler.step(val_metric)
        else:
            self.scheduler.step()

    def save_checkpoint(self, epoch, save_dir, is_best=False):
        """Override to save base model state (without DDP wrapper)."""
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Get state dict from base model (unwrap DDP)
        model_state = self._base_model.state_dict()
        
        ckpt = {
            "epoch": epoch,
            "state_dict": model_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": self.config,
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
        }
        if self.ema is not None:
            ckpt["ema_state_dict"] = self.ema.state_dict()
            # Save EMA shadow weights directly as model state_dict format for easy inference loading
            ckpt["ema_model_state_dict"] = {k: v.clone() for k, v in self.ema.shadow.items()}

        torch.save(ckpt, save_dir / "checkpoint_latest.pth")
        if is_best:
            torch.save(ckpt, save_dir / "checkpoint_best.pth")
        if epoch % int(self.config.get("save_interval", 10)) == 0:
            torch.save(ckpt, save_dir / f"checkpoint_epoch_{epoch}.pth")

    def load_checkpoint(self, checkpoint_path):
        """Override to load into base model (handle DDP wrapper)."""
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self._base_model.load_state_dict(ckpt["state_dict"], strict=True)
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.best_loss = float(ckpt.get("best_loss", float("inf")))
        self.best_epoch = int(ckpt.get("best_epoch", 0))

        if self.ema is not None and "ema_state_dict" in ckpt:
            self.ema.load_state_dict(ckpt["ema_state_dict"])

        return int(ckpt["epoch"])


if __name__ == "__main__":
    main()
