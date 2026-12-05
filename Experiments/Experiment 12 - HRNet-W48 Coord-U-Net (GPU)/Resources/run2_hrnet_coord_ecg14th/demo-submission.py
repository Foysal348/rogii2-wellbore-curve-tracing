#!/usr/bin/env python3
"""demo-submission.py

Local end-to-end demo to generate a PhysioNet-format submission.csv.

This script runs:
  Stage0 (normalize) + Stage1 (rectify) + Stage2 (predict waveform)
for each ECG image in datasets/test/, then writes submission rows that match
`datasets/test.csv`.

Example:
  python demo-submission.py \
    --test_csv datasets/test.csv \
    --data_dir datasets \
    --rectify_stage0_checkpoint archive/weight/stage0-last.checkpoint.pth \
    --rectify_stage1_checkpoint archive/weight/stage1-last.checkpoint.pth \
    --stage2_checkpoint output_stage2/checkpoint_best.pth \
    --config config_predictor.yaml \
    --output submission.csv \
    --device cuda
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


def _require(pkg: str, err: Exception) -> None:
    raise RuntimeError(
        f"Missing required dependency '{pkg}'. "
        f"Install it (see cmds.txt) and retry. Original error: {err}"
    )


try:
    import cv2
except Exception as e:  # pragma: no cover
    _require("opencv-python", e)

try:
    import torch
except Exception as e:  # pragma: no cover
    _require("torch", e)

try:
    import yaml
except Exception as e:  # pragma: no cover
    _require("pyyaml", e)

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

# Repo-local imports (assumes running from repo root)
from stage0_model import Net as Stage0Net
from stage1_model import Net as Stage1Net
from stage2_model import Net as Stage2Net


# Stage0/1 helper modules import cc3d; keep error message actionable.
try:
    import stage0_common
    import stage1_common
except Exception as e:  # pragma: no cover
    _require("connected-components-3d (cc3d)", e)

from predictor_trainer import Stage2Trainer


LEADS = [
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
]


@dataclass
class GeometryConfig:
    rectified_ref_size: Tuple[int, int]  # (H, W)
    crop_ref: Tuple[int, int, int, int]  # (x0, x1, y0, y1) in ref coords
    model_input_size: Tuple[int, int]  # (H, W)


def load_config(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with open(p, "r") as f:
        return yaml.safe_load(f)


def parse_geometry(cfg: dict) -> GeometryConfig:
    ref_h, ref_w = cfg.get("rectified_ref_size", [1700, 2200])
    mi_h, mi_w = cfg.get("model_input_size", [1696, 2176])
    crop_ref = cfg.get("crop_ref", {})
    x0 = int(crop_ref.get("x0", 0))
    x1 = int(crop_ref.get("x1", 2176))
    y0 = int(crop_ref.get("y0", 0))
    y1 = int(crop_ref.get("y1", 1696))
    return GeometryConfig(
        rectified_ref_size=(int(ref_h), int(ref_w)),
        crop_ref=(x0, x1, y0, y1),
        model_input_size=(int(mi_h), int(mi_w)),
    )


def pick_device(requested: str) -> str:
    if requested.startswith("cuda") and torch.cuda.is_available():
        return requested
    return "cpu"


def _autocast_ctx(device: str, enabled: bool = True):
    if not enabled:
        return torch.autocast(device_type="cpu", enabled=False)
    if device.startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    return torch.autocast(device_type="cpu", enabled=False)


def _resolve_checkpoint(path_str: str, fallbacks: Iterable[str] = ()) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    for fb in fallbacks:
        q = Path(fb)
        if q.exists():
            return q
    raise FileNotFoundError(f"Checkpoint not found: {path_str} (and no fallbacks exist)")


def load_stage0(stage0_ckpt: str, device: str) -> torch.nn.Module:
    net = Stage0Net(pretrained=False)
    net = stage0_common.load_net(net, stage0_ckpt)
    net.to(device)
    net.eval()
    return net


def load_stage1(stage1_ckpt: str, device: str) -> torch.nn.Module:
    net = Stage1Net(pretrained=False)
    net = stage1_common.load_net(net, stage1_ckpt)
    net.to(device)
    net.eval()
    return net


def load_stage2(cfg: dict, stage2_ckpt: str, device: str) -> Tuple[torch.nn.Module, Stage2Trainer]:
    # If user passed an output directory, prefer checkpoint_best then latest.
    p = Path(stage2_ckpt)
    if p.is_dir():
        stage2_ckpt_path = _resolve_checkpoint(
            str(p / "checkpoint_best.pth"),
            fallbacks=[str(p / "checkpoint_latest.pth")],
        )
    else:
        # If they pointed at best but it's missing, try latest in same folder.
        fallbacks: List[str] = []
        if p.name == "checkpoint_best.pth":
            fallbacks.append(str(p.with_name("checkpoint_latest.pth")))
        stage2_ckpt_path = _resolve_checkpoint(str(p), fallbacks=fallbacks)

    # Peek into checkpoint to get norm_type/gn_groups from stored config (if present).
    # This ensures model architecture matches what was trained.
    ckpt_obj = torch.load(stage2_ckpt_path, map_location=device)
    ckpt_cfg = {}
    if isinstance(ckpt_obj, dict) and "config" in ckpt_obj:
        ckpt_cfg = ckpt_obj.get("config", {}) or {}

    # Prefer checkpoint config; fallback to provided cfg; then defaults.
    norm_type = str(ckpt_cfg.get("norm_type", cfg.get("norm_type", "batch")))
    gn_groups = int(ckpt_cfg.get("gn_groups", cfg.get("gn_groups", 32)))

    model = Stage2Net(
        pretrained=False,  # We're loading weights, pretrained encoder not needed
        norm_type=norm_type,
        gn_groups=gn_groups,
    )
    trainer = Stage2Trainer(model=model, config=cfg, device=device)

    # Load weights from checkpoint - prefer EMA weights if available
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
        # Prefer EMA weights for inference (smoother, better generalization)
        # Use strict=False because EMA state dict may not include registered buffers
        # (D, mean, std) which are correctly initialized from __init__
        if "ema_model_state_dict" in ckpt_obj:
            print(f"[Stage2] Loading EMA weights from checkpoint")
            missing, unexpected = trainer.model.load_state_dict(
                ckpt_obj["ema_model_state_dict"], strict=False
            )
            if missing:
                print(f"[Stage2] Missing keys (using defaults): {missing}")
            if unexpected:
                print(f"[Stage2] Unexpected keys (ignored): {unexpected}")
        else:
            print(f"[Stage2] Loading regular weights (no EMA weights found)")
            missing, unexpected = trainer.model.load_state_dict(
                ckpt_obj["state_dict"], strict=False
            )
            if missing:
                print(f"[Stage2] Missing keys (using defaults): {missing}")
            if unexpected:
                print(f"[Stage2] Unexpected keys (ignored): {unexpected}")
    elif isinstance(ckpt_obj, dict):
        # Try raw state dict.
        try:
            trainer.model.load_state_dict(ckpt_obj, strict=True)
        except Exception as e:
            raise RuntimeError(
                f"Unrecognized Stage2 checkpoint format at {stage2_ckpt_path}. "
                f"Expected a dict with 'state_dict' or a raw state_dict. Error: {e}"
            )
    else:
        raise RuntimeError(f"Unrecognized Stage2 checkpoint type at {stage2_ckpt_path}: {type(ckpt_obj)}")

    trainer.model.eval()
    return trainer.model, trainer


def canonical_crop_and_resize(rectified_rgb: np.ndarray, geom: GeometryConfig) -> np.ndarray:
    """Match Stage2WaveformDataset._canonical_crop() behavior."""
    H, W = rectified_rgb.shape[:2]
    ref_h, ref_w = geom.rectified_ref_size
    sx = W / float(ref_w)
    sy = H / float(ref_h)

    x0_ref, x1_ref, y0_ref, y1_ref = geom.crop_ref

    x0 = int(round(x0_ref * sx))
    x1 = int(round(x1_ref * sx))
    y0 = int(round(y0_ref * sy))
    y1 = int(round(y1_ref * sy))

    x0 = max(0, min(W - 1, x0))
    x1 = max(0, min(W, x1))
    y0 = max(0, min(H - 1, y0))
    y1 = max(0, min(H, y1))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid crop after scaling: {(x0, x1, y0, y1)} for image {(H, W)}")

    crop = rectified_rgb[y0:y1, x0:x1]
    out_h, out_w = geom.model_input_size
    crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return crop


def rectify_image_stage01(
    image_rgb: np.ndarray,
    stage0_net: torch.nn.Module,
    stage1_net: torch.nn.Module,
    device: str,
    use_amp: bool,
    target_size: Tuple[int, int] = (3024, 4032),
) -> np.ndarray:
    """Mirror preprocess_rectify.RectificationPipeline.process_image() for a single image."""

    # Stage0
    batch0 = stage0_common.image_to_batch(image_rgb)
    with torch.no_grad():
        with _autocast_ctx(device, enabled=use_amp):
            out0 = stage0_net(batch0)
    rotated, keypoint = stage0_common.output_to_predict(image_rgb, batch0, out0)
    normalised_low, keypoint, _homo = stage0_common.normalise_by_homography(rotated, keypoint)
    if normalised_low is None or normalised_low.size == 0:
        raise RuntimeError("Stage0 normalization failed")

    # Stage1 (model expects stage1_common.HEIGHT x stage1_common.WIDTH)
    H1, W1 = normalised_low.shape[:2]
    if (H1, W1) != (stage1_common.HEIGHT, stage1_common.WIDTH):
        stage1_input = cv2.resize(
            normalised_low,
            (stage1_common.WIDTH, stage1_common.HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        stage1_input = normalised_low

    image_tensor = (
        torch.from_numpy(np.ascontiguousarray(stage1_input.transpose(2, 0, 1)))
        .unsqueeze(0)
        .byte()
        .to(device)
    )
    batch1 = {"image": image_tensor}

    with torch.no_grad():
        with _autocast_ctx(device, enabled=use_amp):
            out1 = stage1_net(batch1)
    gridpoint_xy, _more = stage1_common.output_to_predict(stage1_input, batch1, out1)

    # High-res normalized image + scaled grid points
    th, tw = target_size
    normalised_high, _kp2, _homo2 = stage0_common.normalise_by_homography(
        rotated,
        keypoint,
        target_size=(th, tw),
    )

    scale_x = tw / float(stage1_common.WIDTH)
    scale_y = th / float(stage1_common.HEIGHT)
    gridpoint_high = gridpoint_xy.copy()
    gridpoint_high[..., 0] *= scale_x
    gridpoint_high[..., 1] *= scale_y

    rectified = stage1_common.rectify_image(
        normalised_high,
        gridpoint_high,
        target_size=(th, tw),
    )
    if rectified is None or rectified.size == 0:
        raise RuntimeError("Stage1 rectification failed")

    return rectified


def predict_waveform_stage2(
    crop_rgb_u8: np.ndarray,
    trainer: Stage2Trainer,
    target_len: int,
    device: str,
    use_amp: bool,
    use_tta: bool = True,
) -> np.ndarray:
    """Predict waveform with optional horizontal flip TTA.
    
    TTA approach:
    1. Normal prediction on original image
    2. Horizontal flip the image
    3. Predict pixel logits on flipped image
    4. Flip pixel logits back horizontally (so timespan aligns with original)
    5. Extract waveform from flipped-back pixel logits
    6. Average the two waveform predictions
    
    Why flip pixel logits back? The model extracts waveforms from fixed columns [t0:t1].
    If we just flip the image and predict, the timespan region contains different 
    waveform content. By flipping pixel logits back, we restore spatial alignment.
    """
    image_t = torch.from_numpy(np.ascontiguousarray(crop_rgb_u8.transpose(2, 0, 1))).unsqueeze(0).to(torch.uint8)
    image_t = image_t.to(device)

    with torch.no_grad():
        with _autocast_ctx(device, enabled=use_amp):
            # Normal prediction
            mv_hat, _aux = trainer._predict_waveform(image_t, target_len=int(target_len))
            mv_hat = mv_hat.detach().float().cpu().numpy()[0]  # (4, L)
            
            if use_tta:
                # Horizontal flip prediction - work at pixel level
                crop_flipped = np.ascontiguousarray(crop_rgb_u8[:, ::-1, :])
                image_flipped_t = torch.from_numpy(crop_flipped.transpose(2, 0, 1)).unsqueeze(0).to(torch.uint8)
                image_flipped_t = image_flipped_t.to(device)
                
                # Get raw model output (pixel logits)
                batch_flipped = {"image": image_flipped_t}
                out_flipped = trainer.model(batch_flipped)
                pixel_logit_flipped = out_flipped["pixel_logit"]  # (1, 4, H, W)
                
                # Flip pixel logits back horizontally to restore spatial alignment
                pixel_logit_unflipped = torch.flip(pixel_logit_flipped, dims=[-1])  # flip W dimension
                
                # Now extract waveform from the unflipped pixel logits
                # This matches _predict_waveform logic
                from predictor_trainer import pixel_logits_to_y, y_to_mv
                import torch.nn.functional as F
                
                _, _, H, W = pixel_logit_unflipped.shape
                y_hat_flipped = pixel_logits_to_y(
                    pixel_logit_unflipped, 
                    trainer.p2w_cfg, 
                    zero_mv_px=trainer.zero_mv_px
                )  # (1, 4, W)
                
                t0 = max(0, min(W, trainer.t0))
                t1 = max(0, min(W, trainer.t1))
                y_hat_flipped = y_hat_flipped[..., t0:t1]  # (1, 4, Wt)
                mv_hat_flipped = y_to_mv(y_hat_flipped, trainer.zero_mv_px, trainer.mv_to_pixel)
                mv_hat_flipped = F.interpolate(mv_hat_flipped, size=target_len, mode="linear", align_corners=False)
                mv_hat_flipped = mv_hat_flipped.detach().float().cpu().numpy()[0]  # (4, L)
                
                # Average the two predictions
                mv_hat = (mv_hat + mv_hat_flipped) / 2.0

    if not np.isfinite(mv_hat).all():
        mv_hat = np.nan_to_num(mv_hat, nan=0.0, posinf=0.0, neginf=0.0)

    return mv_hat.astype(np.float32, copy=False)


def _resample_1d(x: np.ndarray, out_len: int) -> np.ndarray:
    if len(x) == out_len:
        return x.astype(np.float32, copy=False)
    if out_len <= 1:
        return np.zeros((out_len,), dtype=np.float32)
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=True)
    xq = np.linspace(0.0, 1.0, num=out_len, endpoint=True)
    return np.interp(xq, xp, x.astype(np.float64)).astype(np.float32)


def apply_einthoven_correction(
    lead_I: np.ndarray,
    lead_II_short: np.ndarray,
    lead_III: np.ndarray,
    alpha: float = 0.33,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Einthoven's law correction to limb leads.
    
    Einthoven's law states: II = I + III
    
    This function computes the violation of this constraint and redistributes
    the error across all three leads to enforce physical consistency.
    
    Args:
        lead_I: Lead I waveform (2.5s segment)
        lead_II_short: Lead II short segment (2.5s, NOT the full rhythm strip)
        lead_III: Lead III waveform (2.5s segment)
        alpha: Correction strength (0.0 = no correction, 1.0 = full correction)
               Default 0.33 distributes error equally across 3 leads.
    
    Returns:
        Tuple of corrected (lead_I, lead_II_short, lead_III)
    """
    # Resample to common length for comparison
    L = len(lead_II_short)
    I_rs = _resample_1d(lead_I, L) if len(lead_I) != L else lead_I.astype(np.float32)
    III_rs = _resample_1d(lead_III, L) if len(lead_III) != L else lead_III.astype(np.float32)
    II_short = lead_II_short.astype(np.float32)
    
    # Compute Einthoven violation: e = II - (I + III)
    # If Einthoven's law held perfectly, e would be 0
    e = II_short - (I_rs + III_rs)
    
    # Redistribute error:
    # - Add alpha*e to I and III (they were too small)
    # - Subtract alpha*e from II_short (it was too large)
    I_corr = I_rs + alpha * e
    III_corr = III_rs + alpha * e
    II_corr = II_short - alpha * e
    
    # Resample back to original lengths
    I_out = _resample_1d(I_corr, len(lead_I))
    III_out = _resample_1d(III_corr, len(lead_III))
    
    return I_out, II_corr, III_out


def split_4strip_to_12lead(
    mv_hat_4: np.ndarray,
    lengths_by_lead: Dict[str, int],
    use_einthoven: bool = True,
    einthoven_alpha: float = 0.33,
) -> Dict[str, np.ndarray]:
    """Convert 4-strip waveform into 12 leads (PhysioNet layout).

    mv_hat_4: (4, L_II_full)
    lengths_by_lead: per-lead output lengths (number_of_rows) from test.csv
    use_einthoven: If True, apply Einthoven's law correction to I, II_short, III
    einthoven_alpha: Correction strength (default 0.33)

    Returns dict for all 12 leads.
    """
    if mv_hat_4.shape[0] != 4:
        raise ValueError(f"Expected mv_hat_4 shape (4,L), got {mv_hat_4.shape}")

    # Full rhythm strip is II
    L_full = int(lengths_by_lead["II"])

    strip0 = _resample_1d(mv_hat_4[0], out_len=L_full)
    strip1 = _resample_1d(mv_hat_4[1], out_len=L_full)
    strip2 = _resample_1d(mv_hat_4[2], out_len=L_full)
    rhythm = _resample_1d(mv_hat_4[3], out_len=L_full)

    out: Dict[str, np.ndarray] = {}

    def split_strip(strip: np.ndarray, leads: List[str], lengths: List[int]) -> None:
        total = int(sum(lengths))
        if total != len(strip):
            strip = _resample_1d(strip, out_len=total)
        idx = np.cumsum(lengths)[:-1]
        parts = np.split(strip, idx)
        for lead, part, L in zip(leads, parts, lengths):
            if len(part) != int(L):
                part = _resample_1d(part, out_len=int(L))
            out[lead] = part.astype(np.float32, copy=False)

    # Strip 0
    leads0 = ["I", "aVR", "V1", "V4"]
    lens0 = [int(lengths_by_lead[k]) for k in leads0]
    split_strip(strip0, leads0, lens0)

    # Strip 1: II is quarter layout, plus rhythm II separately.
    leads1 = ["II", "aVL", "V2", "V5"]
    L_aVL = int(lengths_by_lead["aVL"])
    L_V2 = int(lengths_by_lead["V2"])
    L_V5 = int(lengths_by_lead["V5"])
    L_II_piece = max(0, L_full - (L_aVL + L_V2 + L_V5))
    lens1 = [int(L_II_piece), L_aVL, L_V2, L_V5]
    split_strip(strip1, leads1, lens1)

    # Strip 2
    leads2 = ["III", "aVF", "V3", "V6"]
    lens2 = [int(lengths_by_lead[k]) for k in leads2]
    split_strip(strip2, leads2, lens2)

    # Apply Einthoven correction before overwriting II with rhythm strip
    # This corrects I, II_short (from strip1), and III using physics constraint: II = I + III
    if use_einthoven and "I" in out and "II" in out and "III" in out:
        II_short = out["II"]  # This is the short segment from strip 1
        I_corr, II_short_corr, III_corr = apply_einthoven_correction(
            lead_I=out["I"],
            lead_II_short=II_short,
            lead_III=out["III"],
            alpha=einthoven_alpha,
        )
        out["I"] = I_corr
        out["III"] = III_corr
        # Note: II_short_corr is discarded since we use the full rhythm strip for II

    # Rhythm strip overrides II (the full 10s lead II from strip 3)
    out["II"] = rhythm.astype(np.float32, copy=False)

    # Ensure all leads exist
    for lead in LEADS:
        if lead not in out:
            out[lead] = np.zeros((int(lengths_by_lead[lead]),), dtype=np.float32)

    # Final length check
    for lead in LEADS:
        L = int(lengths_by_lead[lead])
        if len(out[lead]) != L:
            out[lead] = _resample_1d(out[lead], out_len=L)

    return out


def iter_groups(df: pd.DataFrame) -> Iterable[Tuple[str, pd.DataFrame]]:
    gb = df.groupby("id", sort=False)
    for image_id, g in gb:
        yield str(image_id), g


def main() -> None:
    p = argparse.ArgumentParser(description="Generate submission.csv using Stage0+Stage1+Stage2")

    p.add_argument("--test_csv", type=str, default="datasets/test.csv")
    p.add_argument("--data_dir", type=str, default="datasets")

    p.add_argument(
        "--rectify_stage0_checkpoint",
        type=str,
        default="archive/weight/stage0-last.checkpoint.pth",
    )
    p.add_argument(
        "--rectify_stage1_checkpoint",
        type=str,
        default="archive/weight/stage1-last.checkpoint.pth",
    )
    p.add_argument(
        "--stage2_checkpoint",
        type=str,
        default="output_stage2/checkpoint_best.pth",
        help="Path to Stage2 checkpoint file OR output directory containing checkpoint_best.pth",
    )
    p.add_argument("--config", type=str, default="config_predictor.yaml")

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no_amp", action="store_true", help="Disable AMP even on CUDA")

    p.add_argument("--output", type=str, default="submission.csv")
    p.add_argument("--max_images", type=int, default=None)
    p.add_argument(
        "--no_tta",
        action="store_true",
        help="Disable horizontal flip TTA (Test-Time Augmentation)",
    )
    p.add_argument(
        "--no_einthoven",
        action="store_true",
        help="Disable Einthoven's law correction for limb leads (II = I + III)",
    )

    p.add_argument(
        "--cache_rectified_dir",
        type=str,
        default=None,
        help="Optional directory to cache rectified images (speeds up reruns)",
    )
    p.add_argument(
        "--disable_cache",
        action="store_true",
        help="Force-disable rectified caching even if --cache_rectified_dir is set",
    )

    args = p.parse_args()
    if args.disable_cache:
        args.cache_rectified_dir = None

    repo_root = Path.cwd()
    test_csv = Path(args.test_csv)
    data_dir = Path(args.data_dir)
    test_img_dir = data_dir / "test"

    if not test_csv.exists():
        raise FileNotFoundError(f"test_csv not found: {test_csv}")
    if not test_img_dir.exists():
        raise FileNotFoundError(f"test image directory not found: {test_img_dir}")

    device = pick_device(args.device)
    use_amp = (not args.no_amp) and device.startswith("cuda")

    cfg = load_config(args.config)
    geom = parse_geometry(cfg)

    stage0_ckpt = _resolve_checkpoint(args.rectify_stage0_checkpoint)
    stage1_ckpt = _resolve_checkpoint(args.rectify_stage1_checkpoint)

    print("=" * 80)
    print("Demo submission generation")
    print("- repo_root:", repo_root)
    print("- test_csv:", test_csv)
    print("- test_img_dir:", test_img_dir)
    print("- device:", device)
    print("- amp:", use_amp)
    print("- stage0_ckpt:", stage0_ckpt)
    print("- stage1_ckpt:", stage1_ckpt)
    print("- stage2_ckpt:", args.stage2_checkpoint)
    print("- tta:", not args.no_tta)
    print("- einthoven:", not args.no_einthoven)
    if args.cache_rectified_dir:
        print("- cache_rectified_dir:", args.cache_rectified_dir)
    else:
        print("- cache_rectified_dir: (disabled)")
    print("=" * 80)

    # Load metadata
    df = pd.read_csv(test_csv)
    if not {"id", "lead", "fs", "number_of_rows"}.issubset(set(df.columns)):
        raise ValueError(f"Unexpected test.csv columns: {list(df.columns)}")
    df["id"] = df["id"].astype(str)

    # Load models
    stage0_net = load_stage0(str(stage0_ckpt), device=device)
    stage1_net = load_stage1(str(stage1_ckpt), device=device)
    _stage2_model, trainer = load_stage2(cfg, args.stage2_checkpoint, device=device)

    cache_dir: Optional[Path] = Path(args.cache_rectified_dir) if args.cache_rectified_dir else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    # Output writer
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    groups = list(iter_groups(df))
    if args.max_images is not None:
        groups = groups[: int(args.max_images)]

    it = groups
    if tqdm is not None:
        it = tqdm(groups, desc="Generating", total=len(groups))

    fail_ids: List[str] = []

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "value"])

        for image_id, g in it:
            img_path = test_img_dir / f"{image_id}.png"

            # Per-lead lengths from metadata
            lengths_by_lead = {str(r.lead): int(r.number_of_rows) for r in g.itertuples(index=False)}

            # Fallback length for missing leads (use median of available lengths or default)
            fallback_len = int(np.median(list(lengths_by_lead.values()))) if lengths_by_lead else 2500
            for lead in LEADS:
                if lead not in lengths_by_lead:
                    lengths_by_lead[lead] = fallback_len

            L_full = int(lengths_by_lead.get("II", fallback_len))

            try:
                if not img_path.exists():
                    raise FileNotFoundError(f"Image not found: {img_path}")

                # Load image
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f"Failed to read image: {img_path}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                # Rectify (or load cache)
                rectified_rgb: Optional[np.ndarray] = None
                if cache_dir is not None:
                    cache_path = cache_dir / f"{image_id}.rectified.png"
                    if cache_path.exists():
                        cbgr = cv2.imread(str(cache_path), cv2.IMREAD_COLOR)
                        if cbgr is not None:
                            rectified_rgb = cv2.cvtColor(cbgr, cv2.COLOR_BGR2RGB)

                if rectified_rgb is None:
                    rectified_rgb = rectify_image_stage01(
                        rgb,
                        stage0_net=stage0_net,
                        stage1_net=stage1_net,
                        device=device,
                        use_amp=use_amp,
                    )
                    if cache_dir is not None:
                        cache_path = cache_dir / f"{image_id}.rectified.png"
                        cv2.imwrite(str(cache_path), cv2.cvtColor(rectified_rgb, cv2.COLOR_RGB2BGR))

                # Canonical crop + resize
                crop_rgb = canonical_crop_and_resize(rectified_rgb, geom=geom)

                # Predict (with optional TTA)
                mv_hat_4 = predict_waveform_stage2(
                    crop_rgb_u8=crop_rgb,
                    trainer=trainer,
                    target_len=L_full,
                    device=device,
                    use_amp=use_amp,
                    use_tta=not args.no_tta,
                )

                # Split
                lead_pred = split_4strip_to_12lead(mv_hat_4, lengths_by_lead=lengths_by_lead, use_einthoven=not args.no_einthoven)

            except Exception as e:
                fail_ids.append(image_id)
                lead_pred = {lead: np.zeros((int(lengths_by_lead[lead]),), dtype=np.float32) for lead in LEADS}
                if tqdm is None:
                    print(f"[warn] failed {image_id}: {e}")

            # Write rows in the order of test.csv group
            for r in g.itertuples(index=False):
                lead = str(r.lead)
                nrows = int(r.number_of_rows)
                arr = lead_pred[lead]
                if len(arr) != nrows:
                    arr = _resample_1d(arr, out_len=nrows)
                # Write each sample
                for i in range(nrows):
                    w.writerow([f"{image_id}_{i}_{lead}", float(arr[i])])

    print("\nDone.")
    print("Output:", out_path)
    if len(fail_ids) > 0:
        print(f"Failures ({len(fail_ids)}):", fail_ids[:10], "..." if len(fail_ids) > 10 else "")


if __name__ == "__main__":
    main()
