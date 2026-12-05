from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.cuda.amp import GradScaler, autocast

try:
    import scipy.optimize
    import scipy.signal
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    scipy = None
    _HAS_SCIPY = False


LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
MAX_TIME_SHIFT = 0.2
PERFECT_SCORE = 1e6


class ParticipantVisibleError(Exception):
    pass


def compute_power(label: np.ndarray, prediction: np.ndarray) -> Tuple[float, float]:
    if label.ndim != 1 or prediction.ndim != 1:
        raise ParticipantVisibleError('Inputs must be 1-dimensional arrays.')
    finite_mask = np.isfinite(prediction)
    if not np.any(finite_mask):
        raise ParticipantVisibleError("The 'prediction' array contains no finite values (all NaN or inf).")

    prediction = prediction.copy()
    prediction[~np.isfinite(prediction)] = 0
    noise = label - prediction
    p_signal = np.sum(label ** 2)
    p_noise = np.sum(noise ** 2)
    return float(p_signal), float(p_noise)


def compute_snr(signal: float, noise: float) -> float:
    if noise == 0:
        snr = PERFECT_SCORE
    elif signal == 0:
        snr = 0
    else:
        snr = min((signal / noise), PERFECT_SCORE)
    return float(snr)


def align_signals(label: np.ndarray, pred: np.ndarray, max_shift: float = float('inf')) -> np.ndarray:
    if np.any(~np.isfinite(label)):
        raise ParticipantVisibleError('values in label should all be finite')
    if np.sum(np.isfinite(pred)) == 0:
        raise ParticipantVisibleError('prediction can not all be infinite')

    label_arr = np.asarray(label, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)

    label_mean = np.mean(label_arr)
    pred_mean = np.mean(pred_arr)

    label_arr_centered = label_arr - label_mean
    pred_arr_centered = pred_arr - pred_mean

    correlation = scipy.signal.correlate(label_arr_centered, pred_arr_centered, mode='full')

    n_label = np.size(label_arr)
    n_pred = np.size(pred_arr)

    lags = scipy.signal.correlation_lags(n_label, n_pred, mode='full')
    valid_lags_mask = (lags >= -max_shift) & (lags <= max_shift)

    max_correlation = np.nanmax(correlation[valid_lags_mask])
    all_max_indices = np.flatnonzero(correlation == max_correlation)
    best_idx = min(all_max_indices, key=lambda i: abs(lags[i]))
    time_shift = lags[best_idx]
    start_padding_len = max(time_shift, 0)
    pred_slice_start = max(-time_shift, 0)
    pred_slice_end = min(n_label - time_shift, n_pred)
    end_padding_len = max(n_label - n_pred - time_shift, 0)
    aligned_pred = np.concatenate((
        np.full(start_padding_len, np.nan),
        pred_arr[pred_slice_start:pred_slice_end],
        np.full(end_padding_len, np.nan),
    ))

    def objective_func(v_shift):
        return np.nansum((label_arr - (aligned_pred - v_shift)) ** 2)

    if np.any(np.isfinite(label_arr) & np.isfinite(aligned_pred)):
        results = scipy.optimize.minimize_scalar(objective_func, method='Brent')
        vertical_shift = results.x
        aligned_pred -= vertical_shift
    return aligned_pred


def _calculate_image_score(group: pd.DataFrame) -> float:
    unique_fs_values = group['fs'].unique()
    if len(unique_fs_values) != 1:
        raise ParticipantVisibleError('Sampling frequency should be consistent across each ecg')
    sampling_frequency = unique_fs_values[0]
    if sampling_frequency != int(len(group[group['lead'] == 'II']) / 10):
        raise ParticipantVisibleError('The sequence_length should be sampling frequency * 10s')

    sum_signal = 0.0
    sum_noise = 0.0
    for lead in LEADS:
        sub = group[group['lead'] == lead]
        label = sub['value_true'].values
        pred = sub['value_pred'].values

        aligned_pred = align_signals(label, pred, int(sampling_frequency * MAX_TIME_SHIFT))
        p_signal, p_noise = compute_power(label, aligned_pred)
        sum_signal += p_signal
        sum_noise += p_noise
    return compute_snr(sum_signal, sum_noise)


def physionet_metric_score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str = "id") -> float:
    for df in [solution, submission]:
        if row_id_column_name not in df.columns:
            raise ParticipantVisibleError(f"'{row_id_column_name}' column not found in DataFrame.")
        if df['value'].isna().any():
            raise ParticipantVisibleError('NaN exists in solution/submission')
        if not np.isfinite(df['value']).all():
            raise ParticipantVisibleError('Infinity exists in solution/submission')

    submission = submission[[row_id_column_name, 'value']]
    merged_df = pd.merge(solution, submission, on=row_id_column_name, suffixes=('_true', '_pred'))
    merged_df['image_id'] = merged_df[row_id_column_name].str.split('_').str[0]
    merged_df['row_id'] = merged_df[row_id_column_name].str.split('_').str[1].astype('int64')
    merged_df['lead'] = merged_df[row_id_column_name].str.split('_').str[2]
    merged_df.sort_values(by=['image_id', 'row_id', 'lead'], inplace=True)
    image_scores = merged_df.groupby('image_id').apply(_calculate_image_score, include_groups=False)
    return max(float(10 * np.log10(image_scores.mean())), -384)


def _slice_quarter(x: np.ndarray, quarter_idx: int) -> np.ndarray:
    # Take a quarter segment from a full 10s waveform (2.5s windows).
    L = len(x)
    q = L // 4
    a = quarter_idx * q
    b = (quarter_idx + 1) * q
    return x[a:b]


def _resample_1d(x: np.ndarray, out_len: int) -> np.ndarray:
    if len(x) == out_len:
        return x.astype(np.float64, copy=False)
    if out_len <= 1:
        return np.zeros((out_len,), dtype=np.float64)
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=True)
    xq = np.linspace(0.0, 1.0, num=out_len, endpoint=True)
    return np.interp(xq, xp, x.astype(np.float64))


def physionet_metric_score_from_arrays(
    image_scores: list[float],
) -> float:
    if len(image_scores) == 0:
        return float("nan")
    return max(float(10 * np.log10(np.mean(image_scores))), -384)


def physionet_score_one_image(
    fs: int,
    gt_by_lead: Dict[str, np.ndarray],
    pred_by_lead: Dict[str, np.ndarray],
) -> float:
    sum_signal = 0.0
    sum_noise = 0.0
    for lead in LEADS:
        label = gt_by_lead[lead]
        pred = pred_by_lead[lead]
        aligned_pred = align_signals(label, pred, int(fs * MAX_TIME_SHIFT))
        p_signal, p_noise = compute_power(label, aligned_pred)
        sum_signal += p_signal
        sum_noise += p_noise
    return compute_snr(sum_signal, sum_noise)


@dataclass
class PixelToWaveConfig:
    method: str = "sigmoid_norm"  # sigmoid_norm | softmax | argmax
    softmax_beta: float = 4.0
    eps: float = 1.0e-6


def pixel_logits_to_y_argmax(
    pixel_prob: torch.Tensor,  # (B,C,H,W) - probabilities (after sigmoid)
    zero_mv_px: torch.Tensor,  # (C,) - zero mV y-positions for each channel
) -> torch.Tensor:
    """
    Convert pixel probabilities to y-position using argmax.
    
    Args:
        pixel_prob: (B, C, H, W) pixel probabilities (after sigmoid)
        zero_mv_px: (C,) zero mV y-positions for each channel
        
    Returns:
        y_hat: (B, C, W) y-positions in pixel units
    """
    B, C, H, W = pixel_prob.shape
    
    # Upper envelope: argmax from top
    amax = pixel_prob.argmax(dim=2)  # (B, C, W)
    
    # Lower envelope: argmax from bottom (flip, argmax, convert back)
    amin = H - 1 - pixel_prob.flip(dims=[2]).argmax(dim=2)  # (B, C, W)
    
    # Use upper envelope when above zero_mv, lower when below
    # This handles cases where signal crosses the baseline
    zero_mv = zero_mv_px.view(1, -1, 1).to(device=amax.device, dtype=amax.dtype)  # (1, C, 1)
    mask = amax >= zero_mv
    y_hat = torch.where(mask, amax.float(), amin.float())
    
    # Handle missing signal (no strong activation in column)
    # If max probability in column is very low, use zero_mv as fallback
    max_prob_per_col = pixel_prob.max(dim=2).values  # (B, C, W)
    missing_mask = max_prob_per_col < 0.1
    y_hat = torch.where(missing_mask, zero_mv.expand_as(y_hat), y_hat)
    
    return y_hat


def pixel_logits_to_y(
    pixel_logit: torch.Tensor,  # (B,C,H,W)
    cfg: PixelToWaveConfig,
    zero_mv_px: Optional[torch.Tensor] = None,  # Required for argmax method
) -> torch.Tensor:
    """
    Convert per-pixel logits to expected y-position (in pixel units) for each column.
    Returns y_hat: (B,C,W)
    """
    B, C, H, W = pixel_logit.shape
    y = torch.arange(H, device=pixel_logit.device, dtype=pixel_logit.dtype).view(1, 1, H, 1)

    if cfg.method == "sigmoid_norm":
        w = torch.sigmoid(pixel_logit)
        denom = w.sum(dim=2, keepdim=True).clamp_min(cfg.eps)
        p = w / denom
        y_hat = (p * y).sum(dim=2)  # (B,C,W)
    elif cfg.method == "softmax":
        p = torch.softmax(cfg.softmax_beta * pixel_logit, dim=2)
        y_hat = (p * y).sum(dim=2)  # (B,C,W)
    elif cfg.method == "argmax":
        if zero_mv_px is None:
            raise ValueError("zero_mv_px is required for argmax method")
        pixel_prob = torch.sigmoid(pixel_logit)
        y_hat = pixel_logits_to_y_argmax(pixel_prob, zero_mv_px)
    else:
        raise ValueError(f"Unknown pixel_to_wave.method={cfg.method}")

    return y_hat


def y_to_mv(
    y_hat: torch.Tensor,  # (B,4,W)
    zero_mv_px: torch.Tensor,  # (4,) float
    mv_to_pixel: float,
) -> torch.Tensor:
    """
    Convert y pixel positions to mV using (zero_mv - y) / mv_to_pixel.
    """
    z = zero_mv_px.to(device=y_hat.device, dtype=y_hat.dtype).view(1, -1, 1)  # (1,4,1)
    mv_hat = (z - y_hat) / float(mv_to_pixel)
    return mv_hat


def waveform_smoothness_loss(wave: torch.Tensor) -> torch.Tensor:
    """
    Simple smoothness prior: mean absolute first-difference along time axis.
    wave: (B,4,L)
    """
    return (wave[..., 1:] - wave[..., :-1]).abs().mean()


class EMA:
    """
    Exponential Moving Average of model parameters.
    
    Maintains shadow copies of model parameters that are updated as:
        shadow = decay * shadow + (1 - decay) * param
    
    This typically provides more stable weights for inference.
    """
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # Initialize shadow parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """Update shadow parameters after optimizer step."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)
    
    def apply_shadow(self):
        """Replace model parameters with shadow (for inference)."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])
    
    def restore(self):
        """Restore original parameters (after inference with shadow)."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}
    
    def state_dict(self):
        """Return EMA state for checkpointing."""
        return {
            'decay': self.decay,
            'shadow': {k: v.cpu() for k, v in self.shadow.items()},
        }
    
    def load_state_dict(self, state_dict):
        """Load EMA state from checkpoint."""
        self.decay = state_dict['decay']
        device = next(self.model.parameters()).device
        for name, tensor in state_dict['shadow'].items():
            if name in self.shadow:
                self.shadow[name] = tensor.to(device)


def compute_snr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute differentiable SNR loss (negative SNR in dB).
    
    Minimizing this loss maximizes the SNR.
    
    Args:
        pred: (B, C, L) predicted waveform in mV
        target: (B, C, L) ground truth waveform in mV
        eps: small constant for numerical stability
        
    Returns:
        Scalar tensor: negative mean SNR in dB (to be minimized)
    """
    signal = target ** 2
    noise = (pred - target) ** 2
    snr = signal / (noise + eps)
    snr_db = 10 * torch.log10(snr + eps)
    snr_loss = -snr_db.mean()
    return snr_loss


def compute_js_divergence_loss(
    pixel_logit: torch.Tensor,
    pixel_target: torch.Tensor,
    pixel_valid: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Compute Jensen-Shannon divergence loss between predicted and target pixel distributions.
    
    Args:
        pixel_logit: (B, 4, H, W) predicted pixel logits
        pixel_target: (B, 4, H, W) target pixel probabilities
        pixel_valid: (B, 4, W) optional validity mask for columns
        eps: numerical stability constant
        
    Returns:
        Scalar tensor: mean JS divergence loss
    """
    # Convert logits to probabilities via sigmoid then normalize
    p = torch.sigmoid(pixel_logit)
    p = p / (p.sum(dim=2, keepdim=True) + eps)
    
    # Normalize target
    q = pixel_target / (pixel_target.sum(dim=2, keepdim=True) + eps)
    
    # JS divergence
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p + eps) - torch.log(m + eps))).sum(dim=2)  # (B, 4, W)
    kl_qm = (q * (torch.log(q + eps) - torch.log(m + eps))).sum(dim=2)  # (B, 4, W)
    js = 0.5 * (kl_pm + kl_qm)  # (B, 4, W)
    
    # Apply validity mask if provided
    if pixel_valid is not None:
        js = js * pixel_valid
        num_valid = pixel_valid.sum() + eps
        js_loss = js.sum() / num_valid
    else:
        js_loss = js.mean()
    
    return js_loss

class Stage2Trainer:
    def __init__(
        self,
        model: nn.Module,
        config: Dict,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.device = device
        self.config = config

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

        # Pixel regularizer parameters
        self.pixel_weight = float(config.get("pixel_weight", 0.0))
        self.pixel_pos_weight = float(config.get("pixel_pos_weight", 10.0))
        
        # Label smoothing for pixel BCE (reduces overfitting)
        self.label_smoothing = float(config.get("label_smoothing", 0.0))
        
        # JS divergence regularization
        self.js_weight = float(config.get("js_weight", 0.0))

        self.max_grad_norm = float(config.get("max_grad_norm", 1.0))

        # EMA (Exponential Moving Average) for stable inference
        self.use_ema = bool(config.get("use_ema", False))
        self.ema_decay = float(config.get("ema_decay", 0.999))
        self.ema: Optional[EMA] = None
        if self.use_ema:
            self.ema = EMA(self.model, decay=self.ema_decay)

        self.best_loss = float("inf")
        self.best_epoch = 0

    def _predict_waveform(self, image_u8: torch.Tensor, target_len: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        image_u8: (B,3,H,W) uint8
        Returns:
          mv_hat: (B,4,target_len)
          aux: dict with debug tensors
        """
        batch = {"image": image_u8}
        out = self.model(batch)
        pixel_logit = out["pixel_logit"]  # (B,4,H,W)
        _, _, H, W = pixel_logit.shape

        y_hat = pixel_logits_to_y(pixel_logit, self.p2w_cfg, zero_mv_px=self.zero_mv_px)  # (B,4,W)
        t0 = max(0, min(W, self.t0))
        t1 = max(0, min(W, self.t1))
        if t1 <= t0:
            raise ValueError(f"Invalid timespan after clamp: t0={t0}, t1={t1}, W={W}")

        y_hat = y_hat[..., t0:t1]  # (B,4,Wt)
        mv_hat = y_to_mv(y_hat, self.zero_mv_px, self.mv_to_pixel)  # (B,4,Wt) in mV

        # Interpolate to target_len
        # `linear` expects 3D input (N,C,L). Here mv_hat is (B,4,Wt) -> ok.
        mv_hat = F.interpolate(mv_hat, size=target_len, mode="linear", align_corners=False)

        aux = {
            "pixel_logit": pixel_logit,
            "y_hat": y_hat,
        }
        return mv_hat, aux

    def _loss(
        self,
        mv_hat: torch.Tensor,
        mv_true: torch.Tensor,
        pixel_logit: Optional[torch.Tensor] = None,
        pixel_target: Optional[torch.Tensor] = None,
        pixel_valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        losses = {}
        
        # Waveform regression loss (can be disabled with loss_type='none')
        if self.loss_type == "l1":
            reg = (mv_hat - mv_true).abs().mean()
            losses["reg_loss"] = reg
            total = reg
        elif self.loss_type == "mse":
            reg = F.mse_loss(mv_hat, mv_true)
            losses["reg_loss"] = reg
            total = reg
        elif self.loss_type == "none":
            # No waveform regression loss - use only pixel loss
            total = torch.tensor(0.0, device=mv_hat.device, requires_grad=True)
        else:
            raise ValueError(f"Unknown loss_type={self.loss_type}")


        if self.smoothness_weight > 0:
            smooth = waveform_smoothness_loss(mv_hat)
            total = total + self.smoothness_weight * smooth
            losses["smoothness_loss"] = smooth

        # Pixel regularizer loss (BCE on pseudo pixel targets)
        if self.pixel_weight > 0 and pixel_logit is not None and pixel_target is not None:
            # pixel_logit: (B, 4, H, W)
            # pixel_target: (B, 4, H, W)
            # pixel_valid: (B, 4, W) or None - indicates valid columns
            
            # Apply label smoothing if configured (reduces overfitting)
            target_for_loss = pixel_target
            if self.label_smoothing > 0:
                target_for_loss = pixel_target * (1 - self.label_smoothing) + self.label_smoothing * 0.5
            
            pos_weight = torch.tensor([self.pixel_pos_weight], device=pixel_logit.device)
            
            if pixel_valid is not None:
                # Expand pixel_valid to (B, 4, 1, W) for broadcasting
                valid_mask = pixel_valid.unsqueeze(2)  # (B, 4, 1, W)
                
                # Compute BCE per-pixel, then mask
                pixel_bce_all = F.binary_cross_entropy_with_logits(
                    pixel_logit,
                    target_for_loss,
                    pos_weight=pos_weight,
                    reduction='none'
                )  # (B, 4, H, W)
                
                # Apply column-wise validity mask
                pixel_bce_masked = pixel_bce_all * valid_mask  # broadcast over H
                
                # Average over valid elements
                num_valid = valid_mask.sum() * pixel_logit.shape[2]  # valid columns * H
                if num_valid > 0:
                    pixel_loss = pixel_bce_masked.sum() / num_valid
                else:
                    pixel_loss = pixel_bce_all.mean()  # fallback
            else:
                # No validity mask, compute BCE on all pixels
                pixel_loss = F.binary_cross_entropy_with_logits(
                    pixel_logit,
                    target_for_loss,
                    pos_weight=pos_weight,
                )
            
            total = total + self.pixel_weight * pixel_loss
            losses["pixel_loss"] = pixel_loss

        # JS divergence regularization
        if self.js_weight > 0 and pixel_logit is not None and pixel_target is not None:
            js_loss = compute_js_divergence_loss(
                pixel_logit, pixel_target, pixel_valid
            )
            total = total + self.js_weight * js_loss
            losses["js_loss"] = js_loss

        losses["total_loss"] = total
        return losses

    def train_step(self, batch: Dict) -> Dict[str, float]:
        self.model.train()

        image = batch["image"].to(self.device, non_blocking=True)
        waveform = batch["waveform"].to(self.device, non_blocking=True)  # (B,4,L)
        target_len = waveform.shape[-1]
        
        # Get pixel targets if present in batch (for pixel regularizer)
        pixel_target = batch.get("pixel_target")
        pixel_valid = batch.get("pixel_valid")
        if pixel_target is not None:
            pixel_target = pixel_target.to(self.device, non_blocking=True)
        if pixel_valid is not None:
            pixel_valid = pixel_valid.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=self.use_amp):
            mv_hat, aux = self._predict_waveform(image, target_len)
            
            # Get pixel_logit for pixel loss (if enabled)
            pixel_logit = aux.get("pixel_logit") if self.pixel_weight > 0 else None
            
            losses_t = self._loss(
                mv_hat,
                waveform,
                pixel_logit=pixel_logit,
                pixel_target=pixel_target,
                pixel_valid=pixel_valid,
            )
            loss = losses_t["total_loss"]

        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        # Update EMA after optimizer step
        if self.ema is not None:
            self.ema.update()

        return {k: float(v.detach().cpu().item()) for k, v in losses_t.items()}

    @torch.no_grad()
    def validate(self, val_loader, data_dir: Optional[str] = None) -> Dict[str, float]:
        """
        Validation loop that computes only SNR (PhysioNet competition metric).
        
        Pixel loss is NOT computed during validation - only SNR is used for
        best model selection as this is the actual competition metric.
        """
        self.model.eval()
        
        # Use EMA weights for validation if available
        if self.ema is not None:
            self.ema.apply_shadow()
        
        n = 0
        metric_scores: list[float] = []
        metric_seen_ids: set[str] = set()

        if data_dir is None:
            print("[warn] data_dir is None; cannot compute SNR metric.")
            if self.ema is not None:
                self.ema.restore()
            return {}
        
        if not _HAS_SCIPY:
            print("[warn] scipy is not available; cannot compute SNR metric.")
            if self.ema is not None:
                self.ema.restore()
            return {}

        metric_max_images = self.config.get("metric_max_images", None)

        for batch in val_loader:
            image = batch["image"].to(self.device, non_blocking=True)
            waveform = batch["waveform"].to(self.device, non_blocking=True)
            target_len = waveform.shape[-1]

            with autocast(enabled=self.use_amp):
                mv_hat, aux = self._predict_waveform(image, target_len)

            n += 1

            # Convert predicted 4-strip waveform into 12-lead signals and compare vs sliced GT.
            mv_hat_np = mv_hat.detach().float().cpu().numpy()  # (B,4,Lpred)
            image_ids = batch["image_id"]
            fs_list = batch.get("fs", None)

            for i in range(len(image_ids)):
                image_id = str(image_ids[i])
                if image_id in metric_seen_ids:
                    continue
                if metric_max_images is not None and len(metric_seen_ids) >= int(metric_max_images):
                    break

                fs = int(fs_list[i]) if fs_list is not None else max(int(batch.get("orig_sig_len", [target_len])[i] // 10), 1)
                metric_seen_ids.add(image_id)

                # Load per-lead ground truth (full-length) and slice to layout
                csv_path = Path(data_dir) / "train" / image_id / f"{image_id}.csv"
                df = pd.read_csv(csv_path)
                df = df.fillna(0)
                gt_full = {lead: df[lead].to_numpy(dtype=np.float64) for lead in LEADS}

                # Slice quarters for non-II, full for II
                gt = {
                    "I": _slice_quarter(gt_full["I"], 0),
                    "aVR": _slice_quarter(gt_full["aVR"], 1),
                    "V1": _slice_quarter(gt_full["V1"], 2),
                    "V4": _slice_quarter(gt_full["V4"], 3),
                    "III": _slice_quarter(gt_full["III"], 0),
                    "aVF": _slice_quarter(gt_full["aVF"], 1),
                    "V3": _slice_quarter(gt_full["V3"], 2),
                    "V6": _slice_quarter(gt_full["V6"], 3),
                    "aVL": _slice_quarter(gt_full["aVL"], 1),
                    "V2": _slice_quarter(gt_full["V2"], 2),
                    "V5": _slice_quarter(gt_full["V5"], 3),
                    "II": gt_full["II"],  # 10s
                }

                # Predicted strips (assume layout-compatible ordering like demo notebook)
                pred_strip0 = mv_hat_np[i, 0]
                pred_strip1 = mv_hat_np[i, 1]
                pred_strip2 = mv_hat_np[i, 2]
                pred_rhythm = mv_hat_np[i, 3]

                # Split predicted strips into quarters (2.5s windows)
                q0 = len(pred_strip0) // 4
                q1 = len(pred_strip1) // 4
                q2 = len(pred_strip2) // 4
                pred = {
                    "I": pred_strip0[0 * q0:1 * q0],
                    "aVR": pred_strip0[1 * q0:2 * q0],
                    "V1": pred_strip0[2 * q0:3 * q0],
                    "V4": pred_strip0[3 * q0:4 * q0],
                    "III": pred_strip2[0 * q2:1 * q2],
                    "aVF": pred_strip2[1 * q2:2 * q2],
                    "V3": pred_strip2[2 * q2:3 * q2],
                    "V6": pred_strip2[3 * q2:4 * q2],
                    "aVL": pred_strip1[1 * q1:2 * q1],
                    "V2": pred_strip1[2 * q1:3 * q1],
                    "V5": pred_strip1[3 * q1:4 * q1],
                    "II": pred_rhythm,
                }

                # Resample preds to match GT lengths before scoring (alignment still applied in metric).
                pred_rs = {lead: _resample_1d(pred[lead], len(gt[lead])) for lead in LEADS}
                metric_scores.append(physionet_score_one_image(fs, gt, pred_rs))

        # Restore original weights if EMA was used
        if self.ema is not None:
            self.ema.restore()
        
        if n == 0 or len(metric_scores) == 0:
            return {}
        
        out = {"snr": physionet_metric_score_from_arrays(metric_scores)}
        return out

    def train_epoch(self, train_loader, epoch: int) -> Dict[str, float]:
        epoch_losses = defaultdict(list)
        for batch_idx, batch in enumerate(train_loader):
            losses = self.train_step(batch)
            for k, v in losses.items():
                epoch_losses[k].append(v)

            if batch_idx % int(self.config.get("log_interval", 10)) == 0:
                log_str = (
                    f"Epoch {epoch} [{batch_idx}/{len(train_loader)}] "
                    f"loss={losses.get('total_loss', 0):.4f} reg={losses.get('reg_loss', 0):.4f}"
                )
                if "pixel_loss" in losses:
                    log_str += f" pixel={losses.get('pixel_loss', 0):.4f}"
                print(log_str)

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

    def save_checkpoint(self, epoch: int, save_dir: Path, is_best: bool = False):
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt = {
            "epoch": epoch,
            "state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": self.config,
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
        }
        # Save EMA state if enabled
        if self.ema is not None:
            ckpt["ema_state_dict"] = self.ema.state_dict()
            # Save EMA shadow weights directly as model state_dict format for easy inference loading
            ckpt["ema_model_state_dict"] = {k: v.clone() for k, v in self.ema.shadow.items()}
        
        torch.save(ckpt, save_dir / "checkpoint_latest.pth")
        if is_best:
            torch.save(ckpt, save_dir / "checkpoint_best.pth")
        if epoch % int(self.config.get("save_interval", 10)) == 0:
            torch.save(ckpt, save_dir / f"checkpoint_epoch_{epoch}.pth")

    def load_checkpoint(self, checkpoint_path: str) -> int:
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.best_loss = float(ckpt.get("best_loss", float("inf")))
        self.best_epoch = int(ckpt.get("best_epoch", 0))
        
        # Load EMA state if present and EMA is enabled
        if self.ema is not None and "ema_state_dict" in ckpt:
            self.ema.load_state_dict(ckpt["ema_state_dict"])
        
        return int(ckpt["epoch"])

    @staticmethod
    def append_metrics_jsonl(metrics_path: Path, record: Dict):
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")


