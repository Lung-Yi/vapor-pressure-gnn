"""Evaluation metrics for vapor pressure prediction."""

from typing import Dict, Optional
import torch
from torch import Tensor
import numpy as np


def compute_metrics(
    pred: Tensor,
    true: Tensor,
    mask: Optional[Tensor] = None,
    prefix: str = ""
) -> Dict[str, float]:
    """Compute regression metrics (MSE, MAE, R²).

    Args:
        pred: Predictions [N]
        true: True values [N]
        mask: Optional boolean mask for valid samples [N]
        prefix: Prefix for metric names (e.g., "tc_" or "vp_")

    Returns:
        Dictionary of metrics
    """
    # Apply mask if provided
    if mask is not None:
        pred = pred[mask]
        true = true[mask]

    if len(pred) == 0:
        return {
            f"{prefix}mse": float('nan'),
            f"{prefix}rmse": float('nan'),
            f"{prefix}mae": float('nan'),
            f"{prefix}r2": float('nan'),
            f"{prefix}n": 0,
        }

    # Convert to numpy for computation
    pred_np = pred.detach().cpu().numpy()
    true_np = true.detach().cpu().numpy()

    # Mean Squared Error
    mse = float(np.mean((pred_np - true_np) ** 2))

    # Root Mean Squared Error
    rmse = float(np.sqrt(mse))

    # Mean Absolute Error
    mae = float(np.mean(np.abs(pred_np - true_np)))

    # R² score
    ss_res = np.sum((true_np - pred_np) ** 2)
    ss_tot = np.sum((true_np - np.mean(true_np)) ** 2)

    if ss_tot == 0:
        r2 = float('nan')
    else:
        r2 = float(1 - ss_res / ss_tot)

    return {
        f"{prefix}mse": mse,
        f"{prefix}rmse": rmse,
        f"{prefix}mae": mae,
        f"{prefix}r2": r2,
        f"{prefix}n": len(pred),
    }


def compute_task_metrics(
    pred_tc: Tensor,
    true_tc: Tensor,
    pred_pc: Tensor,
    true_pc: Tensor,
    pred_vp: Tensor,
    true_vp: Tensor,
    has_tc: Tensor,
    has_pc: Tensor,
) -> Dict[str, float]:
    """Compute metrics for all three tasks.

    Args:
        pred_tc: Predicted critical temperature [batch_size]
        true_tc: True critical temperature [batch_size]
        pred_pc: Predicted critical pressure [batch_size]
        true_pc: True critical pressure [batch_size]
        pred_vp: Predicted vapor pressure [batch_size]
        true_vp: True vapor pressure [batch_size]
        has_tc: Boolean mask for valid Tc [batch_size]
        has_pc: Boolean mask for valid Pc [batch_size]

    Returns:
        Dictionary of metrics for all three tasks
    """
    metrics = {}

    # Critical temperature metrics (with masking)
    tc_metrics = compute_metrics(pred_tc, true_tc, mask=has_tc, prefix="tc_")
    metrics.update(tc_metrics)

    # Critical pressure metrics (with masking)
    pc_metrics = compute_metrics(pred_pc, true_pc, mask=has_pc, prefix="pc_")
    metrics.update(pc_metrics)

    # Vapor pressure metrics (all samples)
    vp_metrics = compute_metrics(pred_vp, true_vp, mask=None, prefix="vp_")
    metrics.update(vp_metrics)

    return metrics


class MetricsTracker:
    """Track metrics across batches and epochs.

    Example:
        >>> tracker = MetricsTracker()
        >>> for batch in dataloader:
        >>>     outputs = model(batch)
        >>>     tracker.update(outputs['pred'], batch['target'])
        >>> epoch_metrics = tracker.compute()
        >>> tracker.reset()
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all accumulators."""
        self.pred_tc_list = []
        self.true_tc_list = []
        self.pred_pc_list = []
        self.true_pc_list = []
        self.pred_vp_list = []
        self.true_vp_list = []
        self.has_tc_list = []
        self.has_pc_list = []

    def update(
        self,
        pred_tc: Tensor,
        true_tc: Tensor,
        pred_pc: Tensor,
        true_pc: Tensor,
        pred_vp: Tensor,
        true_vp: Tensor,
        has_tc: Tensor,
        has_pc: Tensor,
    ):
        """Update with batch predictions.

        Args:
            pred_tc: Predicted critical temperature
            true_tc: True critical temperature
            pred_pc: Predicted critical pressure
            true_pc: True critical pressure
            pred_vp: Predicted vapor pressure
            true_vp: True vapor pressure
            has_tc: Boolean mask for valid Tc
            has_pc: Boolean mask for valid Pc
        """
        self.pred_tc_list.append(pred_tc.detach().cpu())
        self.true_tc_list.append(true_tc.detach().cpu())
        self.pred_pc_list.append(pred_pc.detach().cpu())
        self.true_pc_list.append(true_pc.detach().cpu())
        self.pred_vp_list.append(pred_vp.detach().cpu())
        self.true_vp_list.append(true_vp.detach().cpu())
        self.has_tc_list.append(has_tc.detach().cpu())
        self.has_pc_list.append(has_pc.detach().cpu())

    def compute(self) -> Dict[str, float]:
        """Compute metrics across all accumulated batches.

        Returns:
            Dictionary of metrics
        """
        if len(self.pred_tc_list) == 0:
            return {}

        # Concatenate all batches
        pred_tc = torch.cat(self.pred_tc_list)
        true_tc = torch.cat(self.true_tc_list)
        pred_pc = torch.cat(self.pred_pc_list)
        true_pc = torch.cat(self.true_pc_list)
        pred_vp = torch.cat(self.pred_vp_list)
        true_vp = torch.cat(self.true_vp_list)
        has_tc = torch.cat(self.has_tc_list)
        has_pc = torch.cat(self.has_pc_list)

        # Compute metrics
        metrics = compute_task_metrics(
            pred_tc, true_tc,
            pred_pc, true_pc,
            pred_vp, true_vp,
            has_tc, has_pc
        )

        return metrics
