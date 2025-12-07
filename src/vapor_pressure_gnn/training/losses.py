"""Loss functions for multi-task vapor pressure prediction."""

from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MultiTaskLoss(nn.Module):
    """Combined loss function for critical temperature, critical pressure, and vapor pressure prediction.

    This loss handles:
    1. Critical temperature prediction (with masking for missing labels)
    2. Critical pressure prediction (with masking for missing labels)
    3. Vapor pressure prediction (always available)

    Args:
        weight_tc: Weight for critical temperature loss
        weight_pc: Weight for critical pressure loss
        weight_vp: Weight for vapor pressure loss
        reduction: Reduction method ('mean', 'sum', 'none')
    """

    def __init__(
        self,
        weight_tc: float = 1.0,
        weight_pc: float = 1.0,
        weight_vp: float = 1.0,
        reduction: str = 'mean',
    ):
        super().__init__()

        self.weight_tc = weight_tc
        self.weight_pc = weight_pc
        self.weight_vp = weight_vp
        self.reduction = reduction

    def forward(
        self,
        pred_tc: Tensor,
        true_tc: Tensor,
        pred_pc: Tensor,
        true_pc: Tensor,
        pred_vp: Tensor,
        true_vp: Tensor,
        has_tc: Tensor,
        has_pc: Tensor,
    ) -> Dict[str, Tensor]:
        """Compute multi-task loss.

        Args:
            pred_tc: Predicted critical temperature [batch_size]
            true_tc: True critical temperature [batch_size]
            pred_pc: Predicted critical pressure (ln scale) [batch_size]
            true_pc: True critical pressure (ln scale) [batch_size]
            pred_vp: Predicted vapor pressure (ln scale) [batch_size]
            true_vp: True vapor pressure (ln scale) [batch_size]
            has_tc: Boolean mask for valid critical temperature [batch_size]
            has_pc: Boolean mask for valid critical pressure [batch_size]

        Returns:
            Dictionary containing:
                - total: Combined weighted loss
                - tc: Critical temperature loss (only on valid samples)
                - pc: Critical pressure loss (only on valid samples)
                - vp: Vapor pressure loss
                - n_tc: Number of samples with valid Tc
                - n_pc: Number of samples with valid Pc
        """
        # Critical temperature loss (masked for missing labels)
        if has_tc.any():
            # Only compute loss on samples with valid critical temperature
            tc_errors = (pred_tc[has_tc] - true_tc[has_tc]) ** 2

            if self.reduction == 'mean':
                loss_tc = tc_errors.mean()
            elif self.reduction == 'sum':
                loss_tc = tc_errors.sum()
            else:
                loss_tc = tc_errors

            n_tc = has_tc.sum().item()
        else:
            # No valid critical temperature labels in this batch
            loss_tc = torch.tensor(0.0, device=pred_tc.device)
            n_tc = 0

        # Critical pressure loss (masked for missing labels)
        if has_pc.any():
            # Only compute loss on samples with valid critical pressure
            pc_errors = (pred_pc[has_pc] - true_pc[has_pc]) ** 2

            if self.reduction == 'mean':
                loss_pc = pc_errors.mean()
            elif self.reduction == 'sum':
                loss_pc = pc_errors.sum()
            else:
                loss_pc = pc_errors

            n_pc = has_pc.sum().item()
        else:
            # No valid critical pressure labels in this batch
            loss_pc = torch.tensor(0.0, device=pred_pc.device)
            n_pc = 0

        # Vapor pressure loss (always computed)
        loss_vp = F.mse_loss(pred_vp, true_vp, reduction=self.reduction)

        # Combined weighted loss
        total_loss = self.weight_tc * loss_tc + self.weight_pc * loss_pc + self.weight_vp * loss_vp

        return {
            'total': total_loss,
            'tc': loss_tc,
            'pc': loss_pc,
            'vp': loss_vp,
            'n_tc': n_tc,
            'n_pc': n_pc,
        }

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"{self.__class__.__name__}("
            f"weight_tc={self.weight_tc}, "
            f"weight_pc={self.weight_pc}, "
            f"weight_vp={self.weight_vp})"
        )


class WeightedMSELoss(nn.Module):
    """Weighted MSE loss with optional masking.

    Args:
        weight: Weight for the loss
        reduction: Reduction method ('mean', 'sum', 'none')
    """

    def __init__(self, weight: float = 1.0, reduction: str = 'mean'):
        super().__init__()
        self.weight = weight
        self.reduction = reduction

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None
    ) -> Tensor:
        """Compute weighted MSE loss.

        Args:
            pred: Predictions
            target: Targets
            mask: Optional boolean mask for valid samples

        Returns:
            Weighted MSE loss
        """
        errors = (pred - target) ** 2

        if mask is not None:
            errors = errors[mask]

        if self.reduction == 'mean':
            loss = errors.mean()
        elif self.reduction == 'sum':
            loss = errors.sum()
        else:
            loss = errors

        return self.weight * loss
