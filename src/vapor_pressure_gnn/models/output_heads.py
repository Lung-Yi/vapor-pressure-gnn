"""Output prediction heads for vapor pressure model."""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class WagnerParameterHead(nn.Module):
    """Prediction head for Wagner equation parameters (A, B, C, D).

    Args:
        input_dim: Dimension of input features (from encoder)
        hidden_dim: Hidden layer dimension
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 4)  # Output 4 parameters: A, B, C, D
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Predict Wagner parameters.

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            Tuple of (A, B, C, D), each with shape [batch_size]
        """
        params = self.mlp(x)  # [batch_size, 4]

        A = params[:, 0]  # [batch_size]
        B = params[:, 1]  # [batch_size]
        C = params[:, 2]  # [batch_size]
        D = params[:, 3]  # [batch_size]

        return A, B, C, D


class CriticalTemperatureHead(nn.Module):
    """Prediction head for critical temperature.

    Uses Softplus activation to ensure positive predictions,
    with a minimum temperature offset.

    Args:
        input_dim: Dimension of input features (from encoder)
        hidden_dim: Hidden layer dimension
        tc_min: Minimum critical temperature in Kelvin
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        tc_min: float = 100.0
    ):
        super().__init__()

        self.tc_min = tc_min

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        """Predict critical temperature.

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            critical_temp: Critical temperature [batch_size], guaranteed positive
        """
        raw = self.mlp(x).squeeze(-1)  # [batch_size]

        # Apply Softplus to ensure positivity, then add minimum temperature
        # Softplus(x) = log(1 + exp(x)) is a smooth approximation of ReLU
        critical_temp = F.softplus(raw) + self.tc_min

        return critical_temp

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(tc_min={self.tc_min})"


class CriticalPressureHead(nn.Module):
    """Prediction head for ln(critical pressure).

    Args:
        input_dim: Dimension of input features (from encoder)
        hidden_dim: Hidden layer dimension
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        """Predict ln(critical pressure).

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            ln_pc: ln(critical pressure) [batch_size]
        """
        return self.mlp(x).squeeze(-1)  # [batch_size]
