"""Differentiable Wagner equation for vapor pressure calculation."""

import torch
import torch.nn as nn
from torch import Tensor


class WagnerEquation(nn.Module):
    """Differentiable Wagner equation for vapor pressure prediction.

    The Wagner equation relates vapor pressure to temperature using four
    parameters (A, B, C, D) and the critical temperature (Tc):

        ln(P/Pc) = (Tc/T) * [A*τ + B*τ^1.5 + C*τ^3 + D*τ^6]

    where τ = 1 - T/Tc is the reduced temperature.

    This implementation assumes Pc (critical pressure) is absorbed into
    the vapor pressure target values, so the equation computes ln(P) directly.

    Args:
        eps: Small constant for numerical stability (prevents division by zero)

    Note:
        - Gradients flow through this module for end-to-end training
        - Handles batch computation efficiently
        - Includes numerical safeguards for edge cases (T near Tc)
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        temperature: Tensor,
        critical_temp: Tensor,
        critical_pressure: Tensor,
        A: Tensor,
        B: Tensor,
        C: Tensor,
        D: Tensor,
    ) -> Tensor:
        """Compute ln(vapor pressure) using Wagner equation.

        Wagner equation: ln(P/Pc) = (Tc/T) * [A*τ + B*τ^1.5 + C*τ^3 + D*τ^6]
        Therefore: ln(P) = ln(Pc) + (Tc/T) * [A*τ + B*τ^1.5 + C*τ^3 + D*τ^6]

        Args:
            temperature: Temperature values [B] or [B, T] in Kelvin
            critical_temp: Critical temperature [B] in Kelvin
            critical_pressure: ln(critical pressure) [B]
            A: Wagner parameter A [B]
            B: Wagner parameter B [B]
            C: Wagner parameter C [B]
            D: Wagner parameter D [B]

        Returns:
            ln_P: Natural logarithm of vapor pressure [B] or [B, T]

        Shape:
            - If temperature is [B], returns [B]
            - If temperature is [B, T], returns [B, T]
        """
        # Ensure critical temperature is positive (numerical stability)
        critical_temp = critical_temp + self.eps

        # Handle both single and multiple temperatures
        # If temperature is [B], unsqueeze to [B, 1]
        # If temperature is [B, T], keep as is
        if temperature.dim() == 1:
            temp = temperature.unsqueeze(-1)  # [B, 1]
            squeeze_output = True
        else:
            temp = temperature  # [B, T]
            squeeze_output = False

        # Compute reduced temperature: τ = 1 - T/Tc
        # Expand critical_temp to match temperature dimensions
        Tc = critical_temp.unsqueeze(-1)  # [B, 1]
        tau = 1.0 - temp / Tc  # [B, T]

        # Clamp tau to avoid issues when T >= Tc
        # In reality, vapor pressure equation is only valid for T < Tc
        tau = torch.clamp(tau, min=self.eps, max=1.0)

        # Compute Wagner equation terms
        # All parameters need to be expanded to [B, 1] for broadcasting
        A_exp = A.unsqueeze(-1)  # [B, 1]
        B_exp = B.unsqueeze(-1)  # [B, 1]
        C_exp = C.unsqueeze(-1)  # [B, 1]
        D_exp = D.unsqueeze(-1)  # [B, 1]

        term1 = A_exp * tau  # [B, T]
        term2 = B_exp * torch.pow(tau, 1.5)  # [B, T]
        term3 = C_exp * torch.pow(tau, 3.0)  # [B, T]
        term4 = D_exp * torch.pow(tau, 6.0)  # [B, T]

        # Sum all terms
        sum_terms = term1 + term2 + term3 + term4  # [B, T]

        # Multiply by (Tc/T) to get ln(P/Pc)
        ln_P_over_Pc = (Tc / temp) * sum_terms  # [B, T]

        # Add ln(Pc) to get ln(P)
        # ln(P) = ln(Pc) + ln(P/Pc)
        ln_Pc = critical_pressure.unsqueeze(-1)  # [B, 1]
        ln_P = ln_Pc + ln_P_over_Pc  # [B, T]

        # Squeeze back to [B] if input was [B]
        if squeeze_output:
            ln_P = ln_P.squeeze(-1)  # [B]

        return ln_P

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(eps={self.eps})"
