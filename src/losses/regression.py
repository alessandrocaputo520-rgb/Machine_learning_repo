"""Pixel-wise regression losses on the normalized ab channels (Section 3.2.1).

Both losses share the interface used by every loss of the project::

    loss(prediction, target_ab, l_norm=None) -> scalar tensor

where ``prediction`` and ``target_ab`` are ``(B, 2, H, W)`` tensors in ``[-1, 1]``
(``l_norm`` is accepted for interface uniformity and ignored).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _check_shapes(prediction: torch.Tensor, target_ab: torch.Tensor) -> None:
    if prediction.shape != target_ab.shape or prediction.ndim != 4 or prediction.shape[1] != 2:
        raise ValueError(
            "Expected prediction and target of identical shape (B, 2, H, W), got "
            f"{tuple(prediction.shape)} and {tuple(target_ab.shape)}."
        )


class L2Loss(nn.Module):
    r"""Mean squared error in the normalized ab space.

    .. math:: \mathcal{L}_{L_2} = \frac{1}{2HW} \sum_{h,w}
              \| (\hat a, \hat b)_{h,w} - (a, b)_{h,w} \|_2^2

    averaged over the batch, i.e. ``F.mse_loss`` (mean over B, 2, H, W).
    """

    head_type = "regression"

    def forward(
        self,
        prediction: torch.Tensor,
        target_ab: torch.Tensor,
        l_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _check_shapes(prediction, target_ab)
        return F.mse_loss(prediction.float(), target_ab.float())


class SmoothL1Loss(nn.Module):
    """Smooth L1 (Huber) loss in the normalized ab space (``nn.SmoothL1Loss``).

    Args:
        beta: Threshold between the quadratic and the linear regime. With ab
            normalized in ``[-1, 1]`` typical errors are well below the PyTorch
            default ``beta = 1`` (that would make the loss almost identical to a
            rescaled L2), so the project default is ``0.1`` (~12.8 Lab units).
    """

    head_type = "regression"

    def __init__(self, beta: float = 0.1) -> None:
        super().__init__()
        if beta <= 0:
            raise ValueError(f"beta must be > 0, got {beta}.")
        self.beta = beta

    def forward(
        self,
        prediction: torch.Tensor,
        target_ab: torch.Tensor,
        l_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _check_shapes(prediction, target_ab)
        return F.smooth_l1_loss(prediction.float(), target_ab.float(), beta=self.beta)
