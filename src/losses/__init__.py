"""Loss functions for regression, quantized classification, and perceptual features.

All losses share the interface ``loss(prediction, target_ab, l_norm=None)`` and
expose a ``head_type`` attribute (``"regression"`` or ``"classification"``)
telling which output head of ``UNetResNet34`` they require.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from src.losses.classification import ClassRebalancedCrossEntropyLoss
from src.losses.perceptual import PerceptualLoss, VGG16FeatureExtractor
from src.losses.regression import L2Loss, SmoothL1Loss
from src.models.color_quantization import ColorQuantizer

LOSS_NAMES: Tuple[str, ...] = ("l2", "smooth_l1", "classification", "perceptual")
_HEAD_TYPES = {
    "l2": "regression",
    "smooth_l1": "regression",
    "classification": "classification",
    "perceptual": "regression",
}


def head_type_for_loss(name: str) -> str:
    """Output head (``"regression"``/``"classification"``) required by a loss."""
    if name not in _HEAD_TYPES:
        raise ValueError(f"Unknown loss {name!r}. Available: {LOSS_NAMES}.")
    return _HEAD_TYPES[name]


def build_loss(
    name: str,
    quantizer: Optional[ColorQuantizer] = None,
    class_weights: Optional[torch.Tensor] = None,
    **kwargs,
) -> nn.Module:
    """Create a loss by name (``l2``, ``smooth_l1``, ``classification``, ``perceptual``).

    Extra ``kwargs`` are forwarded to the loss constructor (e.g. ``beta`` for
    ``smooth_l1``; ``lambda_l1``, ``lambda_perc``, ``layers``, ``pretrained`` for
    ``perceptual``). ``classification`` uses ``quantizer`` (a default
    ``ColorQuantizer`` is created if omitted) and optional ``class_weights``.
    """
    if name == "l2":
        return L2Loss(**kwargs)
    if name == "smooth_l1":
        return SmoothL1Loss(**kwargs)
    if name == "classification":
        return ClassRebalancedCrossEntropyLoss(
            quantizer if quantizer is not None else ColorQuantizer(),
            class_weights=class_weights,
            **kwargs,
        )
    if name == "perceptual":
        return PerceptualLoss(**kwargs)
    raise ValueError(f"Unknown loss {name!r}. Available: {LOSS_NAMES}.")


__all__ = [
    "ClassRebalancedCrossEntropyLoss",
    "L2Loss",
    "LOSS_NAMES",
    "PerceptualLoss",
    "SmoothL1Loss",
    "VGG16FeatureExtractor",
    "build_loss",
    "head_type_for_loss",
]
