"""Perceptual / feature loss (Johnson et al., ECCV 2016), Section 3.2.3.

.. code-block:: text

    L_total = lambda_L1 * L1(ab_pred, ab_gt)
            + lambda_perc * sum_l w_l * || phi_l(RGB_pred) - phi_l(RGB_gt) ||_1

* ``RGB_pred`` is rebuilt **differentiably** from ``(L, a_pred, b_pred)`` with
  ``recombine_lab_to_rgb_torch`` so the gradient reaches the network.
* ``phi_l`` are the activations of a **frozen** ImageNet-pretrained VGG-16
  (``relu2_2``, ``relu3_3``, ``relu4_3`` by default); inputs are normalized with
  the ImageNet mean/std.
* Everything is computed in float32 (autocast disabled) to avoid FP16 issues in
  the Lab -> RGB conversion.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16

from src.data.color_utils import recombine_lab_to_rgb_torch

# Index of the ReLU output of each named layer in ``vgg16().features``.
VGG16_LAYER_INDICES: Dict[str, int] = {
    "relu1_2": 3,
    "relu2_2": 8,
    "relu3_3": 15,
    "relu4_3": 22,
    "relu5_3": 29,
}

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class VGG16FeatureExtractor(nn.Module):
    """Frozen VGG-16 returning the activations of the requested ReLU layers."""

    def __init__(
        self,
        layers: Sequence[str] = ("relu2_2", "relu3_3", "relu4_3"),
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        unknown = [name for name in layers if name not in VGG16_LAYER_INDICES]
        if unknown or not layers:
            raise ValueError(
                f"Invalid VGG-16 layers {unknown or list(layers)}. "
                f"Valid names: {sorted(VGG16_LAYER_INDICES)}."
            )
        self.layer_names: Tuple[str, ...] = tuple(layers)
        self._indices = {VGG16_LAYER_INDICES[name]: name for name in self.layer_names}

        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        features = vgg16(weights=weights).features
        self.features = features[: max(self._indices) + 1]

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True) -> "VGG16FeatureExtractor":
        # The feature extractor must always stay in eval mode.
        return super().train(False)

    def forward(self, rgb: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = (rgb - self.mean) / self.std
        out: Dict[str, torch.Tensor] = {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self._indices:
                out[self._indices[i]] = x
        return out


class PerceptualLoss(nn.Module):
    """``lambda_l1 * L1(ab) + lambda_perc * VGG-16 feature loss``.

    Args:
        lambda_l1: Weight of the chrominance L1 term.
        lambda_perc: Weight of the VGG-16 feature term (to be tuned on the
            validation set during Phase 1).
        layers: VGG-16 layers used for the feature loss.
        layer_weights: Optional per-layer weights ``w_l`` (default: all 1).
        feature_norm: ``"l1"`` (default) or ``"l2"`` distance between features.
        pretrained: Load ImageNet weights for VGG-16 (disable only in tests).
    """

    head_type = "regression"

    def __init__(
        self,
        lambda_l1: float = 1.0,
        lambda_perc: float = 0.1,
        layers: Sequence[str] = ("relu2_2", "relu3_3", "relu4_3"),
        layer_weights: Optional[Sequence[float]] = None,
        feature_norm: str = "l1",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if lambda_l1 < 0 or lambda_perc < 0:
            raise ValueError("lambda_l1 and lambda_perc must be >= 0.")
        if feature_norm not in {"l1", "l2"}:
            raise ValueError(f"feature_norm must be 'l1' or 'l2', got {feature_norm!r}.")
        if layer_weights is not None and len(layer_weights) != len(layers):
            raise ValueError("layer_weights must have the same length as layers.")

        self.lambda_l1 = lambda_l1
        self.lambda_perc = lambda_perc
        self.feature_norm = feature_norm
        self.vgg = VGG16FeatureExtractor(layers=layers, pretrained=pretrained)
        weights = list(layer_weights) if layer_weights is not None else [1.0] * len(layers)
        self.layer_weights: Dict[str, float] = dict(zip(self.vgg.layer_names, weights))

    def _feature_distance(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.feature_norm == "l1":
            return F.l1_loss(a, b)
        return F.mse_loss(a, b)

    def forward_components(
        self,
        prediction: torch.Tensor,
        target_ab: torch.Tensor,
        l_norm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Return ``{"l1", "perceptual", "total"}`` (all float32 scalars)."""
        if l_norm is None:
            raise ValueError("PerceptualLoss needs the input lightness `l_norm` (B, 1, H, W).")
        if prediction.shape != target_ab.shape or prediction.ndim != 4 or prediction.shape[1] != 2:
            raise ValueError(
                "Expected prediction and target_ab of identical shape (B, 2, H, W), got "
                f"{tuple(prediction.shape)} and {tuple(target_ab.shape)}."
            )
        if l_norm.shape != (prediction.shape[0], 1, *prediction.shape[2:]):
            raise ValueError(f"Expected l_norm of shape (B, 1, H, W), got {tuple(l_norm.shape)}.")

        with torch.autocast(device_type=prediction.device.type, enabled=False):
            pred = prediction.float()
            target = target_ab.float()
            l_val = l_norm.float()

            l1_ab = F.l1_loss(pred, target)

            rgb_pred = recombine_lab_to_rgb_torch(l_val, pred)       # differentiable
            with torch.no_grad():
                rgb_gt = recombine_lab_to_rgb_torch(l_val, target)

            feats_pred = self.vgg(rgb_pred)
            with torch.no_grad():
                feats_gt = self.vgg(rgb_gt)

            perceptual = sum(
                self.layer_weights[name] * self._feature_distance(feats_pred[name], feats_gt[name])
                for name in self.vgg.layer_names
            )
            total = self.lambda_l1 * l1_ab + self.lambda_perc * perceptual

        return {"l1": l1_ab, "perceptual": perceptual, "total": total}

    def forward(
        self,
        prediction: torch.Tensor,
        target_ab: torch.Tensor,
        l_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward_components(prediction, target_ab, l_norm)["total"]
