"""Multinomial cross-entropy with class rebalancing (Zhang et al., ECCV 2016).

.. math:: \\mathcal{L}_{cl}(\\hat Z, Z) = - \\sum_{h,w} v(Z_{h,w})
          \\sum_q Z_{h,w,q} \\log \\hat Z_{h,w,q}

where ``Z`` is the soft-encoded ground truth (5 nearest bins, Gaussian kernel),
``v(Z_{h,w}) = w_{q*}`` is the rebalancing weight of the most probable bin
``q* = argmax_q Z_{h,w,q}`` and the sum over pixels is replaced by the mean.

The loss never builds the dense ``(B, Q, H, W)`` target: it gathers only the
``K = 5`` non-zero entries of ``Z`` from the log-probabilities.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.color_quantization import ColorQuantizer


class ClassRebalancedCrossEntropyLoss(nn.Module):
    """Pixel-wise soft-target cross-entropy weighted by inverse class rarity.

    Args:
        quantizer: ``ColorQuantizer`` defining the Q bins and the soft-encoding.
        class_weights: Optional tensor ``(Q,)`` computed on the training set
            (``compute_class_weights``). ``None`` disables rebalancing.
    """

    head_type = "classification"

    def __init__(
        self,
        quantizer: ColorQuantizer,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.quantizer = quantizer
        if class_weights is not None:
            class_weights = torch.as_tensor(class_weights, dtype=torch.float32)
            if class_weights.shape != (quantizer.num_bins,):
                raise ValueError(
                    f"class_weights must have shape ({quantizer.num_bins},), "
                    f"got {tuple(class_weights.shape)}."
                )
        self.register_buffer("class_weights", class_weights, persistent=False)

    def forward(
        self,
        logits: torch.Tensor,
        target_ab: torch.Tensor,
        l_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Args: ``logits`` (B, Q, H, W); ``target_ab`` (B, 2, H, W) in [-1, 1]."""
        q = self.quantizer.num_bins
        if logits.ndim != 4 or logits.shape[1] != q:
            raise ValueError(f"Expected logits (B, {q}, H, W), got {tuple(logits.shape)}.")
        if target_ab.shape[0] != logits.shape[0] or target_ab.shape[2:] != logits.shape[2:]:
            raise ValueError(
                f"Target {tuple(target_ab.shape)} is incompatible with logits {tuple(logits.shape)}."
            )

        # Always computed in float32 (stability under FP16 autocast).
        with torch.autocast(device_type=logits.device.type, enabled=False):
            log_probs = F.log_softmax(logits.float(), dim=1)                    # (B, Q, H, W)
            idx, weights = self.quantizer.soft_encode_sparse(target_ab.float())  # (B, K, H, W)
            picked = log_probs.gather(1, idx)                                   # (B, K, H, W)
            ce = -(weights * picked).sum(dim=1)                                 # (B, H, W)
            if self.class_weights is not None:
                ce = ce * self.class_weights[idx[:, 0]]                         # weight of argmax bin
            return ce.mean()
