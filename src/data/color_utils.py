"""CIE Lab <-> sRGB color space conversions and [-1, 1] normalization utilities.

Follows the specification in Project 2.17 (Section 2 & 3.1):
- Input lightness channel: L in [0, 100] <-> normalized [-1, 1]
- Target chrominance channels: a, b in [-128, 127] <-> normalized [-1, 1]
- Supports both NumPy arrays (H, W, 3) / (N, H, W, 3) for data preprocessing
  and differentiable PyTorch tensors (3, H, W) / (B, 3, H, W) for training,
  perceptual loss computation, and evaluation.
"""

from __future__ import annotations

from typing import Tuple, TypeVar

import numpy as np
import torch

ArrayOrTensor = TypeVar("ArrayOrTensor", np.ndarray, torch.Tensor)

# Standard D65/2-degree reference white point
_D65_WHITE = (0.95047, 1.00000, 1.08883)

# CIE Lab nonlinear threshold constants: (6/29)^3 and 6/29
_LAB_EPSILON = 216.0 / 24389.0  # ~0.008856451679035631
_LAB_DELTA = 6.0 / 29.0
_LAB_KAPPA = 24389.0 / 27.0     # (29/3)^3

# Linear sRGB <-> CIE XYZ (D65) transformation matrices
_RGB_TO_XYZ = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)

_XYZ_TO_RGB = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)


def _clamp(x: ArrayOrTensor, min_val: float, max_val: float) -> ArrayOrTensor:
    if isinstance(x, torch.Tensor):
        return torch.clamp(x, min=min_val, max=max_val)
    return np.clip(x, min_val, max_val)


# ---------------------------------------------------------------------------
# Normalization / Unnormalization helpers ([-1, 1] <-> CIE Lab ranges)
# ---------------------------------------------------------------------------


def normalize_l(l_channel: ArrayOrTensor) -> ArrayOrTensor:
    """Normalize lightness L from [0, 100] to [-1, 1]."""
    return _clamp(l_channel / 50.0 - 1.0, -1.0, 1.0)


def unnormalize_l(l_norm: ArrayOrTensor) -> ArrayOrTensor:
    """Unnormalize lightness from [-1, 1] back to [0, 100]."""
    return _clamp((l_norm + 1.0) * 50.0, 0.0, 100.0)


def normalize_ab(ab_channels: ArrayOrTensor) -> ArrayOrTensor:
    """Normalize chrominance a, b from [-128, 127] to [-1, 1].

    Uses symmetric scaling by 128.0 so neutral gray (a=0, b=0) maps
    exactly to 0.0, matching Tanh-bounded network outputs.
    """
    return _clamp(ab_channels / 128.0, -1.0, 1.0)


def unnormalize_ab(ab_norm: ArrayOrTensor) -> ArrayOrTensor:
    """Unnormalize chrominance from [-1, 1] back to [-128, 127]."""
    return _clamp(ab_norm * 128.0, -128.0, 127.0)


def normalize_lab(lab: ArrayOrTensor, channel_axis: int = -1) -> ArrayOrTensor:
    """Normalize a 3-channel CIE Lab array/tensor to [-1, 1] per channel."""
    if isinstance(lab, torch.Tensor):
        l_ch = lab.select(channel_axis, 0)
        ab_ch = torch.stack(
            [lab.select(channel_axis, 1), lab.select(channel_axis, 2)],
            dim=channel_axis,
        )
        l_norm = normalize_l(l_ch).unsqueeze(channel_axis)
        ab_norm = normalize_ab(ab_ch)
        return torch.cat([l_norm, ab_norm], dim=channel_axis)

    lab_arr = np.asarray(lab, dtype=np.float32)
    l_slice = [slice(None)] * lab_arr.ndim
    ab_slice = [slice(None)] * lab_arr.ndim
    l_slice[channel_axis] = slice(0, 1)
    ab_slice[channel_axis] = slice(1, 3)

    out = np.empty_like(lab_arr, dtype=np.float32)
    out[tuple(l_slice)] = normalize_l(lab_arr[tuple(l_slice)])
    out[tuple(ab_slice)] = normalize_ab(lab_arr[tuple(ab_slice)])
    return out


def unnormalize_lab(lab_norm: ArrayOrTensor, channel_axis: int = -1) -> ArrayOrTensor:
    """Unnormalize a [-1, 1] 3-channel array/tensor back to CIE Lab ranges."""
    if isinstance(lab_norm, torch.Tensor):
        l_ch = lab_norm.select(channel_axis, 0)
        ab_ch = torch.stack(
            [lab_norm.select(channel_axis, 1), lab_norm.select(channel_axis, 2)],
            dim=channel_axis,
        )
        l_val = unnormalize_l(l_ch).unsqueeze(channel_axis)
        ab_val = unnormalize_ab(ab_ch)
        return torch.cat([l_val, ab_val], dim=channel_axis)

    lab_arr = np.asarray(lab_norm, dtype=np.float32)
    l_slice = [slice(None)] * lab_arr.ndim
    ab_slice = [slice(None)] * lab_arr.ndim
    l_slice[channel_axis] = slice(0, 1)
    ab_slice[channel_axis] = slice(1, 3)

    out = np.empty_like(lab_arr, dtype=np.float32)
    out[tuple(l_slice)] = unnormalize_l(lab_arr[tuple(l_slice)])
    out[tuple(ab_slice)] = unnormalize_ab(lab_arr[tuple(ab_slice)])
    return out


# ---------------------------------------------------------------------------
# NumPy CIE Lab <-> sRGB conversions (channel-last: ..., 3)
# ---------------------------------------------------------------------------


def _ensure_rgb_float_np(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim < 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected channel-last RGB array (..., 3), got shape {arr.shape}.")
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
    return np.clip(arr, 0.0, 1.0)


def rgb_to_lab_np(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB image(s) in [0, 1] (or uint8 [0, 255]) to CIE Lab (D65).

    Args:
        rgb: Array of shape (H, W, 3) or (N, H, W, 3).

    Returns:
        float32 array of the same shape with L in [0, 100], a, b in [-128, 127].
    """
    rgb_f = _ensure_rgb_float_np(rgb)

    # sRGB -> linear RGB
    linear = np.where(
        rgb_f <= 0.04045,
        rgb_f / 12.92,
        np.power((rgb_f + 0.055) / 1.055, 2.4),
    )

    # Linear RGB -> XYZ (D65)
    mat = np.asarray(_RGB_TO_XYZ, dtype=np.float32)
    xyz = linear @ mat.T

    # Normalize by D65 white point
    white = np.asarray(_D65_WHITE, dtype=np.float32)
    xyz_scaled = xyz / white

    # Nonlinear CIE Lab transfer
    f_xyz = np.where(
        xyz_scaled > _LAB_EPSILON,
        np.cbrt(np.maximum(xyz_scaled, 0.0)),
        (_LAB_KAPPA * xyz_scaled + 16.0) / 116.0,
    )

    fx, fy, fz = f_xyz[..., 0], f_xyz[..., 1], f_xyz[..., 2]
    l_ch = np.clip(116.0 * fy - 16.0, 0.0, 100.0)
    a_ch = np.clip(500.0 * (fx - fy), -128.0, 127.0)
    b_ch = np.clip(200.0 * (fy - fz), -128.0, 127.0)

    return np.stack([l_ch, a_ch, b_ch], axis=-1).astype(np.float32)


def lab_to_rgb_np(lab: np.ndarray) -> np.ndarray:
    """Convert CIE Lab (D65) image(s) to sRGB float32 in [0, 1].

    Args:
        lab: Array of shape (H, W, 3) or (N, H, W, 3).

    Returns:
        float32 sRGB array clipped to [0, 1].
    """
    lab_arr = np.asarray(lab, dtype=np.float32)
    if lab_arr.ndim < 3 or lab_arr.shape[-1] != 3:
        raise ValueError(f"Expected channel-last Lab array (..., 3), got shape {lab_arr.shape}.")

    l_ch, a_ch, b_ch = lab_arr[..., 0], lab_arr[..., 1], lab_arr[..., 2]

    fy = (l_ch + 16.0) / 116.0
    fx = a_ch / 500.0 + fy
    fz = fy - b_ch / 200.0
    f_xyz = np.stack([fx, fy, fz], axis=-1)

    xyz_scaled = np.where(
        f_xyz > _LAB_DELTA,
        np.power(f_xyz, 3.0),
        (116.0 * f_xyz - 16.0) / _LAB_KAPPA,
    )

    white = np.asarray(_D65_WHITE, dtype=np.float32)
    xyz = xyz_scaled * white

    mat = np.asarray(_XYZ_TO_RGB, dtype=np.float32)
    linear = xyz @ mat.T
    linear = np.clip(linear, 0.0, None)

    srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def recombine_lab_to_rgb_np(l_norm: np.ndarray, ab_norm: np.ndarray) -> np.ndarray:
    """Unnormalize L and ab from [-1, 1] and convert to sRGB float32 in [0, 1].

    Args:
        l_norm: Array of shape (H, W) or (H, W, 1) or (N, H, W, 1).
        ab_norm: Array of shape (H, W, 2) or (N, H, W, 2).
    """
    if l_norm.ndim == ab_norm.ndim - 1:
        l_norm = l_norm[..., np.newaxis]
    l_ch = unnormalize_l(l_norm)
    ab_ch = unnormalize_ab(ab_norm)
    lab = np.concatenate([l_ch, ab_ch], axis=-1)
    return lab_to_rgb_np(lab)


# ---------------------------------------------------------------------------
# Differentiable PyTorch CIE Lab <-> sRGB conversions (channel-first)
# ---------------------------------------------------------------------------


def _split_channel_dim(tensor: torch.Tensor) -> Tuple[bool, torch.Tensor]:
    if tensor.ndim == 3:
        if tensor.shape[0] != 3:
            raise ValueError(f"Expected (3, H, W), got {tuple(tensor.shape)}.")
        return True, tensor.unsqueeze(0)
    if tensor.ndim == 4:
        if tensor.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, H, W), got {tuple(tensor.shape)}.")
        return False, tensor
    raise ValueError(f"Expected 3D or 4D tensor, got {tensor.ndim}D.")


def rgb_to_lab_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB tensor in [0, 1] to CIE Lab (D65).

    Args:
        rgb: Tensor of shape (3, H, W) or (B, 3, H, W) in [0, 1].

    Returns:
        float32 tensor of the same shape with L in [0, 100], a, b in [-128, 127].
    """
    squeezed, x = _split_channel_dim(rgb)
    x = x.to(dtype=torch.float32).clamp(0.0, 1.0)

    # Guard pow base against zero gradient instability in PyTorch autograd
    safe_base = torch.clamp((x + 0.055) / 1.055, min=1e-12)
    linear = torch.where(x <= 0.04045, x / 12.92, torch.pow(safe_base, 2.4))

    mat = x.new_tensor(_RGB_TO_XYZ)
    xyz = torch.einsum("ij,bjhw->bihw", mat, linear)

    white = x.new_tensor(_D65_WHITE).view(1, 3, 1, 1)
    xyz_scaled = xyz / white

    safe_xyz = torch.clamp(xyz_scaled, min=1e-12)
    f_xyz = torch.where(
        xyz_scaled > _LAB_EPSILON,
        torch.pow(safe_xyz, 1.0 / 3.0),
        (_LAB_KAPPA * xyz_scaled + 16.0) / 116.0,
    )

    fx, fy, fz = f_xyz[:, 0:1], f_xyz[:, 1:2], f_xyz[:, 2:3]
    l_ch = (116.0 * fy - 16.0).clamp(0.0, 100.0)
    a_ch = (500.0 * (fx - fy)).clamp(-128.0, 127.0)
    b_ch = (200.0 * (fy - fz)).clamp(-128.0, 127.0)

    lab = torch.cat([l_ch, a_ch, b_ch], dim=1)
    return lab.squeeze(0) if squeezed else lab


def lab_to_rgb_torch(lab: torch.Tensor) -> torch.Tensor:
    """Differentiably convert CIE Lab (D65) tensor to sRGB in [0, 1].

    Args:
        lab: Tensor of shape (3, H, W) or (B, 3, H, W).

    Returns:
        float32 sRGB tensor in [0, 1] preserving gradients w.r.t. input Lab.
    """
    squeezed, x = _split_channel_dim(lab)
    x = x.to(dtype=torch.float32)

    l_ch = x[:, 0:1]
    a_ch = x[:, 1:2]
    b_ch = x[:, 2:3]

    fy = (l_ch + 16.0) / 116.0
    fx = a_ch / 500.0 + fy
    fz = fy - b_ch / 200.0
    f_xyz = torch.cat([fx, fy, fz], dim=1)

    xyz_scaled = torch.where(
        f_xyz > _LAB_DELTA,
        torch.pow(f_xyz, 3.0),
        (116.0 * f_xyz - 16.0) / _LAB_KAPPA,
    )

    white = x.new_tensor(_D65_WHITE).view(1, 3, 1, 1)
    xyz = xyz_scaled * white

    mat = x.new_tensor(_XYZ_TO_RGB)
    linear = torch.einsum("ij,bjhw->bihw", mat, xyz)
    linear = torch.clamp(linear, min=0.0)

    # Guard pow base away from 0 so d/dx(x^(1/2.4)) never produces Inf/NaN in backprop
    safe_linear = torch.clamp(linear, min=1e-12)
    srgb = torch.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * torch.pow(safe_linear, 1.0 / 2.4) - 0.055,
    )
    rgb = torch.clamp(srgb, 0.0, 1.0)
    return rgb.squeeze(0) if squeezed else rgb


def recombine_lab_to_rgb_torch(l_norm: torch.Tensor, ab_norm: torch.Tensor) -> torch.Tensor:
    """Unnormalize L and ab from [-1, 1] and differentiably convert to sRGB [0, 1].

    Args:
        l_norm: Tensor of shape (B, 1, H, W) or (1, H, W) in [-1, 1].
        ab_norm: Tensor of shape (B, 2, H, W) or (2, H, W) in [-1, 1].
    """
    channel_dim = 0 if l_norm.ndim == 3 else 1
    l_ch = unnormalize_l(l_norm)
    ab_ch = unnormalize_ab(ab_norm)
    lab = torch.cat([l_ch, ab_ch], dim=channel_dim)
    return lab_to_rgb_torch(lab)
