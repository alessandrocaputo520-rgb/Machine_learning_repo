"""Unit tests for CIE Lab <-> sRGB conversions and [-1, 1] normalization."""

import numpy as np
import pytest
import torch

from src.data.color_utils import (
    lab_to_rgb_np,
    lab_to_rgb_torch,
    normalize_ab,
    normalize_l,
    normalize_lab,
    recombine_lab_to_rgb_np,
    recombine_lab_to_rgb_torch,
    rgb_to_lab_np,
    rgb_to_lab_torch,
    unnormalize_ab,
    unnormalize_l,
    unnormalize_lab,
)


def test_l_normalization_boundaries_and_roundtrip():
    l_vals = np.array([0.0, 25.0, 50.0, 75.0, 100.0], dtype=np.float32)
    l_norm = normalize_l(l_vals)
    np.testing.assert_allclose(l_norm, [-1.0, -0.5, 0.0, 0.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(unnormalize_l(l_norm), l_vals, atol=1e-5)

    l_t = torch.tensor(l_vals)
    l_t_norm = normalize_l(l_t)
    assert torch.allclose(l_t_norm, torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]), atol=1e-6)
    assert torch.allclose(unnormalize_l(l_t_norm), l_t, atol=1e-5)


def test_ab_normalization_preserves_zero_and_range():
    ab_vals = np.array([-128.0, -64.0, 0.0, 64.0, 127.0], dtype=np.float32)
    ab_norm = normalize_ab(ab_vals)
    assert np.all(ab_norm >= -1.0) and np.all(ab_norm <= 1.0)
    assert ab_norm[2] == 0.0  # neutral gray maps strictly to 0
    np.testing.assert_allclose(unnormalize_ab(ab_norm), ab_vals, atol=1e-5)


def test_d65_anchor_colors_np_and_torch():
    # Pure black, mid-gray, pure white
    rgb = np.array([[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]]], dtype=np.float32)
    lab = rgb_to_lab_np(rgb)

    np.testing.assert_allclose(lab[0, 0], [0.0, 0.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(lab[0, 1, 1:], [0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(lab[0, 2], [100.0, 0.0, 0.0], atol=1e-3)

    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1)  # (3, 1, 3)
    lab_t = rgb_to_lab_torch(rgb_t)
    assert torch.allclose(lab_t.permute(1, 2, 0), torch.from_numpy(lab), atol=1e-4)


@pytest.mark.parametrize("shape", [(32, 32, 3), (4, 16, 16, 3)])
def test_roundtrip_rgb_lab_norm_unnorm_rgb_np(shape):
    rng = np.random.default_rng(42)
    rgb = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)

    lab = rgb_to_lab_np(rgb)
    assert np.all(lab[..., 0] >= 0.0) and np.all(lab[..., 0] <= 100.0)
    assert np.all(lab[..., 1:] >= -128.0) and np.all(lab[..., 1:] <= 127.0)

    lab_norm = normalize_lab(lab, channel_axis=-1)
    assert np.all(lab_norm >= -1.0) and np.all(lab_norm <= 1.0)

    lab_unnorm = unnormalize_lab(lab_norm, channel_axis=-1)
    rgb_rec = lab_to_rgb_np(lab_unnorm)

    assert rgb_rec.dtype == np.float32
    np.testing.assert_allclose(rgb_rec, rgb, atol=1e-4)

    # Also test recombine helper directly from normalized L and ab
    rgb_recombined = recombine_lab_to_rgb_np(lab_norm[..., 0:1], lab_norm[..., 1:3])
    np.testing.assert_allclose(rgb_recombined, rgb, atol=1e-4)


def test_uint8_input_roundtrip_np():
    rng = np.random.default_rng(7)
    rgb_u8 = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    lab = rgb_to_lab_np(rgb_u8)
    rgb_rec = lab_to_rgb_np(lab)
    np.testing.assert_allclose(rgb_rec, rgb_u8.astype(np.float32) / 255.0, atol=1e-4)


@pytest.mark.parametrize("shape", [(3, 32, 32), (4, 3, 16, 16)])
def test_roundtrip_rgb_lab_norm_unnorm_rgb_torch(shape):
    gen = torch.Generator().manual_seed(123)
    rgb = torch.rand(shape, generator=gen, dtype=torch.float32)
    channel_axis = 0 if len(shape) == 3 else 1

    lab = rgb_to_lab_torch(rgb)
    lab_norm = normalize_lab(lab, channel_axis=channel_axis)
    assert torch.all(lab_norm >= -1.0) and torch.all(lab_norm <= 1.0)

    l_norm = lab_norm.select(channel_axis, 0).unsqueeze(channel_axis)
    ab_norm = torch.stack(
        [lab_norm.select(channel_axis, 1), lab_norm.select(channel_axis, 2)],
        dim=channel_axis,
    )
    rgb_rec = recombine_lab_to_rgb_torch(l_norm, ab_norm)

    assert rgb_rec.dtype == torch.float32
    assert torch.allclose(rgb_rec, rgb, atol=1e-4)


def test_numpy_torch_parity():
    rng = np.random.default_rng(99)
    rgb_np = rng.uniform(0.0, 1.0, size=(2, 20, 20, 3)).astype(np.float32)
    rgb_t = torch.from_numpy(rgb_np).permute(0, 3, 1, 2)

    lab_np = rgb_to_lab_np(rgb_np)
    lab_t = rgb_to_lab_torch(rgb_t).permute(0, 2, 3, 1).numpy()
    np.testing.assert_allclose(lab_t, lab_np, atol=1e-4)

    rec_np = lab_to_rgb_np(lab_np)
    rec_t = lab_to_rgb_torch(torch.from_numpy(lab_np).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).numpy()
    np.testing.assert_allclose(rec_t, rec_np, atol=1e-5)


def test_differentiable_lab_to_rgb_gradients_stable():
    # Include extreme black/white pixels and random midtones to verify zero NaN/Inf gradients
    l_norm = torch.tensor(
        [[[[-1.0, 0.0], [0.5, 1.0]]]],
        dtype=torch.float32,
    )
    ab_norm = torch.tensor(
        [[[[0.0, 0.25], [-0.3, 0.0]], [[0.0, -0.2], [0.4, 0.0]]]],
        dtype=torch.float32,
        requires_grad=True,
    )

    rgb = recombine_lab_to_rgb_torch(l_norm, ab_norm)
    loss = rgb.pow(2).mean()
    loss.backward()

    assert ab_norm.grad is not None
    assert torch.isfinite(ab_norm.grad).all()
    assert ab_norm.grad.abs().sum().item() > 0.0


def test_invalid_shapes_raise_value_error():
    with pytest.raises(ValueError):
        rgb_to_lab_np(np.zeros((16, 16, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        rgb_to_lab_torch(torch.zeros((2, 16, 16)))
    with pytest.raises(ValueError):
        lab_to_rgb_torch(torch.zeros((1, 4, 16, 16)))
