"""Unit tests for ab quantization: gamut bins, soft-encoding, rebalancing, annealed-mean."""

import numpy as np
import pytest
import torch

from src.models.color_quantization import (
    ColorQuantizer,
    accumulate_bin_counts,
    build_in_gamut_bins,
    build_quantizer_from_stats,
    compute_class_weights,
    compute_empirical_prior,
    load_ab_stats,
    save_ab_stats,
)


@pytest.fixture(scope="module")
def quantizer() -> ColorQuantizer:
    return ColorQuantizer()


def test_gamut_bins_are_on_grid_and_include_neutral_gray(quantizer: ColorQuantizer):
    centers = quantizer.bin_centers.numpy()
    q = quantizer.num_bins

    assert 200 <= q <= 330  # classic Zhang et al. order of magnitude (~313)
    assert centers.shape == (q, 2)
    assert np.all(centers % 10 == 0)
    assert centers.min() >= -110 and centers.max() <= 110
    assert len({tuple(c) for c in centers}) == q  # no duplicates
    assert np.any(np.all(centers == 0, axis=1))   # gray (a=0, b=0) is in gamut
    # Strongly saturated corner of the plane is out of the sRGB gamut
    assert not np.any(np.all(centers == (-110, 110), axis=1))


def test_gamut_bins_are_cached_but_independent_copies():
    first = build_in_gamut_bins()
    first[:] = 0
    second = build_in_gamut_bins()
    assert second.any()


def test_soft_encoding_sparse_properties(quantizer: ColorQuantizer):
    torch.manual_seed(0)
    ab = torch.rand(2, 2, 16, 16) * 1.6 - 0.8  # in [-0.8, 0.8]
    idx, w = quantizer.soft_encode_sparse(ab)

    assert idx.shape == (2, 5, 16, 16) and w.shape == (2, 5, 16, 16)
    assert idx.dtype == torch.int64
    assert idx.min() >= 0 and idx.max() < quantizer.num_bins
    assert torch.all(w >= 0)
    assert torch.allclose(w.sum(dim=1), torch.ones(2, 16, 16), atol=1e-5)
    # neighbours are sorted by distance => weights are non-increasing
    assert torch.all(w[:, :-1] >= w[:, 1:] - 1e-6)


def test_soft_encoding_matches_exact_knn_up_to_lut_resolution(quantizer: ColorQuantizer):
    torch.manual_seed(1)
    ab_int = torch.randint(-100, 100, (50, 2)).float()  # integer points: LUT is exact
    ab_norm = (ab_int / 128.0).t().reshape(1, 2, 5, 10)

    idx_lut, w_lut = quantizer.soft_encode_sparse(ab_norm)
    idx_ex, w_ex = quantizer.knn_soft_weights(ab_int)

    idx_lut = idx_lut.permute(0, 2, 3, 1).reshape(-1, 5)
    w_lut = w_lut.permute(0, 2, 3, 1).reshape(-1, 5)
    assert torch.equal(idx_lut, idx_ex)
    assert torch.allclose(w_lut, w_ex, atol=1e-6)


def test_dense_soft_encoding_consistent_with_sparse(quantizer: ColorQuantizer):
    ab = torch.rand(1, 2, 4, 4) * 1.2 - 0.6
    dense = quantizer.soft_encode(ab)
    idx, w = quantizer.soft_encode_sparse(ab)

    assert dense.shape == (1, quantizer.num_bins, 4, 4)
    assert torch.allclose(dense.sum(dim=1), torch.ones(1, 4, 4), atol=1e-5)
    assert (dense > 0).sum(dim=1).max() <= 5
    assert torch.allclose(dense.gather(1, idx), w)


def test_hard_quantization_of_bin_center_returns_the_same_bin(quantizer: ColorQuantizer):
    q = quantizer.num_bins
    ab = quantizer.bin_centers_norm.t().reshape(1, 2, 1, q)  # (1, 2, 1, Q)
    hard = quantizer.quantize_hard(ab)
    assert torch.equal(hard.reshape(-1), torch.arange(q))
    # the center bin gets the largest soft-encoding weight
    _, w = quantizer.soft_encode_sparse(ab)
    assert torch.all(w.argmax(dim=1) == 0)


def test_soft_encoding_expected_value_approximates_original_ab(quantizer: ColorQuantizer):
    # Neutral/low-chroma colors are surrounded by bins: expectation ~ original value.
    ab = torch.tensor([[0.0, 0.0], [0.1, -0.05], [-0.15, 0.2]]).t().reshape(1, 2, 1, 3)
    z = quantizer.soft_encode(ab)
    expected = torch.einsum("bqhw,qc->bchw", z, quantizer.bin_centers_norm)
    assert torch.allclose(expected, ab, atol=0.04)  # ~5 Lab units


def test_annealed_mean_temperature_behaviour(quantizer: ColorQuantizer):
    q = quantizer.num_bins
    logits = torch.randn(1, q, 3, 3) * 2.0

    mode = quantizer.bin_centers_norm[logits.argmax(dim=1)].permute(0, 3, 1, 2)
    cold = quantizer.decode_annealed_mean(logits, temperature=1e-3)
    assert torch.allclose(cold, mode, atol=1e-3)  # T -> 0 selects the mode

    mean_t1 = quantizer.decode_annealed_mean(logits, temperature=1.0)
    probs = torch.softmax(logits, dim=1)
    ref = torch.einsum("bqhw,qc->bchw", probs, quantizer.bin_centers_norm)
    assert torch.allclose(mean_t1, ref, atol=1e-5)  # T = 1 is the plain expectation

    default = quantizer.decode_annealed_mean(logits)
    assert default.shape == (1, 2, 3, 3)
    assert default.min() >= -1.0 and default.max() <= 1.0

    # Colder => more saturated (larger chroma) on average than T = 1
    chroma_cold = cold.norm(dim=1).mean()
    chroma_warm = mean_t1.norm(dim=1).mean()
    assert chroma_cold > chroma_warm


def test_annealed_mean_recovers_soft_encoded_color(quantizer: ColorQuantizer):
    ab = torch.tensor([[0.2, -0.3]]).t().reshape(1, 2, 1, 1)
    logits = torch.log(quantizer.soft_encode(ab) + 1e-8)
    decoded = quantizer.decode_annealed_mean(logits, temperature=1.0)
    assert torch.allclose(decoded, ab, atol=0.05)


def test_decode_invalid_inputs(quantizer: ColorQuantizer):
    q = quantizer.num_bins
    with pytest.raises(ValueError):
        quantizer.decode_annealed_mean(torch.randn(1, q, 2, 2), temperature=0.0)
    with pytest.raises(ValueError):
        quantizer.decode_annealed_mean(torch.randn(1, q + 1, 2, 2))
    with pytest.raises(ValueError):
        quantizer.soft_encode_sparse(torch.randn(1, 3, 2, 2))


def test_class_weights_formula_and_normalization():
    prior = torch.tensor([0.7, 0.2, 0.09, 0.01], dtype=torch.float64)
    weights = compute_class_weights(prior, lambda_mix=0.5)

    raw = 1.0 / (0.5 * prior + 0.5 / 4)
    expected = raw / (prior * raw).sum()
    assert torch.allclose(weights.double(), expected, atol=1e-6)
    assert torch.isclose((prior * weights.double()).sum(), torch.tensor(1.0, dtype=torch.float64))
    assert torch.all(weights[1:] > weights[:-1])  # rarer class => larger weight

    # lambda = 1 (pure uniform) => all weights equal; uniform prior => all ones
    assert torch.allclose(compute_class_weights(prior, 1.0), torch.ones(4))
    assert torch.allclose(compute_class_weights(torch.full((4,), 0.25)), torch.ones(4))
    # stronger smoothing => smaller dynamic range
    w_low = compute_class_weights(prior, 0.1)
    w_high = compute_class_weights(prior, 0.9)
    assert w_low.max() / w_low.min() > w_high.max() / w_high.min()
    with pytest.raises(ValueError):
        compute_class_weights(prior, 1.5)


def test_bin_counts_prior_and_stats_roundtrip(quantizer: ColorQuantizer, tmp_path):
    q = quantizer.num_bins
    # Batch 1: all pixels in bin 0; batch 2: all pixels in bin 1
    centers = quantizer.bin_centers_norm
    b1 = centers[0].view(1, 2, 1, 1).expand(1, 2, 4, 4).contiguous()
    b2 = centers[1].view(1, 2, 1, 1).expand(1, 2, 2, 2).contiguous()

    counts = accumulate_bin_counts(quantizer, [b1, b2])
    assert counts.shape == (q,)
    assert counts[0] == 16 and counts[1] == 4 and counts.sum() == 20

    prior = compute_empirical_prior(counts)
    assert torch.isclose(prior.sum(), torch.tensor(1.0, dtype=torch.float64))
    assert torch.isclose(prior[0], torch.tensor(0.8, dtype=torch.float64))

    saved = save_ab_stats(tmp_path, quantizer, counts, lambda_mix=0.5)
    loaded = load_ab_stats(tmp_path)
    assert loaded["bin_centers"].shape == (q, 2)
    assert torch.allclose(loaded["weights"], saved["weights"])
    assert torch.allclose(loaded["prior"], saved["prior"])

    rebuilt, weights = build_quantizer_from_stats(tmp_path)
    assert rebuilt.num_bins == q
    assert torch.equal(rebuilt.bin_centers, quantizer.bin_centers)
    assert weights.shape == (q,)
    # unseen bins are rarer than the most frequent one
    assert weights[2:].min() > weights[0]

    with pytest.raises(ValueError):
        compute_empirical_prior(torch.zeros(q, dtype=torch.int64))
