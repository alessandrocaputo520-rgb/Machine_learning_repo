"""Quantization of the ab chrominance plane (Zhang et al., ECCV 2016).

Follows Section 3.2 of Project 2.17 (Quantized Color Classification):

1. **Gamut discretization:** the (a, b) plane is divided in a regular grid
   (``grid_size = 10``); only the bins that contain at least one valid sRGB
   color (for some lightness L) are kept ("in-gamut" bins, Q ~ 260).
2. **Soft-encoding:** every ground-truth pixel (a, b) is mapped to a probability
   distribution over the ``K = 5`` nearest bins, weighted with a Gaussian kernel
   (``sigma = 5``).
3. **Class rebalancing:** empirical bin distribution on the *training set only*,
   smoothed with a uniform distribution (``lambda = 0.5``) and inverted:
   ``w_q ~ ((1 - lambda) * p_q + lambda / Q) ** -1``.
4. **Annealed-mean decoding:** softmax with temperature ``T`` on the predicted
   logits followed by the expected value of the bin centers.

All public methods operate on *normalized* ab values in ``[-1, 1]`` (the same
convention used by ``color_utils``, the dataset and the network heads); the bin
centers are stored in the original CIE Lab units (``[-128, 127]``).

Implementation note: since soft-encoding a whole batch densely would need
``B x Q x H x W`` floats (~2.6 GB for ``B=32, 256x256``), the nearest-neighbour
search is pre-computed once on an integer ab lookup table (LUT, resolution of
1 Lab unit, negligible compared with ``sigma = 5``). The *sparse* representation
(``indices`` + ``weights`` of shape ``(B, K, H, W)``) is what the loss uses; a
dense version is also available for tests and visualization.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.data.color_utils import rgb_to_lab_np

AB_UNIT = 128.0  # normalization factor of a, b (see color_utils.normalize_ab)
_LUT_MIN = -128
_LUT_SIZE = 256  # integer ab values in [-128, 127]

DEFAULT_GRID_SIZE = 10
DEFAULT_AB_RANGE = (-110, 110)
DEFAULT_NUM_NEIGHBORS = 5
DEFAULT_SIGMA = 5.0
DEFAULT_PRIOR_LAMBDA = 0.5
DEFAULT_TEMPERATURE = 0.38


# ---------------------------------------------------------------------------
# Gamut discretization
# ---------------------------------------------------------------------------


def build_in_gamut_bins(
    grid_size: int = DEFAULT_GRID_SIZE,
    ab_range: Tuple[int, int] = DEFAULT_AB_RANGE,
) -> np.ndarray:
    """Cached wrapper of :func:`_compute_in_gamut_bins` (returns a fresh copy)."""
    return _compute_in_gamut_bins(grid_size, tuple(ab_range)).copy()


@lru_cache(maxsize=4)
def _compute_in_gamut_bins(grid_size: int, ab_range: Tuple[int, int]) -> np.ndarray:
    """Build the centers of the in-gamut ab bins.

    A bin (square cell of side ``grid_size`` centered on a multiple of
    ``grid_size``) is *in gamut* if at least one 8-bit sRGB color falls inside
    it once converted to CIE Lab. The whole RGB cube (``256**3`` colors, scanned
    one red plane at a time) is enumerated, so every pixel of a real image is
    guaranteed to be assigned to an existing bin.

    Args:
        grid_size: Distance between adjacent bin centers (Lab units).
        ab_range: Inclusive range of the grid centers along both a and b.

    Returns:
        float32 array ``(Q, 2)`` with the unnormalized (a, b) centers, sorted
        by ``a`` then ``b``.
    """
    if grid_size <= 0:
        raise ValueError(f"grid_size must be > 0, got {grid_size}.")
    lo, hi = ab_range
    if lo >= hi:
        raise ValueError(f"Invalid ab_range {ab_range}.")

    levels = np.arange(256, dtype=np.float32) / 255.0
    g, b = np.meshgrid(levels, levels, indexing="ij")
    occupied = set()
    for r in levels:
        plane = np.stack([np.full_like(g, r), g, b], axis=-1).reshape(-1, 1, 3)
        ab = rgb_to_lab_np(plane).reshape(-1, 3)[:, 1:]
        cells = np.unique(np.round(ab / grid_size).astype(np.int32), axis=0)
        occupied.update(map(tuple, cells))

    centers = sorted(
        (a * grid_size, c * grid_size)
        for a, c in occupied
        if lo <= a * grid_size <= hi and lo <= c * grid_size <= hi
    )
    return np.asarray(centers, dtype=np.float32)


# ---------------------------------------------------------------------------
# Quantizer
# ---------------------------------------------------------------------------


class ColorQuantizer(nn.Module):
    """Hard/soft quantization and annealed-mean decoding of the ab plane.

    Args:
        grid_size: Bin spacing (default ``10``).
        ab_range: Range of the grid centers (default ``(-110, 110)``).
        num_neighbors: Number of nearest bins used in soft-encoding (``K = 5``).
        sigma: Gaussian kernel standard deviation in Lab units (``5``).
        bin_centers: Optional precomputed ``(Q, 2)`` centers (unnormalized ab)
            to skip the gamut computation.
    """

    def __init__(
        self,
        grid_size: int = DEFAULT_GRID_SIZE,
        ab_range: Tuple[int, int] = DEFAULT_AB_RANGE,
        num_neighbors: int = DEFAULT_NUM_NEIGHBORS,
        sigma: float = DEFAULT_SIGMA,
        bin_centers: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        if sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}.")
        if num_neighbors <= 0:
            raise ValueError(f"num_neighbors must be > 0, got {num_neighbors}.")

        centers = (
            build_in_gamut_bins(grid_size, ab_range)
            if bin_centers is None
            else np.asarray(bin_centers, dtype=np.float32)
        )
        if centers.ndim != 2 or centers.shape[1] != 2:
            raise ValueError(f"bin_centers must have shape (Q, 2), got {centers.shape}.")
        if num_neighbors > centers.shape[0]:
            raise ValueError(
                f"num_neighbors ({num_neighbors}) cannot exceed number of bins ({centers.shape[0]})."
            )

        self.grid_size = grid_size
        self.ab_range = tuple(ab_range)
        self.num_neighbors = num_neighbors
        self.sigma = float(sigma)

        self.register_buffer("bin_centers", torch.from_numpy(centers), persistent=False)

        lut_idx, lut_w = self._build_lut(self.bin_centers)
        self.register_buffer("lut_indices", lut_idx, persistent=False)  # (256, 256, K)
        self.register_buffer("lut_weights", lut_w, persistent=False)    # (256, 256, K)

    # -- properties ---------------------------------------------------------

    @property
    def num_bins(self) -> int:
        """Number of in-gamut classes Q."""
        return int(self.bin_centers.shape[0])

    @property
    def bin_centers_norm(self) -> torch.Tensor:
        """Bin centers in the normalized ``[-1, 1]`` ab convention, shape (Q, 2)."""
        return self.bin_centers / AB_UNIT

    # -- construction helpers ----------------------------------------------

    def knn_soft_weights(self, ab: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact K-nearest-bin search + Gaussian weights for unnormalized ab points.

        Args:
            ab: Tensor ``(N, 2)`` of unnormalized (a, b) values.

        Returns:
            ``(indices, weights)`` of shape ``(N, K)``; neighbours are sorted by
            increasing distance and weights sum to 1 along ``K``.
        """
        return self._knn(ab.to(self.bin_centers.dtype), self.bin_centers)

    def _knn(
        self, ab: torch.Tensor, centers: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = torch.cdist(ab, centers)                                    # (N, Q)
        d_k, idx = torch.topk(dist, self.num_neighbors, dim=1, largest=False)
        # Subtracting the nearest squared distance leaves the normalized weights
        # unchanged but avoids exp() underflow (0/0) for out-of-gamut points.
        sq = d_k**2
        w = torch.exp(-(sq - sq[:, :1]) / (2.0 * self.sigma**2))
        w = w / w.sum(dim=1, keepdim=True)
        return idx, w

    def _build_lut(self, centers: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        axis = torch.arange(_LUT_MIN, _LUT_MIN + _LUT_SIZE, dtype=centers.dtype)
        grid_a, grid_b = torch.meshgrid(axis, axis, indexing="ij")
        points = torch.stack([grid_a.reshape(-1), grid_b.reshape(-1)], dim=1)

        idx_chunks, w_chunks = [], []
        for chunk in points.split(8192):
            idx, w = self._knn(chunk, centers)
            idx_chunks.append(idx)
            w_chunks.append(w)
        idx_all = torch.cat(idx_chunks).view(_LUT_SIZE, _LUT_SIZE, self.num_neighbors)
        w_all = torch.cat(w_chunks).view(_LUT_SIZE, _LUT_SIZE, self.num_neighbors)
        return idx_all, w_all

    # -- encoding -----------------------------------------------------------

    def _lut_lookup(self, ab_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if ab_norm.ndim != 4 or ab_norm.shape[1] != 2:
            raise ValueError(f"Expected ab tensor of shape (B, 2, H, W), got {tuple(ab_norm.shape)}.")
        ab = (ab_norm.detach().float() * AB_UNIT).round().long()
        ab = ab.clamp(_LUT_MIN, _LUT_MIN + _LUT_SIZE - 1) - _LUT_MIN       # [0, 255]
        flat = ab[:, 0] * _LUT_SIZE + ab[:, 1]                             # (B, H, W)
        idx = self.lut_indices.view(-1, self.num_neighbors)[flat]          # (B, H, W, K)
        w = self.lut_weights.view(-1, self.num_neighbors)[flat]
        return idx.permute(0, 3, 1, 2).contiguous(), w.permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def soft_encode_sparse(self, ab_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sparse soft-encoding of normalized ab targets.

        Args:
            ab_norm: Tensor ``(B, 2, H, W)`` in ``[-1, 1]``.

        Returns:
            ``(indices, weights)``, both ``(B, K, H, W)``; ``indices`` is int64
            (nearest bin first) and ``weights`` sums to 1 along dim 1.
        """
        return self._lut_lookup(ab_norm)

    @torch.no_grad()
    def soft_encode(self, ab_norm: torch.Tensor) -> torch.Tensor:
        """Dense soft-encoding ``Z`` of shape ``(B, Q, H, W)`` (rows sum to 1)."""
        idx, w = self.soft_encode_sparse(ab_norm)
        b, _, h, wd = idx.shape
        dense = torch.zeros(b, self.num_bins, h, wd, dtype=w.dtype, device=w.device)
        return dense.scatter_(1, idx, w)

    @torch.no_grad()
    def quantize_hard(self, ab_norm: torch.Tensor) -> torch.Tensor:
        """Index of the nearest bin for each pixel, shape ``(B, H, W)``."""
        idx, _ = self.soft_encode_sparse(ab_norm)
        return idx[:, 0]

    # -- decoding -----------------------------------------------------------

    def decode_annealed_mean(
        self, logits: torch.Tensor, temperature: float = DEFAULT_TEMPERATURE
    ) -> torch.Tensor:
        """Annealed-mean decoding of the predicted class distribution.

        ``p_q(T) = softmax(log z_q / T)`` with ``log z = log_softmax(logits)``
        (equivalent to ``softmax(logits / T)``), followed by the expectation of
        the bin centers.

        Args:
            logits: Tensor ``(B, Q, H, W)``.
            temperature: ``T > 0``; ``T = 1`` is the plain mean, ``T -> 0`` the mode.

        Returns:
            Normalized ab prediction ``(B, 2, H, W)`` in ``[-1, 1]`` (float32).
        """
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        if logits.ndim != 4 or logits.shape[1] != self.num_bins:
            raise ValueError(
                f"Expected logits of shape (B, {self.num_bins}, H, W), got {tuple(logits.shape)}."
            )
        log_z = torch.log_softmax(logits.float(), dim=1)
        probs = torch.softmax(log_z / temperature, dim=1)
        return torch.einsum("bqhw,qc->bchw", probs, self.bin_centers_norm.to(probs.dtype))


# ---------------------------------------------------------------------------
# Class rebalancing (empirical prior on the TRAINING set)
# ---------------------------------------------------------------------------


@torch.no_grad()
def accumulate_bin_counts(
    quantizer: ColorQuantizer,
    ab_batches: Iterable[torch.Tensor],
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    """Count pixels per bin (hard nearest-bin assignment) over a set of batches.

    Args:
        ab_batches: Iterable of normalized ab tensors ``(B, 2, H, W)``.

    Returns:
        int64 tensor ``(Q,)`` with the pixel count of each bin.
    """
    counts = torch.zeros(quantizer.num_bins, dtype=torch.int64)
    for batch in ab_batches:
        if device is not None:
            batch = batch.to(device)
        idx = quantizer.quantize_hard(batch).reshape(-1).cpu()
        counts += torch.bincount(idx, minlength=quantizer.num_bins)
    return counts


def compute_empirical_prior(counts: torch.Tensor) -> torch.Tensor:
    """Normalize bin counts into the empirical distribution ``p~`` (float64)."""
    counts = counts.to(torch.float64)
    total = counts.sum()
    if total <= 0:
        raise ValueError("Cannot compute a prior from zero pixel counts.")
    return counts / total


def compute_class_weights(
    prior: torch.Tensor, lambda_mix: float = DEFAULT_PRIOR_LAMBDA
) -> torch.Tensor:
    """Class rebalancing weights ``w_q ~ ((1 - lambda) p_q + lambda / Q)^-1``.

    The weights are rescaled so that their expectation under the empirical
    distribution is 1 (``sum_q p_q w_q = 1``), i.e. the *average pixel weight*
    equals 1 and the overall loss scale is unchanged w.r.t. the unweighted loss.
    """
    if not 0.0 <= lambda_mix <= 1.0:
        raise ValueError(f"lambda_mix must be in [0, 1], got {lambda_mix}.")
    prior = prior.to(torch.float64)
    q = prior.numel()
    smoothed = (1.0 - lambda_mix) * prior + lambda_mix / q
    weights = 1.0 / smoothed
    weights = weights / (prior * weights).sum()
    return weights.to(torch.float32)


def save_ab_stats(
    output_dir: Path | str,
    quantizer: ColorQuantizer,
    counts: torch.Tensor,
    lambda_mix: float = DEFAULT_PRIOR_LAMBDA,
) -> dict:
    """Save bins, counts, prior and class weights as ``.npy`` files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prior = compute_empirical_prior(counts)
    weights = compute_class_weights(prior, lambda_mix)
    np.save(out / "ab_bins.npy", quantizer.bin_centers.cpu().numpy())
    np.save(out / "bin_counts.npy", counts.cpu().numpy())
    np.save(out / "prior.npy", prior.numpy())
    np.save(out / "class_weights.npy", weights.numpy())
    return {"counts": counts, "prior": prior, "weights": weights}


def load_ab_stats(stats_dir: Path | str) -> dict:
    """Load the files written by :func:`save_ab_stats` (centers, prior, weights)."""
    d = Path(stats_dir)
    bins = np.load(d / "ab_bins.npy")
    prior = torch.from_numpy(np.load(d / "prior.npy"))
    weights = torch.from_numpy(np.load(d / "class_weights.npy"))
    if not (bins.shape[0] == prior.numel() == weights.numel()):
        raise ValueError(f"Inconsistent ab statistics in {d}.")
    return {"bin_centers": bins, "prior": prior, "weights": weights}


def build_quantizer_from_stats(stats_dir: Path | str, **kwargs) -> Tuple[ColorQuantizer, torch.Tensor]:
    """Rebuild the quantizer saved with the stats and return it with class weights."""
    stats = load_ab_stats(stats_dir)
    quantizer = ColorQuantizer(bin_centers=stats["bin_centers"], **kwargs)
    return quantizer, stats["weights"]


# ---------------------------------------------------------------------------
# CLI: compute prior and weights on the training split
# ---------------------------------------------------------------------------


def _iter_ab(loader) -> Iterator[torch.Tensor]:
    for batch in loader:
        yield batch["ab"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute the ab-bin prior and class-rebalancing weights on the TRAIN split."
    )
    parser.add_argument("--manifest", default="data/splits/train.csv")
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2])
    parser.add_argument("--root-dir", default=None)
    parser.add_argument("--output-dir", default="data/ab_gamut_stats")
    parser.add_argument("--lambda-mix", type=float, default=DEFAULT_PRIOR_LAMBDA)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    from torch.utils.data import DataLoader

    from src.data.dataset import ColorizationDataset

    # Train manifest + deterministic (val-style) transform: no random crop/flip
    # so that the prior reflects the clean data distribution.
    dataset = ColorizationDataset(
        manifest_path=args.manifest, split="val", phase=args.phase, root_dir=args.root_dir
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    quantizer = ColorQuantizer()
    counts = accumulate_bin_counts(quantizer, _iter_ab(loader))
    stats = save_ab_stats(args.output_dir, quantizer, counts, args.lambda_mix)

    w = stats["weights"]
    print(f"Q = {quantizer.num_bins} bins | pixels = {int(counts.sum())}")
    print(f"class weights: min={w.min():.3f} max={w.max():.3f} mean={w.mean():.3f}")
    print(f"Saved to {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
