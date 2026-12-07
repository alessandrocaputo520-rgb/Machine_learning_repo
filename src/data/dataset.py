"""PyTorch Dataset and phase-specific augmentations for Automatic Image Colorization.

Follows Section 2 & 4 of Project 2.17:
- Phase 1 (128x128): RandomHorizontalFlip(p=0.5), RandomResizedCrop(scale=(0.85, 1.0))
- Phase 2 (256x256): RandomHorizontalFlip(p=0.5), RandomResizedCrop(scale=(0.9, 1.0))
- Val / Test: deterministic Resize + CenterCrop to target resolution
- Converts RGB -> CIE Lab and normalizes L in [-1, 1] and a, b in [-1, 1].
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.data.color_utils import normalize_ab, normalize_l, rgb_to_lab_np

PHASE_DEFAULTS: Dict[int, Tuple[int, Tuple[float, float]]] = {
    1: (128, (0.85, 1.0)),
    2: (256, (0.90, 1.0)),
}


def build_rgb_transform(
    split: str,
    phase: int = 1,
    image_size: Optional[int] = None,
    crop_scale: Optional[Tuple[float, float]] = None,
) -> Callable[[Image.Image], Image.Image]:
    """Create the spatial RGB transform matching the project's phase configuration."""
    if phase not in PHASE_DEFAULTS:
        raise ValueError(f"Unsupported phase={phase}. Expected 1 or 2.")

    default_size, default_scale = PHASE_DEFAULTS[phase]
    target_size = image_size if image_size is not None else default_size
    scale = crop_scale if crop_scale is not None else default_scale

    if split == "train":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    size=target_size,
                    scale=scale,
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
        )
    if split in {"val", "test"}:
        return transforms.Compose(
            [
                transforms.Resize(
                    size=target_size,
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(size=target_size),
            ]
        )
    raise ValueError(f"Unsupported split={split!r}. Expected 'train', 'val', or 'test'.")


class ColorizationDataset(Dataset):
    """Dataset returning normalized CIE Lab (L, ab) tensors and metadata."""

    def __init__(
        self,
        manifest_path: Path | str,
        split: str,
        phase: int = 1,
        image_size: Optional[int] = None,
        crop_scale: Optional[Tuple[float, float]] = None,
        root_dir: Optional[Path | str] = None,
        transform: Optional[Callable[[Image.Image], Image.Image]] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.phase = phase
        self.root_dir = Path(root_dir) if root_dir is not None else None

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Split manifest not found: {self.manifest_path}")

        with self.manifest_path.open("r", newline="", encoding="utf-8") as f:
            self.samples: List[Dict[str, str]] = list(csv.DictReader(f))

        if not self.samples:
            raise ValueError(f"Split manifest is empty: {self.manifest_path}")

        self.transform = (
            transform
            if transform is not None
            else build_rgb_transform(
                split=split,
                phase=phase,
                image_size=image_size,
                crop_scale=crop_scale,
            )
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_path(self, raw_filepath: str) -> Path:
        path = Path(raw_filepath)
        if not path.is_absolute() and self.root_dir is not None:
            return self.root_dir / path
        return path

    def __getitem__(self, index: int) -> Dict[str, object]:
        row = self.samples[index]
        img_path = self._resolve_path(row["filepath"])

        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")

        rgb_aug = self.transform(rgb_img)
        rgb_np = np.asarray(rgb_aug, dtype=np.uint8)

        lab = rgb_to_lab_np(rgb_np)
        l_norm = normalize_l(lab[..., 0:1])
        ab_norm = normalize_ab(lab[..., 1:3])

        l_tensor = torch.from_numpy(np.ascontiguousarray(l_norm.transpose(2, 0, 1))).float()
        ab_tensor = torch.from_numpy(np.ascontiguousarray(ab_norm.transpose(2, 0, 1))).float()

        return {
            "l": l_tensor,
            "ab": ab_tensor,
            "category": row["category"],
            "image_id": row["image_id"],
        }
