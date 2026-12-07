"""Unit tests for Step 2 Data Pipeline (category quotas, fixed splits, ColorizationDataset)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import ColorizationDataset
from src.data.download_open_images import (
    CATEGORY_SPECS,
    compute_category_targets,
    export_inspection_grid,
    is_color_image_array,
    validate_image_file,
)
from src.data.prepare_splits import (
    create_stratified_splits,
    validate_splits_integrity,
)


def _make_synthetic_catalog(total_images: int, start_idx: int = 0):
    targets = compute_category_targets(total_images)
    rows = []
    idx = start_idx
    for cat, count in targets.items():
        for _ in range(count):
            rows.append(
                {
                    "image_id": f"img_{idx:06d}",
                    "filepath": f"data/raw/{cat}/img_{idx:06d}.jpg",
                    "category": cat,
                    "width": "512",
                    "height": "512",
                    "phase": "1" if start_idx == 0 else "2",
                }
            )
            idx += 1
    return rows


def test_category_targets_match_proposal_ratios():
    targets = compute_category_targets(5000)
    assert targets == {
        "natural_landscapes": 1250,
        "animals": 1000,
        "people": 1000,
        "buildings_urban": 1000,
        "everyday_objects": 750,
    }
    assert sum(targets.values()) == 5000


def test_grayscale_and_resolution_validation(tmp_path: Path):
    # Grayscale image must fail color check
    gray = np.full((256, 256, 3), 120, dtype=np.uint8)
    assert not is_color_image_array(gray)

    # Vivid color image must pass
    color = np.zeros((256, 256, 3), dtype=np.uint8)
    color[..., 0] = 220
    color[..., 1] = 80
    color[..., 2] = 40
    assert is_color_image_array(color)

    gray_path = tmp_path / "gray.png"
    Image.fromarray(gray).save(gray_path)
    res_gray = validate_image_file(gray_path, min_size=128)
    assert not res_gray.valid
    assert res_gray.reason == "grayscale_or_low_chroma"

    small_path = tmp_path / "small.png"
    Image.fromarray(color[:64, :64]).save(small_path)
    res_small = validate_image_file(small_path, min_size=128)
    assert not res_small.valid
    assert "too_small" in res_small.reason

    good_path = tmp_path / "good.png"
    Image.fromarray(color).save(good_path)
    res_good = validate_image_file(good_path, min_size=128)
    assert res_good.valid
    assert (res_good.width, res_good.height) == (256, 256)


def test_phase1_stratified_splits_exact_counts():
    catalog_5k = _make_synthetic_catalog(5000)
    splits = create_stratified_splits(catalog_5k, seed=42)
    validate_splits_integrity(splits)

    assert len(splits["train"]) == 4000
    assert len(splits["val"]) == 500
    assert len(splits["test"]) == 500

    # Verify every category retains 80 / 10 / 10 split inside each subset
    for cat in CATEGORY_SPECS:
        cat_tr = sum(1 for r in splits["train"] if r["category"] == cat)
        cat_va = sum(1 for r in splits["val"] if r["category"] == cat)
        cat_te = sum(1 for r in splits["test"] if r["category"] == cat)
        cat_tot = cat_tr + cat_va + cat_te
        assert cat_va == round(cat_tot * 0.10)
        assert cat_te == round(cat_tot * 0.10)
        assert cat_tr == cat_tot - cat_va - cat_te


def test_incremental_expansion_preserves_existing_splits_no_leakage():
    catalog_5k = _make_synthetic_catalog(5000, start_idx=0)
    splits_p1 = create_stratified_splits(catalog_5k, seed=42)

    p1_ids = {
        name: {r["image_id"] for r in splits_p1[name]}
        for name in ("train", "val", "test")
    }

    # Expand to 15,000 images (5,000 existing + 10,000 new)
    catalog_15k = catalog_5k + _make_synthetic_catalog(10000, start_idx=5000)
    splits_p2 = create_stratified_splits(catalog_15k, existing_splits=splits_p1, seed=42)
    validate_splits_integrity(splits_p2)

    assert len(splits_p2["train"]) == 12000
    assert len(splits_p2["val"]) == 1500
    assert len(splits_p2["test"]) == 1500

    # All Phase 1 IDs must remain in their exact original split
    for name in ("train", "val", "test"):
        p2_ids = {r["image_id"] for r in splits_p2[name]}
        assert p1_ids[name].issubset(p2_ids)


@pytest.mark.parametrize("phase,expected_size", [(1, 128), (2, 256)])
def test_colorization_dataset_shapes_and_ranges(tmp_path: Path, phase: int, expected_size: int):
    rng = np.random.default_rng(10 + phase)
    rows = []
    for idx, cat in enumerate(CATEGORY_SPECS.keys()):
        img_arr = rng.integers(0, 256, size=(300, 340, 3), dtype=np.uint8)
        img_path = tmp_path / f"{cat}_{idx}.png"
        Image.fromarray(img_arr).save(img_path)
        rows.append(
            {
                "image_id": f"id_{idx}",
                "filepath": str(img_path),
                "category": cat,
                "width": "340",
                "height": "300",
                "phase": str(phase),
            }
        )

    manifest = tmp_path / "train.csv"
    from src.data.prepare_splits import write_csv_rows

    write_csv_rows(manifest, rows)

    ds_train = ColorizationDataset(manifest, split="train", phase=phase)
    loader = DataLoader(ds_train, batch_size=2, shuffle=False)
    batch = next(iter(loader))

    assert batch["l"].shape == (2, 1, expected_size, expected_size)
    assert batch["ab"].shape == (2, 2, expected_size, expected_size)
    assert batch["l"].dtype == torch.float32
    assert batch["ab"].dtype == torch.float32
    assert batch["l"].min() >= -1.0 and batch["l"].max() <= 1.0
    assert batch["ab"].min() >= -1.0 and batch["ab"].max() <= 1.0

    # Validation split must be deterministic across repeated reads
    ds_val = ColorizationDataset(manifest, split="val", phase=phase)
    s1 = ds_val[0]
    s2 = ds_val[0]
    assert torch.equal(s1["l"], s2["l"])
    assert torch.equal(s1["ab"], s2["ab"])


def test_export_inspection_grid(tmp_path: Path):
    rows = []
    rng = np.random.default_rng(5)
    for idx, cat in enumerate(CATEGORY_SPECS.keys()):
        arr = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        p = tmp_path / f"{cat}_{idx}.png"
        Image.fromarray(arr).save(p)
        rows.append(
            {
                "image_id": f"id_{idx}",
                "filepath": str(p),
                "category": cat,
                "width": 128,
                "height": 128,
                "phase": 1,
            }
        )

    out_png = tmp_path / "inspection.png"
    saved = export_inspection_grid(rows, output_path=out_png, samples_per_category=2, seed=42)
    assert saved.exists()
    assert saved.stat().st_size > 0
