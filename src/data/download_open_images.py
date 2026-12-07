"""Selective dataset acquisition from Open Images V7 using FiftyOne.

Follows Section 2 of Project 2.17:
- Downloads targeted subsets via FiftyOne without downloading all of Open Images V7.
- Enforces the 5-category semantic distribution:
    * 25% natural_landscapes
    * 20% animals
    * 20% people
    * 20% buildings_urban
    * 15% everyday_objects
- Filters out corrupted, too-small, duplicate, and already-grayscale images.
- Supports incremental expansion (e.g., 5,000 -> 15,000 -> 30,000) while preserving
  existing catalog entries.
- Generates a visual contact sheet for manual sample inspection.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

from src.data.color_utils import rgb_to_lab_np

# Exact category distribution specified in Section 2 of the project proposal
CATEGORY_SPECS: Dict[str, Dict[str, object]] = {
    "natural_landscapes": {
        "ratio": 0.25,
        "description": "Forests, mountains, beaches, rivers, and other natural environments",
        "classes": [
            "Forest",
            "Mountain",
            "Beach",
            "River",
            "Waterfall",
            "Lake",
            "Tree",
            "Sea",
            "Ocean",
            "Desert",
            "Volcano",
            "Valley",
        ],
    },
    "animals": {
        "ratio": 0.20,
        "description": "Domestic animals, wildlife, birds, and other species",
        "classes": [
            "Dog",
            "Cat",
            "Bird",
            "Horse",
            "Cattle",
            "Sheep",
            "Bear",
            "Elephant",
            "Lion",
            "Tiger",
            "Deer",
            "Monkey",
            "Fish",
            "Duck",
            "Eagle",
            "Owl",
            "Fox",
            "Rabbit",
            "Zebra",
            "Giraffe",
        ],
    },
    "people": {
        "ratio": 0.20,
        "description": "Portraits, individuals, and groups of people in different contexts",
        "classes": [
            "Person",
            "Man",
            "Woman",
            "Boy",
            "Girl",
            "Human face",
            "Human body",
        ],
    },
    "buildings_urban": {
        "ratio": 0.20,
        "description": "Architecture, streets, cityscapes, and urban structures",
        "classes": [
            "Building",
            "House",
            "Skyscraper",
            "Tower",
            "Castle",
            "Bridge",
            "Street light",
            "Traffic light",
            "Fountain",
            "Window",
        ],
    },
    "everyday_objects": {
        "ratio": 0.15,
        "description": "Household items, food, furniture, and common daily activities",
        "classes": [
            "Food",
            "Table",
            "Chair",
            "Sofa",
            "Bed",
            "Furniture",
            "Tableware",
            "Coffee cup",
            "Bottle",
            "Book",
            "Laptop",
            "Fruit",
            "Cake",
            "Bread",
            "Pizza",
            "Bowl",
        ],
    },
}

CATALOG_FIELDNAMES = ["image_id", "filepath", "category", "width", "height", "phase"]


@dataclass
class ImageCheckResult:
    valid: bool
    reason: str
    width: int = 0
    height: int = 0


def compute_category_targets(total_images: int) -> Dict[str, int]:
    """Compute exact integer image counts per category summing to total_images."""
    if total_images <= 0:
        raise ValueError(f"total_images must be positive, got {total_images}.")

    targets: Dict[str, int] = {}
    allocated = 0
    categories = list(CATEGORY_SPECS.keys())
    for cat in categories[:-1]:
        count = int(round(total_images * float(CATEGORY_SPECS[cat]["ratio"])))
        targets[cat] = count
        allocated += count
    targets[categories[-1]] = total_images - allocated
    return targets


def is_color_image_array(
    rgb_uint8_or_float: np.ndarray,
    min_mean_chroma: float = 2.0,
    min_p95_chroma: float = 5.0,
) -> bool:
    """Return True if an RGB image has sufficient chrominance (not grayscale/B&W)."""
    lab = rgb_to_lab_np(rgb_uint8_or_float)
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    mean_chroma = float(np.mean(chroma))
    p95_chroma = float(np.percentile(chroma, 95))
    return mean_chroma >= min_mean_chroma and p95_chroma >= min_p95_chroma


def validate_image_file(
    path: Path,
    min_size: int = 128,
    min_mean_chroma: float = 2.0,
    min_p95_chroma: float = 5.0,
) -> ImageCheckResult:
    """Check readability, RGB mode, minimum spatial dimensions, and non-grayscale content."""
    try:
        with Image.open(path) as img:
            img.load()
            rgb_img = img.convert("RGB")
            width, height = rgb_img.size
            if min(width, height) < min_size:
                return ImageCheckResult(
                    valid=False,
                    reason=f"too_small ({width}x{height} < {min_size})",
                    width=width,
                    height=height,
                )
            # Downsample quickly for fast chroma check on large Open Images photos
            thumb = rgb_img.copy()
            thumb.thumbnail((256, 256))
            rgb_arr = np.asarray(thumb, dtype=np.uint8)
    except Exception as exc:
        return ImageCheckResult(valid=False, reason=f"corrupt ({exc})")

    if not is_color_image_array(
        rgb_arr,
        min_mean_chroma=min_mean_chroma,
        min_p95_chroma=min_p95_chroma,
    ):
        return ImageCheckResult(
            valid=False,
            reason="grayscale_or_low_chroma",
            width=width,
            height=height,
        )

    return ImageCheckResult(valid=True, reason="ok", width=width, height=height)


def load_existing_catalog(catalog_path: Path) -> List[Dict[str, str]]:
    """Load existing raw image catalog if present."""
    if not catalog_path.exists():
        return []
    with catalog_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def save_catalog(catalog_path: Path, rows: Sequence[Dict[str, object]]) -> None:
    """Persist catalog manifest CSV sorted deterministically by image_id."""
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(rows, key=lambda r: (str(r["category"]), str(r["image_id"])))
    with catalog_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CATALOG_FIELDNAMES)
        writer.writeheader()
        for row in sorted_rows:
            writer.writerow({k: row[k] for k in CATALOG_FIELDNAMES})


def _filter_valid_open_images_classes(candidate_classes: Sequence[str]) -> List[str]:
    """Keep candidate class names recognized by FiftyOne's Open Images V7 metadata."""
    try:
        import fiftyone.utils.openimages as fouo

        valid_set = set(fouo.get_classes(version="v7"))
        filtered = [c for c in candidate_classes if c in valid_set]
        return filtered if filtered else list(candidate_classes)
    except Exception:
        return list(candidate_classes)


def download_category_from_fiftyone(
    category: str,
    needed_count: int,
    raw_dir: Path,
    seen_ids: Set[str],
    phase: int,
    min_size: int = 128,
    fo_split: str = "train",
    oversample_factor: float = 1.4,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Download and validate up to `needed_count` unique color images for a category."""
    if needed_count <= 0:
        return []

    import fiftyone as fo
    import fiftyone.zoo as foz

    spec = CATEGORY_SPECS[category]
    classes = _filter_valid_open_images_classes(list(spec["classes"]))  # type: ignore[arg-type]

    cat_dir = raw_dir / category
    cat_dir.mkdir(parents=True, exist_ok=True)

    collected: List[Dict[str, object]] = []
    attempt = 0
    # Pull with moderate oversampling to account for grayscale/duplicate/corrupt rejections
    current_max_samples = max(int(needed_count * oversample_factor), needed_count + 50)

    while len(collected) < needed_count and attempt < 3:
        attempt += 1
        dataset_name = f"oi_v7_{category}_p{phase}_a{attempt}"
        if fo.dataset_exists(dataset_name):
            fo.delete_dataset(dataset_name)

        print(
            f"[{category}] Downloading up to {current_max_samples} candidates "
            f"(need {needed_count - len(collected)} more, attempt {attempt})..."
        )
        fo_dataset = foz.load_zoo_dataset(
            "open-images-v7",
            split=fo_split,
            label_types=["detections", "classifications"],
            classes=classes,
            max_samples=current_max_samples,
            shuffle=True,
            seed=seed + attempt,
            dataset_name=dataset_name,
        )

        for sample in fo_dataset:
            if len(collected) >= needed_count:
                break

            src_path = Path(sample.filepath)
            image_id = src_path.stem
            if image_id in seen_ids:
                continue

            check = validate_image_file(src_path, min_size=min_size)
            if not check.valid:
                continue

            dst_path = cat_dir / f"{image_id}{src_path.suffix.lower() or '.jpg'}"
            if not dst_path.exists():
                shutil.copy2(src_path, dst_path)

            seen_ids.add(image_id)
            rel_path = dst_path.as_posix()
            collected.append(
                {
                    "image_id": image_id,
                    "filepath": rel_path,
                    "category": category,
                    "width": check.width,
                    "height": check.height,
                    "phase": phase,
                }
            )

        fo.delete_dataset(dataset_name)
        current_max_samples = int(current_max_samples * 1.6)

    print(f"[{category}] Collected {len(collected)}/{needed_count} valid images.")
    return collected


def export_inspection_grid(
    catalog_rows: Sequence[Dict[str, object]],
    output_path: Path,
    samples_per_category: int = 6,
    seed: int = 42,
) -> Path:
    """Create a contact sheet sampling each category for manual visual inspection."""
    import matplotlib.pyplot as plt

    rng = random.Random(seed)
    categories = list(CATEGORY_SPECS.keys())

    fig, axes = plt.subplots(
        len(categories),
        samples_per_category,
        figsize=(samples_per_category * 2.4, len(categories) * 2.4),
    )
    if len(categories) == 1:
        axes = [axes]

    for row_idx, cat in enumerate(categories):
        cat_rows = [r for r in catalog_rows if str(r["category"]) == cat]
        chosen = rng.sample(cat_rows, min(samples_per_category, len(cat_rows)))

        for col_idx in range(samples_per_category):
            ax = axes[row_idx][col_idx]
            ax.axis("off")
            if col_idx < len(chosen):
                item = chosen[col_idx]
                with Image.open(str(item["filepath"])) as img:
                    ax.imshow(img.convert("RGB"))
                if col_idx == 0:
                    ax.set_title(f"{cat}\n({item['width']}x{item['height']})", fontsize=9, loc="left")
                else:
                    ax.set_title(f"{item['width']}x{item['height']}", fontsize=8)
            elif col_idx == 0:
                ax.set_title(f"{cat} (0 samples)", fontsize=9, loc="left")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download balanced Open Images V7 subset via FiftyOne."
    )
    parser.add_argument(
        "--total-images",
        type=int,
        default=5000,
        help="Target total dataset size (5000 for Phase 1; 15000-30000 for Phase 2).",
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=1,
        choices=[1, 2],
        help="Training phase tag stored in catalog.csv.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory where validated images and catalog.csv are stored.",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=128,
        help="Minimum height/width in pixels (use 128 for Phase 1, or 256 if pre-filtering for Phase 2).",
    )
    parser.add_argument(
        "--fo-split",
        type=str,
        default="train",
        choices=["train", "validation", "test"],
        help="Open Images V7 upstream split to query with FiftyOne.",
    )
    parser.add_argument(
        "--inspect-samples",
        type=int,
        default=6,
        help="Number of random samples per category for the manual inspection grid (0 to skip).",
    )
    parser.add_argument(
        "--inspection-output",
        type=Path,
        default=Path("outputs/inspection_samples.png"),
        help="Output path for the category inspection contact sheet.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog_path = args.raw_dir / "catalog.csv"

    existing_rows = load_existing_catalog(catalog_path)
    seen_ids: Set[str] = {row["image_id"] for row in existing_rows}

    targets = compute_category_targets(args.total_images)
    existing_counts = {
        cat: sum(1 for r in existing_rows if r["category"] == cat)
        for cat in CATEGORY_SPECS
    }

    print("Target category distribution:")
    for cat, target in targets.items():
        print(f"  - {cat}: {existing_counts[cat]} existing / {target} target")

    all_rows: List[Dict[str, object]] = list(existing_rows)
    for cat, target in targets.items():
        missing = max(0, target - existing_counts[cat])
        if missing == 0:
            print(f"[{cat}] Target already satisfied ({existing_counts[cat]}/{target}).")
            continue
        new_rows = download_category_from_fiftyone(
            category=cat,
            needed_count=missing,
            raw_dir=args.raw_dir,
            seen_ids=seen_ids,
            phase=args.phase,
            min_size=args.min_size,
            fo_split=args.fo_split,
            seed=args.seed,
        )
        all_rows.extend(new_rows)

    save_catalog(catalog_path, all_rows)
    print(f"Saved {len(all_rows)} total images to {catalog_path}.")

    if args.inspect_samples > 0 and all_rows:
        out_img = export_inspection_grid(
            all_rows,
            output_path=args.inspection_output,
            samples_per_category=args.inspect_samples,
            seed=args.seed,
        )
        print(f"Saved manual inspection contact sheet to {out_img}.")


if __name__ == "__main__":
    main()
