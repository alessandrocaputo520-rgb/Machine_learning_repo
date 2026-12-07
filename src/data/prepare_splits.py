"""Generate fixed stratified train/val/test splits (80% / 10% / 10%).

Follows Section 2 & 4 of Project 2.17:
- Partitions the catalog into fixed 80% train / 10% val / 10% test splits,
  stratified across all 5 semantic categories.
- Phase 1 (5,000 images) produces exactly 4,000 / 500 / 500 splits.
- Supports incremental expansion (e.g., Phase 1 -> Phase 2) while preserving all
  existing split assignments so no validation or test sample ever leaks into train.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

SPLIT_NAMES = ("train", "val", "test")
SPLIT_FIELDNAMES = ["image_id", "filepath", "category", "width", "height", "phase"]


def read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_rows(csv_path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(rows, key=lambda r: (str(r["category"]), str(r["image_id"])))
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_FIELDNAMES)
        writer.writeheader()
        for row in sorted_rows:
            writer.writerow({k: row[k] for k in SPLIT_FIELDNAMES})


def _compute_split_targets(
    total_in_category: int,
    train_ratio: float,
    val_ratio: float,
) -> Tuple[int, int, int]:
    val_target = int(round(total_in_category * val_ratio))
    test_ratio = max(0.0, 1.0 - train_ratio - val_ratio)
    test_target = int(round(total_in_category * test_ratio))
    train_target = total_in_category - val_target - test_target
    return train_target, val_target, test_target


def create_stratified_splits(
    catalog_rows: Sequence[Dict[str, str]],
    existing_splits: Mapping[str, Sequence[Dict[str, str]]] | None = None,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, List[Dict[str, str]]]:
    """Build or incrementally extend stratified 80/10/10 splits without leakage."""
    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError(f"Invalid split ratios: train={train_ratio}, val={val_ratio}")

    catalog_by_id: Dict[str, Dict[str, str]] = {}
    for row in catalog_rows:
        img_id = str(row["image_id"])
        if img_id in catalog_by_id:
            raise ValueError(f"Duplicate image_id found in catalog: {img_id}")
        catalog_by_id[img_id] = dict(row)

    # Preserve existing split assignments verbatim
    assigned_split_by_id: Dict[str, str] = {}
    splits: Dict[str, List[Dict[str, str]]] = {name: [] for name in SPLIT_NAMES}
    if existing_splits:
        for split_name in SPLIT_NAMES:
            for row in existing_splits.get(split_name, []):
                img_id = str(row["image_id"])
                if img_id in assigned_split_by_id:
                    raise ValueError(
                        f"Leakage detected in existing splits: {img_id} appears in multiple splits."
                    )
                if img_id in catalog_by_id:
                    assigned_split_by_id[img_id] = split_name
                    splits[split_name].append(catalog_by_id[img_id])

    # Group all catalog rows by category
    by_category: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in catalog_by_id.values():
        by_category[str(row["category"])].append(row)

    rng = random.Random(seed)
    for category in sorted(by_category.keys()):
        cat_rows = by_category[category]
        existing_counts = {name: 0 for name in SPLIT_NAMES}
        unassigned: List[Dict[str, str]] = []

        for row in cat_rows:
            img_id = str(row["image_id"])
            if img_id in assigned_split_by_id:
                existing_counts[assigned_split_by_id[img_id]] += 1
            else:
                unassigned.append(row)

        if not unassigned:
            continue

        rng.shuffle(unassigned)
        train_target, val_target, test_target = _compute_split_targets(
            len(cat_rows), train_ratio=train_ratio, val_ratio=val_ratio
        )

        need_val = max(0, val_target - existing_counts["val"])
        need_test = max(0, test_target - existing_counts["test"])
        need_train = max(0, train_target - existing_counts["train"])

        # Allocate val and test first, then train, plus any rounding remainder
        val_new = unassigned[:need_val]
        test_new = unassigned[need_val : need_val + need_test]
        train_new = unassigned[need_val + need_test : need_val + need_test + need_train]

        remainder_start = need_val + need_test + need_train
        if remainder_start < len(unassigned):
            train_new.extend(unassigned[remainder_start:])

        splits["val"].extend(val_new)
        splits["test"].extend(test_new)
        splits["train"].extend(train_new)

    return splits


def validate_splits_integrity(splits: Mapping[str, Sequence[Mapping[str, str]]]) -> None:
    """Ensure train, val, and test have zero overlapping image_ids."""
    seen: Dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        for row in splits[split_name]:
            img_id = str(row["image_id"])
            if img_id in seen:
                raise AssertionError(
                    f"Data leakage: image_id={img_id} in both '{seen[img_id]}' and '{split_name}'."
                )
            seen[img_id] = split_name


def format_split_summary(splits: Mapping[str, Sequence[Mapping[str, str]]]) -> str:
    """Create a human-readable summary table of counts per split and category."""
    categories = sorted(
        {str(r["category"]) for name in SPLIT_NAMES for r in splits[name]}
    )
    total_all = sum(len(splits[name]) for name in SPLIT_NAMES)
    lines = [f"Split Summary (total={total_all}):"]
    header = f"{'Category':<24} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8} {'Share':>8}"
    lines.append(header)
    lines.append("-" * len(header))

    for cat in categories:
        tr = sum(1 for r in splits["train"] if r["category"] == cat)
        va = sum(1 for r in splits["val"] if r["category"] == cat)
        te = sum(1 for r in splits["test"] if r["category"] == cat)
        tot = tr + va + te
        share = (100.0 * tot / total_all) if total_all else 0.0
        lines.append(f"{cat:<24} {tr:>8} {va:>8} {te:>8} {tot:>8} {share:>7.1f}%")

    tr_all = len(splits["train"])
    va_all = len(splits["val"])
    te_all = len(splits["test"])
    lines.append("-" * len(header))
    lines.append(f"{'TOTAL':<24} {tr_all:>8} {va_all:>8} {te_all:>8} {total_all:>8} {100.0:>7.1f}%")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create or incrementally update fixed 80/10/10 stratified splits."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("data/raw/catalog.csv"),
        help="Path to raw catalog CSV generated by download_open_images.py.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/splits"),
        help="Directory where train.csv, val.csv, and test.csv are saved.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog_rows = read_csv_rows(args.catalog)
    if not catalog_rows:
        raise FileNotFoundError(f"Catalog CSV not found or empty: {args.catalog}")

    existing_splits = {
        name: read_csv_rows(args.splits_dir / f"{name}.csv")
        for name in SPLIT_NAMES
    }

    splits = create_stratified_splits(
        catalog_rows=catalog_rows,
        existing_splits=existing_splits,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    validate_splits_integrity(splits)

    for name in SPLIT_NAMES:
        out_path = args.splits_dir / f"{name}.csv"
        write_csv_rows(out_path, splits[name])

    print(format_split_summary(splits))
    print(f"Saved fixed split manifests to {args.splits_dir}.")


if __name__ == "__main__":
    main()
