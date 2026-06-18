"""
Build coarse (7-class) equipment dataset samples from existing category folders.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

COARSE_CATEGORIES: Tuple[str, ...] = (
    "tank",
    "apc",
    "bmp",
    "artillery",
    "aircraft",
    "helicopters",
    "drones",
)

TANK_FOLDER_NAMES = frozenset({"T64", "T72", "T80", "Leopard2", "Abrams"})
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def collect_coarse_samples(
    ml_model_dir: Path,
    *,
    max_per_class: int | None = None,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """
    Return list of (image_path, category) from dataset/dataset layout.
    """
    dataset_root = ml_model_dir / "dataset" / "dataset"
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    by_category: Dict[str, List[str]] = {cat: [] for cat in COARSE_CATEGORIES}

    for entry in sorted(dataset_root.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name in TANK_FOLDER_NAMES:
            category = "tank"
        elif entry.name in COARSE_CATEGORIES:
            category = entry.name
        else:
            continue

        for image_path in entry.rglob("*"):
            if _is_image(image_path):
                by_category[category].append(str(image_path.resolve()))

    rng = random.Random(seed)
    samples: List[Tuple[str, str]] = []
    for category in COARSE_CATEGORIES:
        paths = by_category[category]
        if not paths:
            continue
        rng.shuffle(paths)
        if max_per_class is not None:
            paths = paths[:max_per_class]
        samples.extend((path, category) for path in paths)

    rng.shuffle(samples)
    return samples


def stratified_split(
    samples: List[Tuple[str, str]],
    *,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    by_category: Dict[str, List[str]] = {cat: [] for cat in COARSE_CATEGORIES}
    for path, category in samples:
        by_category[category].append(path)

    rng = random.Random(seed)
    train: List[Tuple[str, str]] = []
    val: List[Tuple[str, str]] = []
    test: List[Tuple[str, str]] = []

    for category, paths in by_category.items():
        if not paths:
            continue
        rng.shuffle(paths)
        n = len(paths)
        test_n = max(1, int(round(n * test_ratio)))
        val_n = max(1, int(round(n * val_ratio)))
        train_n = max(1, n - val_n - test_n)
        if train_n + val_n + test_n > n:
            train_n = max(1, n - val_n - test_n)

        train_paths = paths[:train_n]
        val_paths = paths[train_n : train_n + val_n]
        test_paths = paths[train_n + val_n : train_n + val_n + test_n]

        train.extend((path, category) for path in train_paths)
        val.extend((path, category) for path in val_paths)
        test.extend((path, category) for path in test_paths)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test
