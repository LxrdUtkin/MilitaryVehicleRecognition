"""
Приклади з датасету ml_model.

Показує структуру папок, статистику по класах і (опційно) сітку зображень.
Запуск з каталогу ml_model:

    python dataset_examples.py
    python dataset_examples.py --category T64
    python dataset_examples.py --grid --samples 8
"""

from __future__ import annotations

import argparse
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

from PIL import Image, UnidentifiedImageError

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = THIS_DIR / "dataset" / "dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Приклади очікуваної структури (якщо датасет ще не завантажений)
EXPECTED_STRUCTURE: Dict[str, List[str]] = {
    "T64": ["T-64A", "T-64B", "T-64BV", "T-64BM Bulat"],
    "T72": ["T-72A", "T-72B", "T-72BA", "T-72B3", "T-72M1"],
    "T80": ["T-80B", "T-80BV", "T-80U", "T-80BVM"],
    "Leopard2": ["Leopard 2A4", "Leopard 2A5", "Leopard 2A6", "Leopard 2A7"],
    "Abrams": ["M1 Abrams", "M1A1 Abrams", "M1A2 Abrams", "M1A2 SEPv3 Abrams"],
    "apc": ["BTR-80", "BTR-82A", "BTR-4", "M113", "Stryker"],
    "aircraft": ["example subclass folders"],
    "bmp": ["example subclass folders"],
    "artillery": ["example subclass folders"],
    "helicopters": ["example subclass folders"],
    "drones": ["example subclass folders"],
}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def collect_dataset_entries(root: Path) -> List[Tuple[str, str, Path]]:
    """Повертає список (category, subclass, image_path)."""
    entries: List[Tuple[str, str, Path]] = []
    if not root.exists():
        return entries

    for category_dir in sorted(root.iterdir()):
        if not category_dir.is_dir():
            continue
        for subclass_dir in sorted(category_dir.iterdir()):
            if not subclass_dir.is_dir():
                continue
            for img_path in sorted(subclass_dir.iterdir()):
                if img_path.is_file() and is_image_file(img_path):
                    entries.append((category_dir.name, subclass_dir.name, img_path))
    return entries


def build_stats(entries: List[Tuple[str, str, Path]]) -> Dict[str, Dict[str, int]]:
    stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for category, subclass, _ in entries:
        stats[category][subclass] += 1
    return stats


def print_dataset_summary(root: Path, entries: List[Tuple[str, str, Path]]) -> None:
    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"Root: {root}")
    print(f"Exists: {root.exists()}")
    print(f"Total images: {len(entries)}")

    if not entries:
        print("\nДатасет порожній або відсутній. Очікувана структура:")
        print("  dataset/dataset/<category>/<subclass>/*.jpg|png")
        print("\nПриклади категорій (з коду проєкту):")
        for cat, subclasses in list(EXPECTED_STRUCTURE.items())[:6]:
            preview = ", ".join(subclasses[:4])
            suffix = "..." if len(subclasses) > 4 else ""
            print(f"  - {cat}/  →  {preview}{suffix}")
        return

    stats = build_stats(entries)
    print(f"Categories: {len(stats)}")
    print("-" * 60)
    for category in sorted(stats):
        subclasses = stats[category]
        total = sum(subclasses.values())
        print(f"\n[{category}]  total={total}  subclasses={len(subclasses)}")
        for subclass, count in sorted(subclasses.items(), key=lambda x: (-x[1], x[0])):
            print(f"    {subclass}: {count}")


def print_sample_paths(
    entries: List[Tuple[str, str, Path]],
    per_category: int = 2,
    seed: int = 42,
) -> None:
    print("\n" + "=" * 60)
    print("SAMPLE PATHS (приклади файлів)")
    print("=" * 60)

    if not entries:
        print("Немає зображень для показу.")
        return

    rng = random.Random(seed)
    by_category: Dict[str, List[Tuple[str, str, Path]]] = defaultdict(list)
    for item in entries:
        by_category[item[0]].append(item)

    for category in sorted(by_category):
        pool = by_category[category][:]
        rng.shuffle(pool)
        chosen = pool[:per_category]
        print(f"\n--- {category} ---")
        for main_class, subclass, path in chosen:
            rel = path.relative_to(THIS_DIR) if path.is_relative_to(THIS_DIR) else path
            print(f"  category={main_class}  subclass={subclass}")
            print(f"  path={rel}")


def safe_open_image(path: Path, size: Tuple[int, int] = (256, 256)):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail(size)
        return img
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        print(f"[WARN] Cannot open {path}: {exc}")
        return None


def plot_samples_grid(
    entries: List[Tuple[str, str, Path]],
    n_samples: int,
    out_path: Path,
    seed: int = 42,
) -> None:
    if plt is None:
        print("[SKIP] matplotlib не встановлено — сітку не збережено.")
        return
    if len(entries) < 1:
        print("[SKIP] Немає зображень для сітки.")
        return

    rng = random.Random(seed)
    chosen = rng.sample(entries, min(n_samples, len(entries)))

    cols = 4
    rows = (len(chosen) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, (category, subclass, img_path) in zip(axes_flat, chosen):
        img = safe_open_image(img_path)
        if img is None:
            ax.axis("off")
            continue
        ax.imshow(img)
        ax.set_title(f"{category}\n{subclass}", fontsize=9)
        ax.axis("off")

    for ax in axes_flat[len(chosen) :]:
        ax.axis("off")

    fig.suptitle("Dataset examples (random samples)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[SAVED] Grid: {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Приклади з датасету ml_model")
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Шлях до dataset/dataset",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Фільтр за категорією (наприклад T64, apc)",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Зберегти PNG-сітку з випадковими зображеннями",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=8,
        help="Скільки зображень на сітку (за замовчуванням 8)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=THIS_DIR / "dataset_examples_grid.png",
        help="Файл для збереження сітки",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()

    entries = collect_dataset_entries(root)
    if args.category:
        entries = [e for e in entries if e[0].lower() == args.category.lower()]

    print_dataset_summary(root, entries)
    print_sample_paths(entries, per_category=2, seed=args.seed)

    if args.grid:
        plot_samples_grid(entries, args.samples, args.output.resolve(), seed=args.seed)


if __name__ == "__main__":
    main()
