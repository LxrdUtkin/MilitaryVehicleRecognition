"""
Приклади flat-датасету (вся техніка окрім танків).

Структура: dataset/dataset/<category>/<subclass>/*.jpg
Один рівень класифікації — без Level 1 / Level 2.

Категорії: aircraft, apc, artillery, bmp, drones, helicopters

Запуск з ml_model/:
    py dataset_flat_examples.py
    py dataset_flat_examples.py --grid
    py dataset_flat_examples.py --category apc --grid
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

from PIL import Image, UnidentifiedImageError

THIS_DIR = Path(__file__).resolve().parent
RAW_ROOT = THIS_DIR / "dataset" / "dataset"
# Танки — ієрархічний пайплайн, не flat
TANK_CATEGORIES = {"T64", "T72", "T80", "Leopard2", "Abrams"}
FLAT_CATEGORIES = ["aircraft", "apc", "artillery", "bmp", "drones", "helicopters"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def collect_flat(root: Path, category_filter: Optional[str] = None) -> Dict[str, Dict[str, List[Path]]]:
    """{category: {subclass: [paths]}} — лише flat-категорії."""
    data: Dict[str, Dict[str, List[Path]]] = defaultdict(lambda: defaultdict(list))
    if not root.exists():
        return data

    for cat_dir in sorted(root.iterdir()):
        if not cat_dir.is_dir():
            continue
        if cat_dir.name in TANK_CATEGORIES:
            continue
        if category_filter and cat_dir.name.lower() != category_filter.lower():
            continue
        if cat_dir.name not in FLAT_CATEGORIES and category_filter is None:
            # дозволити й інші папки, якщо з'являться
            pass

        for sub_dir in sorted(cat_dir.iterdir()):
            if not sub_dir.is_dir():
                continue
            for img in sorted(sub_dir.iterdir()):
                if img.is_file() and is_image(img):
                    data[cat_dir.name][sub_dir.name].append(img)
    return data


def pick_one(paths: List[Path], rng: random.Random) -> Optional[Path]:
    return rng.choice(paths) if paths else None


def safe_open(path: Path, size: Tuple[int, int] = (224, 224)):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail(size)
        return img
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        print(f"[WARN] {path}: {exc}")
        return None


def print_flat_summary(data: Dict[str, Dict[str, List[Path]]]) -> None:
    print("=" * 64)
    print("FLAT DATASET (non-tank military equipment)")
    print("=" * 64)
    print(f"Root: {RAW_ROOT}")
    print("Структура: <category>/<subclass>/image.jpg  (один рівень класів)")
    print(f"Категорії: {', '.join(FLAT_CATEGORIES)}")
    print()

    if not data:
        print("Датасет не знайдено. Очікується:")
        print("  dataset/dataset/<aircraft|apc|...>/<subclass>/*.jpg")
        return

    grand_total = 0
    for category in sorted(data.keys()):
        subclasses = data[category]
        total = sum(len(v) for v in subclasses.values())
        grand_total += total
        print(f"[{category}]  total={total}  classes={len(subclasses)}")
        for sub_name, paths in sorted(subclasses.items(), key=lambda x: (-len(x[1]), x[0])):
            print(f"    {sub_name}: {len(paths)}")
        print()

    print(f"Разом: {grand_total} зображень у {len(data)} категоріях")

    print("\n" + "=" * 64)
    print("Приклади шляхів (flat: category -> subclass)")
    print("=" * 64)
    rng = random.Random(42)
    for category in sorted(data.keys()):
        subs = data[category]
        sub_name = rng.choice(sorted(subs.keys()))
        img = pick_one(subs[sub_name], rng)
        if img is None:
            continue
        rel = img.relative_to(THIS_DIR) if img.is_relative_to(THIS_DIR) else img
        print(f"  category={category}  class={sub_name}")
        print(f"    {rel}")
        print()


def plot_overview_grid(
    data: Dict[str, Dict[str, List[Path]]],
    out_path: Path,
    samples_per_category: int = 4,
    seed: int = 42,
) -> None:
    """По одному рядку на категорію — випадкові підкласи."""
    if plt is None:
        print("[SKIP] matplotlib не встановлено.")
        return

    categories = sorted(data.keys())
    if not categories:
        print("[SKIP] Немає flat-даних.")
        return

    rng = random.Random(seed)
    n_rows = len(categories)
    n_cols = samples_per_category
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 3.0 * n_rows))
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else list(axes)
    else:
        axes = [list(row) for row in axes]

    for row_idx, category in enumerate(categories):
        subs = list(data[category].items())
        rng.shuffle(subs)
        chosen_subs = subs[:n_cols]
        row_axes = axes[row_idx] if n_rows > 1 else axes

        for col_idx in range(n_cols):
            ax = row_axes[col_idx] if n_cols > 1 else row_axes
            if col_idx < len(chosen_subs):
                sub_name, paths = chosen_subs[col_idx]
                path = pick_one(paths, rng)
                img = safe_open(path) if path else None
                if img is not None:
                    ax.imshow(img)
                ax.set_title(sub_name, fontsize=8)
            ax.axis("off")
            if col_idx == 0:
                ax.set_ylabel(category, fontsize=10, fontweight="bold", rotation=0, labelpad=48, va="center")

    fig.suptitle("Flat dataset — one level: category / subclass", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Overview grid: {out_path}")


def plot_category_grid(
    data: Dict[str, Dict[str, List[Path]]],
    category: str,
    out_path: Path,
    seed: int = 42,
) -> None:
    """Усі підкласи однієї категорії в одній сітці."""
    if plt is None:
        return
    subs = data.get(category, {})
    if not subs:
        print(f"[SKIP] Категорія '{category}' порожня.")
        return

    rng = random.Random(seed)
    items = sorted(subs.items(), key=lambda x: x[0])
    n = len(items)
    cols = min(5, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, (sub_name, paths) in zip(axes_flat, items):
        path = pick_one(paths, rng)
        img = safe_open(path) if path else None
        if img is not None:
            ax.imshow(img)
        ax.set_title(sub_name, fontsize=9)
        ax.axis("off")

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle(f"Flat dataset — {category} (all subclasses)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Category grid: {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Приклади flat-датасету (не танки)")
    p.add_argument("--root", type=Path, default=RAW_ROOT)
    p.add_argument("--category", choices=FLAT_CATEGORIES, help="Одна категорія")
    p.add_argument("--grid", action="store_true", help="Зберегти PNG-сітки")
    p.add_argument("--samples", type=int, default=4, help="Зображень на рядок (overview)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--out-overview",
        type=Path,
        default=THIS_DIR / "flat_dataset_overview.png",
    )
    p.add_argument(
        "--out-category",
        type=Path,
        default=None,
        help="Шлях для сітки однієї категорії (разом з --category)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data = collect_flat(args.root.resolve(), category_filter=args.category)

    print_flat_summary(data)

    if args.grid:
        if args.category:
            out = args.out_category or (THIS_DIR / f"flat_{args.category}_examples.png")
            plot_category_grid(data, args.category, out.resolve(), seed=args.seed)
        else:
            plot_overview_grid(
                data,
                args.out_overview.resolve(),
                samples_per_category=args.samples,
                seed=args.seed,
            )


if __name__ == "__main__":
    main()
