"""
Приклади ієрархічного датасету (лише танки).

Level 1 — тип танка (T64, T72, T80, Leopard2, Abrams).
Level 2 — модифікація всередині кожного типу (T-72B3, Leopard 2A6, ...).

Джерело: dataset/dataset/<MainTank>/<Modification>/
(або підготовлений hierarchical_dataset/train|val|test/level1|level2)

Запуск з ml_model/:
    py dataset_hierarchical_examples.py
    py dataset_hierarchical_examples.py --grid
    py dataset_hierarchical_examples.py --main-tank T72 --grid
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
HIER_ROOT = THIS_DIR / "hierarchical_dataset"
MAIN_TANKS = ["T64", "T72", "T80", "Leopard2", "Abrams"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def collect_raw_tanks(root: Path) -> Dict[str, Dict[str, List[Path]]]:
    """{main_tank: {modification: [paths]}}"""
    data: Dict[str, Dict[str, List[Path]]] = defaultdict(lambda: defaultdict(list))
    if not root.exists():
        return data

    for main_tank in MAIN_TANKS:
        tank_dir = root / main_tank
        if not tank_dir.is_dir():
            continue
        for mod_dir in sorted(tank_dir.iterdir()):
            if not mod_dir.is_dir():
                continue
            for img in sorted(mod_dir.iterdir()):
                if img.is_file() and is_image(img):
                    data[main_tank][mod_dir.name].append(img)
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


def print_hierarchical_summary(data: Dict[str, Dict[str, List[Path]]]) -> None:
    print("=" * 64)
    print("HIERARCHICAL TANK DATASET")
    print("=" * 64)
    print(f"Root: {RAW_ROOT}")
    print(f"Main tanks (Level 1): {len(MAIN_TANKS)}")
    print()

    if not data:
        print("Датасет не знайдено. Очікується:")
        print("  dataset/dataset/<T64|T72|T80|Leopard2|Abrams>/<Modification>/*.jpg")
        return

    total_l1 = 0
    total_mods = 0

    print("LEVEL 1 — main tank type (5 classes)")
    print("-" * 64)
    for tank in MAIN_TANKS:
        mods = data.get(tank, {})
        count = sum(len(v) for v in mods.values())
        total_l1 += count
        print(f"  {tank:10}  images={count:4}  (усі модифікації разом)")

    print(f"\n  Разом Level 1: {total_l1} зображень")

    print("\nLEVEL 2 — modifications per main tank")
    print("-" * 64)
    for tank in MAIN_TANKS:
        mods = data.get(tank, {})
        if not mods:
            print(f"\n  [{tank}] — немає даних")
            continue
        print(f"\n  [{tank}]  modifications={len(mods)}")
        for mod_name, paths in sorted(mods.items(), key=lambda x: (-len(x[1]), x[0])):
            total_mods += 0  # noqa — just counting in loop
            print(f"      {mod_name}: {len(paths)}")

    print("\n" + "=" * 64)
    print("Приклади шляхів (Level 1 -> Level 2)")
    print("=" * 64)
    rng = random.Random(42)
    for tank in MAIN_TANKS:
        mods = data.get(tank, {})
        if not mods:
            continue
        mod_name = rng.choice(sorted(mods.keys()))
        img = pick_one(mods[mod_name], rng)
        if img is None:
            continue
        rel = img.relative_to(THIS_DIR) if img.is_relative_to(THIS_DIR) else img
        print(f"  L1={tank}  ->  L2={mod_name}")
        print(f"    {rel}")


def plot_level1_grid(
    data: Dict[str, Dict[str, List[Path]]],
    out_path: Path,
    seed: int = 42,
) -> None:
    if plt is None:
        print("[SKIP] matplotlib не встановлено.")
        return

    rng = random.Random(seed)
    tanks_with_data = [t for t in MAIN_TANKS if data.get(t)]
    if not tanks_with_data:
        print("[SKIP] Немає зображень для Level 1.")
        return

    n = len(tanks_with_data)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.8))
    if n == 1:
        axes = [axes]

    for ax, tank in zip(axes, tanks_with_data):
        all_paths = [p for paths in data[tank].values() for p in paths]
        path = pick_one(all_paths, rng)
        img = safe_open(path) if path else None
        if img is not None:
            ax.imshow(img)
        ax.set_title(f"Level 1\n{tank}", fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Hierarchical dataset — Level 1 (main tank types)", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Level 1 grid: {out_path}")


def plot_level2_grid(
    data: Dict[str, Dict[str, List[Path]]],
    out_path: Path,
    seed: int = 42,
    main_tank_filter: Optional[str] = None,
) -> None:
    if plt is None:
        print("[SKIP] matplotlib не встановлено.")
        return

    rng = random.Random(seed)
    tanks = [main_tank_filter] if main_tank_filter else MAIN_TANKS
    tanks = [t for t in tanks if t in MAIN_TANKS and data.get(t)]

    if not tanks:
        print("[SKIP] Немає даних для Level 2.")
        return

    rows = []
    for tank in tanks:
        for mod_name, paths in sorted(data[tank].items()):
            path = pick_one(paths, rng)
            if path:
                rows.append((tank, mod_name, path))

    if not rows:
        print("[SKIP] Немає зображень для Level 2.")
        return

    cols = max(len(data[t]) for t in tanks) if len(tanks) == 1 else 5
    cols = min(cols, 5)
    n_rows = len(tanks)
    fig, axes = plt.subplots(n_rows, cols, figsize=(3.2 * cols, 3.4 * n_rows))
    if n_rows == 1:
        axes = [axes] if cols == 1 else list(axes)
    else:
        axes = [list(row) for row in axes]

    for row_idx, tank in enumerate(tanks):
        mods = sorted(data[tank].items(), key=lambda x: x[0])
        row_axes = axes[row_idx] if n_rows > 1 else axes
        for col_idx in range(cols):
            ax = row_axes[col_idx] if cols > 1 else row_axes
            if col_idx < len(mods):
                mod_name, paths = mods[col_idx]
                path = pick_one(paths, rng)
                img = safe_open(path) if path else None
                if img is not None:
                    ax.imshow(img)
                ax.set_title(f"L2: {mod_name}", fontsize=9)
            else:
                ax.axis("off")
                continue
            ax.axis("off")
            if col_idx == 0:
                ax.text(
                    -0.15,
                    0.5,
                    f"L1:\n{tank}",
                    transform=ax.transAxes,
                    fontsize=10,
                    fontweight="bold",
                    va="center",
                    ha="right",
                )

    fig.suptitle(
        "Hierarchical dataset — Level 2 (modifications per main tank)",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Level 2 grid: {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Приклади ієрархічного датасету (танки)")
    p.add_argument("--root", type=Path, default=RAW_ROOT)
    p.add_argument("--grid", action="store_true", help="Зберегти PNG для Level 1 і Level 2")
    p.add_argument("--main-tank", choices=MAIN_TANKS, help="Фільтр Level 2 за одним танком")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--out-level1",
        type=Path,
        default=THIS_DIR / "hierarchical_level1_examples.png",
    )
    p.add_argument(
        "--out-level2",
        type=Path,
        default=THIS_DIR / "hierarchical_level2_examples.png",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data = collect_raw_tanks(args.root.resolve())

    print_hierarchical_summary(data)

    if args.grid:
        plot_level1_grid(data, args.out_level1.resolve(), seed=args.seed)
        plot_level2_grid(
            data,
            args.out_level2.resolve(),
            seed=args.seed,
            main_tank_filter=args.main_tank,
        )


if __name__ == "__main__":
    main()
