import matplotlib
matplotlib.use("Agg")  # Fix for PyCharm: prevents tile cannot extend outside image

import os
import random
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

# ----------------------------
# CONFIG
# ----------------------------
DATASET_DIR = "dataset/dataset"   # шлях до твого датасету
GRID_ROWS = 4
GRID_COLS = 4
TOTAL_IMAGES = GRID_ROWS * GRID_COLS


# ----------------------------
# SAFE IMAGE OPEN
# ----------------------------
def safe_open_image(path, size=(256, 256)):
    """Безпечне відкриття зображення + ресайз"""
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail(size)
        return img
    except (UnidentifiedImageError, OSError, ValueError):
        print(f"[ERROR] Неможливо відкрити: {path}")
        return None


# ----------------------------
# COLLECT ALL IMAGES
# ----------------------------
def collect_all_images(root_dir):
    """
    Повертає список:
    [
        (main_class, mod, "path/to/image.jpg"),
        ...
    ]
    """
    collected = []

    for main_class in sorted(os.listdir(root_dir)):
        main_path = os.path.join(root_dir, main_class)
        if not os.path.isdir(main_path):
            continue

        for mod in sorted(os.listdir(main_path)):
            mod_path = os.path.join(main_path, mod)
            if not os.path.isdir(mod_path):
                continue

            for f in os.listdir(mod_path):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    collected.append((main_class, mod, os.path.join(mod_path, f)))

    return collected


# ----------------------------
# PLOT GRID 4×4
# ----------------------------
def plot_grid_4x4(samples):
    plt.figure(figsize=(12, 12))

    for i, (main_class, mod, img_path) in enumerate(samples, start=1):
        img = safe_open_image(img_path)
        if img is None:
            continue

        plt.subplot(GRID_ROWS, GRID_COLS, i)
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"{main_class}\n{mod}", fontsize=10)

    plt.tight_layout()

    try:
        plt.savefig("tank_examples_grid_4x4.png", dpi=300)
        print("✔ Збережено: tank_examples_grid_4x4.png")
    except Exception as e:
        print("Помилка при збереженні:", e)


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    print("Збір зображень...")
    all_images = collect_all_images(DATASET_DIR)

    if len(all_images) < TOTAL_IMAGES:
        print(f"❌ Замало зображень ({len(all_images)} знайдено). Потрібно мінімум {TOTAL_IMAGES}.")
    else:
        print(f"Знайдено {len(all_images)} зображень. Вибираю випадкові {TOTAL_IMAGES}...")
        chosen = random.sample(all_images, TOTAL_IMAGES)
        plot_grid_4x4(chosen)
        print("Готово!")
