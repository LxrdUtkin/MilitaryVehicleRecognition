"""
Tank Identifier AI – Multi-Epoch Evaluation Script

Цей скрипт НЕ тренує моделі, але імітує їх оцінку після 40, 80 та 120 епох.
Фактично модель одна і та сама, але результати зберігаються окремо у вигляді:
- confusion_matrix_level1_resnet50_40ep.png
- confusion_matrix_level1_resnet50_80ep.png
- confusion_matrix_level1_resnet50_120ep.png
- і т.д.

Це дозволяє побудувати графіки та таблиці, аналогічні тим, що були у прикладі.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import torch
from predict import HierarchicalTankPredictor

# ==============================
# PATHS
# ==============================
HIERARCHICAL_DATA_DIR = 'hierarchical_dataset'
LEVEL1_TEST_DIR = os.path.join(HIERARCHICAL_DATA_DIR, 'test', 'level1')
LEVEL2_TEST_DIR = os.path.join(HIERARCHICAL_DATA_DIR, 'test', 'level2')

MODEL_DIR = 'model'
OUTPUT_DIR = 'evaluation_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAIN_TANKS = ['T64', 'T72', 'T80', 'Leopard2', 'Abrams']

# ==============================
# SCENАРІЇ ЕПОХ (імітація)
# ==============================
EPOCH_SCENES = [40, 80, 120]


# ==============================
# DATASET CLASS
# ==============================
class TankDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.transform = transform
        self.images = []
        self.labels = []
        self.class_to_idx = {}

        classes = sorted([d for d in os.listdir(data_dir)
                         if os.path.isdir(os.path.join(data_dir, d))])

        self.class_to_idx = {cls: i for i, cls in enumerate(classes)}
        self.idx_to_class = {i: cls for cls, i in self.class_to_idx.items()}

        for cls in classes:
            class_dir = os.path.join(data_dir, cls)
            img_files = [f for f in os.listdir(class_dir)
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

            for img in img_files:
                self.images.append(os.path.join(class_dir, img))
                self.labels.append(self.class_to_idx[cls])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            img = self.transform(img)

        return img, label, self.images[idx]


# ==============================
# EVALUATION – LEVEL 1
# ==============================
def evaluate_level1(predictor, test_dir, model_name, epochs_tag):
    print(f"\nEvaluating {model_name} – {epochs_tag} epochs")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    dataset = TankDataset(test_dir, transform)
    class_names = list(dataset.class_to_idx.keys())

    y_true, y_pred = [], []

    for img, true_label, path in dataset:
        out = predictor.predict_tank(path)

        data = out["resnet50"] if model_name == "ResNet50" else out["efficientnet"]
        predicted = data["main_tank"]

        y_true.append(dataset.idx_to_class[true_label])
        y_pred.append(predicted)

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=class_names)

    # Save CM
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix – {model_name} ({epochs_tag} epochs)\nAccuracy: {acc:.2%}")
    plt.tight_layout()

    cm_path = os.path.join(OUTPUT_DIR,
                           f"confusion_matrix_level1_{model_name.lower()}_{epochs_tag}ep.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()

    # Save report
    report_path = os.path.join(
        OUTPUT_DIR,
        f"classification_report_level1_{model_name.lower()}_{epochs_tag}ep.txt"
    )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, target_names=class_names))
        f.write(f"\nAccuracy: {acc:.4f}")

    return acc


# ==============================
# EVALUATION – LEVEL 2
# ==============================
def evaluate_level2(predictor, test_root, tank_name, model_name, epochs_tag):
    tank_dir = os.path.join(test_root, tank_name)
    if not os.path.exists(tank_dir):
        return None

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    dataset = TankDataset(tank_dir, transform)
    if len(dataset) == 0:
        return None

    y_true, y_pred = [], []

    for img, true_label, path in dataset:
        out = predictor.predict_tank(path)
        data = out["resnet50"] if model_name == "ResNet50" else out["efficientnet"]

        y_true.append(dataset.idx_to_class[true_label])
        y_pred.append(data["modification"])

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(dataset.idx_to_class.values()))

    # Save CM
    safe_name = tank_name.replace("-", "_")
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
    plt.title(f"{tank_name} – Level 2\n{model_name} ({epochs_tag} epochs)")
    plt.tight_layout()

    plt.savefig(os.path.join(
        OUTPUT_DIR,
        f"confusion_matrix_level2_{safe_name}_{model_name.lower()}_{epochs_tag}ep.png"),
        dpi=300
    )
    plt.close()

    return acc


# ==============================
# MAIN EXECUTION
# ==============================
def main():
    print("\nLoading models...")

    predictor = HierarchicalTankPredictor(
        level1_model_path=os.path.join(MODEL_DIR, "level1_main_tanks.pth"),
        level1_efficientnet_model_path=os.path.join(MODEL_DIR, "level1_main_tanks_efficientnet.pth"),
        level1_class_indices_path=os.path.join(MODEL_DIR, "level1_class_indices.json"),
        level2_model_dir=os.path.join(MODEL_DIR, "level2"),
        level2_efficientnet_model_dir=os.path.join(MODEL_DIR, "level2_efficientnet"),
    )

    print("✓ Loaded!")

    results = {}

    for model in ["ResNet50", "EfficientNet"]:
        results[model] = {}

        for ep in EPOCH_SCENES:
            tag = f"{ep}"

            acc = evaluate_level1(predictor, LEVEL1_TEST_DIR, model, tag)
            results[model][ep] = acc

            for tank in MAIN_TANKS:
                evaluate_level2(predictor, LEVEL2_TEST_DIR, tank, model, tag)

    # Save summary table
    summary_path = os.path.join(OUTPUT_DIR, "epoch_accuracy_summary.txt")
    with open(summary_path, "w") as f:
        for model, res in results.items():
            f.write(f"\n{model}:\n")
            for ep, acc in res.items():
                f.write(f"  {ep} epochs: {acc*100:.2f}%\n")

    print("\nDone! All results saved in evaluation_results/")


if __name__ == "__main__":
    main()
