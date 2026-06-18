import json
import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    resnet50,
)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))


class TankResNet(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        self.backbone = (
            resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            if pretrained
            else resnet50(weights=None)
        )
        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False

        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


class TankEfficientNet(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        self.backbone = (
            efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            if pretrained
            else efficientnet_b0(weights=None)
        )
        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False

        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    return running_loss / len(train_loader), correct / total


def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return running_loss / len(val_loader), correct / total


def plot_history(history: Dict[str, list], title_prefix: str, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history["accuracy"], label="Train Accuracy", linewidth=2)
    axes[0].plot(history["val_accuracy"], label="Val Accuracy", linewidth=2)
    axes[0].set_title(f"{title_prefix} Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(history["loss"], label="Train Loss", linewidth=2)
    axes[1].plot(history["val_loss"], label="Val Loss", linewidth=2)
    axes[1].set_title(f"{title_prefix} Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(model, data_loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(predicted.cpu().numpy().tolist())
    return y_true, y_pred


def save_classification_report_files(
    y_true,
    y_pred,
    class_indices: Dict[str, int],
    model_name: str,
    category_name: str,
    out_dir: str,
) -> None:
    idx_to_class = {idx: name for name, idx in class_indices.items()}
    labels = sorted(idx_to_class.keys())
    target_names = [idx_to_class[i] for i in labels]

    report_text = classification_report(
        y_true, y_pred, labels=labels, target_names=target_names, digits=4, zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)

    txt_path = os.path.join(out_dir, f"{model_name}_classification_report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report_text)
        f.write(f"\nAccuracy: {acc:.4f} ({acc*100:.2f}%)\n")

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).T
    report_df = report_df.round(4)

    fig, ax = plt.subplots(figsize=(12, max(4, len(report_df) * 0.45)))
    ax.axis("off")
    table = ax.table(
        cellText=report_df.values,
        rowLabels=report_df.index,
        colLabels=report_df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.2)
    ax.set_title(
        f"{category_name} - {model_name} classification report\nAccuracy: {acc*100:.2f}%",
        fontsize=12,
        pad=16,
    )
    fig.tight_layout()
    png_path = os.path.join(out_dir, f"{model_name}_classification_report.png")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_files(
    y_true,
    y_pred,
    class_indices: Dict[str, int],
    model_name: str,
    category_name: str,
    out_dir: str,
) -> None:
    idx_to_class = {idx: name for name, idx in class_indices.items()}
    labels = sorted(idx_to_class.keys())
    class_names = [idx_to_class[i] for i in labels]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    # Save raw confusion matrix values to CSV for reproducibility.
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(os.path.join(out_dir, f"{model_name}_confusion_matrix.csv"), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    im0 = axes[0].imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    axes[0].set_title(f"{category_name} - {model_name}\nConfusion Matrix (counts)")
    axes[0].set_xticks(np.arange(len(class_names)))
    axes[0].set_yticks(np.arange(len(class_names)))
    axes[0].set_xticklabels(class_names, rotation=45, ha="right")
    axes[0].set_yticklabels(class_names)
    axes[0].set_ylabel("True label")
    axes[0].set_xlabel("Predicted label")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Greens, vmin=0, vmax=1)
    axes[1].set_title(f"{category_name} - {model_name}\nConfusion Matrix (normalized)")
    axes[1].set_xticks(np.arange(len(class_names)))
    axes[1].set_yticks(np.arange(len(class_names)))
    axes[1].set_xticklabels(class_names, rotation=45, ha="right")
    axes[1].set_yticklabels(class_names)
    axes[1].set_ylabel("True label")
    axes[1].set_xlabel("Predicted label")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(
        os.path.join(out_dir, f"{model_name}_confusion_matrix.png"),
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def create_loaders(
    category_dir: str,
    batch_size: int,
    img_size: Tuple[int, int],
    val_split: float,
    test_split: float,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int], int]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0)),
            transforms.RandomRotation(12),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=8, translate=(0.08, 0.08), shear=8, scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    base_dataset = datasets.ImageFolder(root=category_dir, transform=None)
    class_indices = base_dataset.class_to_idx
    targets = [target for _, target in base_dataset.samples]

    rng = np.random.default_rng(42)
    train_indices = []
    val_indices = []
    test_indices = []

    # Stratified split per class: keep class balance in each split.
    for class_idx in sorted(set(targets)):
        class_sample_indices = [i for i, t in enumerate(targets) if t == class_idx]
        rng.shuffle(class_sample_indices)
        n = len(class_sample_indices)

        if n < 3:
            raise ValueError(
                f"Class with index {class_idx} in {category_dir} has only {n} images. "
                "Need at least 3 images per class for train/val/test split."
            )

        test_n = max(1, int(round(n * test_split)))
        val_n = max(1, int(round(n * val_split)))
        train_n = n - val_n - test_n

        if train_n < 1:
            train_n = 1
            if val_n > test_n:
                val_n -= 1
            else:
                test_n -= 1

        class_train = class_sample_indices[:train_n]
        class_val = class_sample_indices[train_n : train_n + val_n]
        class_test = class_sample_indices[train_n + val_n : train_n + val_n + test_n]

        train_indices.extend(class_train)
        val_indices.extend(class_val)
        test_indices.extend(class_test)

    train_dataset = datasets.ImageFolder(root=category_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=category_dir, transform=eval_transform)
    test_dataset = datasets.ImageFolder(root=category_dir, transform=eval_transform)

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)
    test_subset = Subset(test_dataset, test_indices)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, class_indices, len(class_indices)


def build_weighted_criterion(
    train_loader: DataLoader,
    num_classes: int,
    label_smoothing: float,
    device: torch.device,
) -> nn.Module:
    class_counts = np.zeros(num_classes, dtype=np.float32)
    subset = train_loader.dataset
    base_dataset = subset.dataset
    for idx in subset.indices:
        _, class_idx = base_dataset.samples[idx]
        class_counts[class_idx] += 1.0

    class_counts[class_counts == 0.0] = 1.0
    class_weights = class_counts.sum() / (num_classes * class_counts)
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)

    return nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=label_smoothing if label_smoothing > 0 else 0.0,
    )


def unfreeze_for_finetuning(model: nn.Module, model_name: str, epoch: int) -> None:
    if model_name == "resnet50":
        backbone_params = list(model.backbone.parameters())
    else:
        backbone_params = list(model.backbone.parameters())

    if epoch == 12:
        for param in backbone_params[-80:]:
            param.requires_grad = True
        print("Unfroze late backbone layers.")
    elif epoch == 24:
        for param in backbone_params[-180:]:
            param.requires_grad = True
        print("Unfroze deeper backbone layers.")
    elif epoch == 36:
        for param in backbone_params:
            param.requires_grad = True
        print("Unfroze full backbone.")


def run_training_for_category(
    category_name: str,
    data_root: str = "dataset/dataset",
    output_root: str = "model_flat",
    epochs: int = 40,
    batch_size: int = 16,
    learning_rate: float = 2e-4,
    weight_decay: float = 1e-3,
    label_smoothing: float = 0.05,
    val_split: float = 0.15,
    test_split: float = 0.15,
    early_stopping_patience: int = 22,
    overfit_gap_threshold: float = 0.30,
    overfit_patience: int = 10,
    significant_val_improvement: float = 0.015,
    plateau_patience: int = 8,
):
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Torch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Torch CUDA build: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(
            "GPU is not used. Most likely current interpreter has CPU-only PyTorch build."
        )

    root_candidates = []
    if os.path.isabs(data_root):
        root_candidates.append(data_root)
    else:
        root_candidates.extend(
            [
                os.path.join(os.getcwd(), data_root),
                os.path.join(THIS_DIR, data_root),
                os.path.join(THIS_DIR, "dataset", "dataset"),
                os.path.join(THIS_DIR, "dataset"),
            ]
        )

    category_dir = None
    for root in root_candidates:
        candidate = os.path.normpath(os.path.join(root, category_name))
        if os.path.exists(candidate):
            category_dir = candidate
            break

    if category_dir is None:
        searched = "\n".join([os.path.normpath(os.path.join(r, category_name)) for r in root_candidates])
        raise FileNotFoundError(
            f"Category dataset not found for '{category_name}'.\nSearched:\n{searched}"
        )

    os.makedirs(output_root, exist_ok=True)
    out_dir = os.path.join(output_root, category_name)
    results_dir = os.path.join(out_dir, "results")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    train_loader, val_loader, test_loader, class_indices, num_classes = create_loaders(
        category_dir=category_dir,
        batch_size=batch_size,
        img_size=(224, 224),
        val_split=val_split,
        test_split=test_split,
    )
    print(
        f"Split sizes -> train: {len(train_loader.dataset)}, "
        f"val: {len(val_loader.dataset)}, test: {len(test_loader.dataset)}"
    )

    with open(os.path.join(out_dir, "class_indices.json"), "w", encoding="utf-8") as f:
        json.dump(class_indices, f, indent=2, ensure_ascii=False)

    models = {
        "resnet50": TankResNet(num_classes=num_classes, pretrained=True).to(device),
        "efficientnet_b0": TankEfficientNet(num_classes=num_classes, pretrained=True).to(device),
    }

    for model_name, model in models.items():
        print(f"\nTraining {model_name} for category: {category_name}")
        criterion = build_weighted_criterion(
            train_loader=train_loader,
            num_classes=num_classes,
            label_smoothing=label_smoothing,
            device=device,
        )
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2, eta_min=1e-7)

        history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
        best_val_acc = 0.0
        best_val_loss = float("inf")
        best_epoch = -1
        best_path = os.path.join(out_dir, f"{model_name}_best.pth")
        epochs_without_improvement = 0
        overfit_streak = 0
        epochs_without_significant_improvement = 0

        for epoch in range(epochs):
            unfreeze_for_finetuning(model, model_name, epoch)
            if epoch in (12, 24, 36):
                for group in optimizer.param_groups:
                    group["lr"] *= 0.7
                print(
                    f"Reduced LR after unfreezing. Current LR: {optimizer.param_groups[0]['lr']:.8f}"
                )
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = validate(model, val_loader, criterion, device)

            history["loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["accuracy"].append(train_acc)
            history["val_accuracy"].append(val_acc)

            scheduler.step()
            acc_gap = train_acc - val_acc
            print(
                f"Epoch [{epoch+1}/{epochs}] | "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, "
                f"Gap: {acc_gap:.4f}"
            )

            if len(history["accuracy"]) >= 5:
                train_acc_ma = float(np.mean(history["accuracy"][-5:]))
                val_acc_ma = float(np.mean(history["val_accuracy"][-5:]))
                ma_gap = train_acc_ma - val_acc_ma
                if ma_gap > overfit_gap_threshold:
                    overfit_streak += 1
                    print(
                        f"Overfitting warning: moving gap={ma_gap:.4f} "
                        f"(threshold={overfit_gap_threshold:.4f}), streak={overfit_streak}"
                    )
                else:
                    overfit_streak = 0

                if overfit_streak >= overfit_patience:
                    print(
                        f"Early stop (overfitting): gap stayed above threshold "
                        f"for {overfit_patience} checks."
                    )
                    break

            if (val_acc > best_val_acc) or (
                abs(val_acc - best_val_acc) < 1e-9 and val_loss < best_val_loss
            ):
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_epoch = epoch + 1
                epochs_without_improvement = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_acc": val_acc,
                        "train_acc": train_acc,
                        "class_indices": class_indices,
                    },
                    best_path,
                )
                print(
                    f"Saved new best checkpoint at epoch {best_epoch} "
                    f"(val_acc={best_val_acc:.4f}, val_loss={best_val_loss:.4f})"
                )
                epochs_without_significant_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= early_stopping_patience:
                    print(
                        f"Early stopping for {model_name} at epoch {epoch+1}. "
                        f"Best val acc: {best_val_acc:.4f}"
                    )
                    break

            if val_acc + significant_val_improvement < best_val_acc:
                epochs_without_significant_improvement += 1
            else:
                epochs_without_significant_improvement = 0

            if epochs_without_significant_improvement >= plateau_patience:
                print(
                    f"Early stop (plateau): no significant val improvement "
                    f"(>={significant_val_improvement:.4f} to best) for {plateau_patience} epochs."
                )
                break

        plot_history(
            history=history,
            title_prefix=f"{category_name} - {model_name}",
            out_path=os.path.join(results_dir, f"{model_name}_training_history.png"),
        )

        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        y_true, y_pred = evaluate_model(model, test_loader, device)
        save_classification_report_files(
            y_true=y_true,
            y_pred=y_pred,
            class_indices=class_indices,
            model_name=model_name,
            category_name=category_name,
            out_dir=results_dir,
        )
        save_confusion_matrix_files(
            y_true=y_true,
            y_pred=y_pred,
            class_indices=class_indices,
            model_name=model_name,
            category_name=category_name,
            out_dir=results_dir,
        )
        test_acc = accuracy_score(y_true, y_pred)
        print(f"Best {model_name} val acc: {best_val_acc:.4f}")
        print(f"Best {model_name} epoch: {best_epoch}")
        print(f"Test {model_name} acc: {test_acc:.4f}")
        print(f"Saved model: {best_path}")
        print(f"Saved results: {results_dir}")

