from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from coarse_dataset import COARSE_CATEGORIES, collect_coarse_samples, stratified_split
from predict_coarse import MODEL_SPECS, CoarseRouterEfficientNet, CoarseRouterResNet

THIS_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = THIS_DIR / "model" / "coarse_router"


class CoarseImageDataset(Dataset):
    def __init__(
        self,
        samples: List[Tuple[str, str]],
        class_to_idx: Dict[str, int],
        transform,
    ):
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, category = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.class_to_idx[category]


def resolve_device(requested: str, require_gpu: bool) -> torch.device:
    requested = requested.lower().strip()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"

    if requested == "cuda":
        if not torch.cuda.is_available():
            if require_gpu:
                print(
                    "ERROR: CUDA is not available. Install PyTorch with GPU support, e.g.\n"
                    "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124",
                    file=sys.stderr,
                )
                sys.exit(1)
            print("WARNING: CUDA not available, falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")

    if requested == "cpu":
        if require_gpu:
            print("ERROR: --require-gpu was set but --device cpu was requested.", file=sys.stderr)
            sys.exit(1)
        return torch.device("cpu")

    raise ValueError(f"Unknown device: {requested}. Use cuda, cpu, or auto.")


def train_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None and device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return running_loss / max(len(loader), 1), correct / max(total, 1)


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return running_loss / max(len(loader), 1), correct / max(total, 1)


def train_backbone(
    *,
    model_key: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    use_amp: bool,
    output_dir: Path,
    class_to_idx: Dict[str, int],
) -> Tuple[float, float, Path]:
    weights_file = MODEL_SPECS[model_key]["weights_file"]
    best_path = output_dir / weights_file
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device.type == "cuda")

    best_val_acc = 0.0
    patience = 6
    stale = 0

    print(f"\n{'=' * 60}\nTraining coarse router: {model_key}\n{'=' * 60}")

    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()
        print(
            f"[{model_key}] Epoch {epoch + 1}/{epochs} | "
            f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            stale = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "val_acc": val_acc,
                    "class_indices": class_to_idx,
                    "backbone": model_key,
                },
                best_path,
            )
            print(f"  Saved {weights_file} (val_acc={val_acc:.4f})")
        else:
            stale += 1
            if stale >= patience:
                print("  Early stopping.")
                break

    if not best_path.is_file():
        raise RuntimeError(f"No checkpoint saved for {model_key}")

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, test_acc = validate(model, test_loader, criterion, device)
    print(f"[{model_key}] Best val acc: {best_val_acc:.4f} | Test acc: {test_acc:.4f}")
    return best_val_acc, test_acc, best_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train coarse router (all_equipment mode only)"
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=None, help="Default: 64 on GPU, 16 on CPU")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap per category")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "auto"],
        help="Training device (default: cuda)",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Exit with error if CUDA is not available",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader workers (default: 4 on GPU/Linux, 0 on Windows)",
    )
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision on GPU")
    parser.add_argument(
        "--models",
        type=str,
        default="both",
        choices=["both", "resnet50", "efficientnet"],
        help="Which backbones to train (default: both)",
    )
    args = parser.parse_args()

    device = resolve_device(args.device, args.require_gpu)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU: {gpu_name}")
        print(f"CUDA version: {torch.version.cuda}")

    batch_size = args.batch_size or (64 if device.type == "cuda" else 16)
    if args.num_workers is not None:
        num_workers = args.num_workers
    elif platform.system() == "Windows":
        num_workers = 0
    else:
        num_workers = 4 if device.type == "cuda" else 0

    pin_memory = device.type == "cuda"
    use_amp = device.type == "cuda" and not args.no_amp

    torch.manual_seed(42)
    np.random.seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    print(f"Device: {device} | batch_size={batch_size} | amp={use_amp} | workers={num_workers}")

    samples = collect_coarse_samples(THIS_DIR, max_per_class=args.max_per_class)
    train_samples, val_samples, test_samples = stratified_split(samples)
    print(f"Samples: train={len(train_samples)} val={len(val_samples)} test={len(test_samples)}")

    class_to_idx = {name: idx for idx, name in enumerate(COARSE_CATEGORIES)}
    num_classes = len(class_to_idx)

    train_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(
        CoarseImageDataset(train_samples, class_to_idx, train_transform),
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        CoarseImageDataset(val_samples, class_to_idx, eval_transform),
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        CoarseImageDataset(test_samples, class_to_idx, eval_transform),
        shuffle=False,
        **loader_kwargs,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "class_indices.json", "w", encoding="utf-8") as handle:
        json.dump(class_to_idx, handle, indent=2, ensure_ascii=False)

    if args.models == "both":
        model_keys = ["resnet50", "efficientnet"]
    elif args.models == "resnet50":
        model_keys = ["resnet50"]
    else:
        model_keys = ["efficientnet"]

    backbone_classes = {
        "resnet50": CoarseRouterResNet,
        "efficientnet": CoarseRouterEfficientNet,
    }

    saved_paths: List[Path] = []
    for model_key in model_keys:
        model = backbone_classes[model_key](num_classes=num_classes, pretrained=True).to(device)
        _, _, path = train_backbone(
            model_key=model_key,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            use_amp=use_amp,
            output_dir=OUTPUT_DIR,
            class_to_idx=class_to_idx,
        )
        saved_paths.append(path)

    print(f"\nSaved {len(saved_paths)} coarse router model(s):")
    for path in saved_paths:
        print(f"  - {path}")
    print("\nRestart backend — all_equipment mode averages ResNet50 + EfficientNet when both exist.")


if __name__ == "__main__":
    main()
