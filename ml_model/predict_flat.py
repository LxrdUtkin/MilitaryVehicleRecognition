import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights, efficientnet_b0, resnet50


class TankResNet(nn.Module):
    """ResNet50 head compatible with train_flat_common checkpoints."""

    def __init__(self, num_classes: int, pretrained: bool = False):
        super().__init__()
        self.backbone = (
            resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            if pretrained
            else resnet50(weights=None)
        )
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class TankEfficientNet(nn.Module):
    """EfficientNet-B0 head compatible with train_flat_common checkpoints."""

    def __init__(self, num_classes: int, pretrained: bool = False):
        super().__init__()
        self.backbone = (
            efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            if pretrained
            else efficientnet_b0(weights=None)
        )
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class FlatCategoryPredictor:
    """Loads and runs flat classification models from model_flat/<category>."""

    def __init__(self, model_flat_dir: str):
        self.model_flat_dir = Path(model_flat_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._cache: Dict[str, Dict[str, Any]] = {}
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def predict(self, image_path: str, category: str) -> Dict[str, Optional[Dict[str, Any]]]:
        payload = self._load_category(category)
        image_tensor = self._preprocess(image_path).to(self.device)
        results: Dict[str, Optional[Dict[str, Any]]] = {
            "resnet50": None,
            "efficientnet": None,
        }

        if payload["resnet50"] is not None:
            results["resnet50"] = self._predict_with_model(
                model=payload["resnet50"],
                image_tensor=image_tensor,
                class_names=payload["class_names"],
            )

        if payload["efficientnet"] is not None:
            results["efficientnet"] = self._predict_with_model(
                model=payload["efficientnet"],
                image_tensor=image_tensor,
                class_names=payload["class_names"],
            )

        if results["resnet50"] is None and results["efficientnet"] is None:
            raise FileNotFoundError(
                f"No trained model weights found for category '{category}' "
                f"in '{self.model_flat_dir / category}'."
            )

        return results

    def _preprocess(self, image_path: str) -> torch.Tensor:
        image = Image.open(image_path).convert("RGB")
        return self.transform(image).unsqueeze(0)

    def _load_category(self, category: str) -> Dict[str, Any]:
        if category in self._cache:
            return self._cache[category]

        category_dir = self.model_flat_dir / category
        if not category_dir.exists():
            raise FileNotFoundError(f"Category model directory not found: {category_dir}")

        class_indices_path = category_dir / "class_indices.json"
        if not class_indices_path.exists():
            raise FileNotFoundError(f"class_indices.json not found for category '{category}'")

        with class_indices_path.open("r", encoding="utf-8") as f:
            class_indices = json.load(f)
        class_names = {idx: name for name, idx in class_indices.items()}
        num_classes = len(class_indices)

        resnet_model = self._load_resnet(category_dir, num_classes)
        efficientnet_model = self._load_efficientnet(category_dir, num_classes)

        loaded = {
            "class_indices": class_indices,
            "class_names": class_names,
            "resnet50": resnet_model,
            "efficientnet": efficientnet_model,
        }
        self._cache[category] = loaded
        return loaded

    def _load_resnet(self, category_dir: Path, num_classes: int) -> Optional[nn.Module]:
        weights_path = category_dir / "resnet50_best.pth"
        if not weights_path.exists():
            return None
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=False)
        model = TankResNet(num_classes=num_classes, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()
        return model

    def _load_efficientnet(self, category_dir: Path, num_classes: int) -> Optional[nn.Module]:
        weights_path = category_dir / "efficientnet_b0_best.pth"
        if not weights_path.exists():
            return None
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=False)
        model = TankEfficientNet(num_classes=num_classes, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()
        return model

    def _predict_with_model(
        self,
        model: nn.Module,
        image_tensor: torch.Tensor,
        class_names: Dict[int, str],
    ) -> Dict[str, Any]:
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            idx = torch.argmax(probs).item()
            confidence = float(probs[idx].item())

        probabilities = {class_names[i]: float(prob) for i, prob in enumerate(probs.cpu().numpy())}
        return {
            "prediction": class_names[idx],
            "confidence": confidence,
            "probabilities": probabilities,
        }
