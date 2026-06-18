"""
Coarse 7-class equipment router inference (all_equipment mode only).

Uses ResNet50 and EfficientNet-B0 when both checkpoints are present;
probabilities are averaged (same treatment for each backbone).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    resnet50,
)

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = THIS_DIR / "model" / "coarse_router"


class CoarseRouterResNet(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = False):
        super().__init__()
        self.backbone = (
            resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            if pretrained
            else resnet50(weights=None)
        )
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class CoarseRouterEfficientNet(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = False):
        super().__init__()
        self.backbone = (
            efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            if pretrained
            else efficientnet_b0(weights=None)
        )
        features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# Backward compatibility for train script imports
CoarseRouterNet = CoarseRouterResNet

MODEL_SPECS = {
    "resnet50": {
        "class": CoarseRouterResNet,
        "weights_file": "resnet50_best.pth",
    },
    "efficientnet": {
        "class": CoarseRouterEfficientNet,
        "weights_file": "efficientnet_b0_best.pth",
    },
}


class CoarseEquipmentRouter:
    def __init__(self, model_dir: str | Path | None = None):
        self.model_dir = Path(model_dir or DEFAULT_MODEL_DIR)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}
        self.models: Dict[str, nn.Module] = {}
        self._transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self._load()

    def _load(self) -> None:
        indices_path = self.model_dir / "class_indices.json"
        if not indices_path.is_file():
            return

        with indices_path.open("r", encoding="utf-8") as handle:
            self.class_to_idx = json.load(handle)
        self.idx_to_class = {int(idx): name for name, idx in self.class_to_idx.items()}
        num_classes = len(self.class_to_idx)

        for key, spec in MODEL_SPECS.items():
            weights_path = self.model_dir / spec["weights_file"]
            if not weights_path.is_file():
                continue
            checkpoint = torch.load(weights_path, map_location=self.device, weights_only=False)
            model = spec["class"](num_classes=num_classes, pretrained=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(self.device)
            model.eval()
            self.models[key] = model

    @property
    def is_ready(self) -> bool:
        return len(self.models) > 0

    def _predict_probs(self, image_path: str) -> Dict[str, np.ndarray]:
        image = Image.open(image_path).convert("RGB")
        tensor = self._transform(image).unsqueeze(0).to(self.device)
        outputs: Dict[str, np.ndarray] = {}

        with torch.no_grad():
            for name, model in self.models.items():
                logits = model(tensor)[0]
                outputs[name] = torch.softmax(logits, dim=0).cpu().numpy()

        return outputs

    @staticmethod
    def _fuse_probabilities(per_model: Dict[str, np.ndarray]) -> np.ndarray:
        if not per_model:
            raise RuntimeError("No coarse router models loaded")
        arrays = list(per_model.values())
        fused = np.mean(arrays, axis=0)
        total = fused.sum()
        if total > 0:
            fused = fused / total
        return fused

    @staticmethod
    def _build_ranking(
        probs: np.ndarray, idx_to_class: Dict[int, str]
    ) -> List[Dict[str, Any]]:
        return sorted(
            [
                {
                    "category": idx_to_class[idx],
                    "confidence": round(float(probs[idx]), 4),
                    "raw_score": round(float(probs[idx]), 4),
                }
                for idx in range(len(probs))
            ],
            key=lambda item: item["confidence"],
            reverse=True,
        )

    def predict(self, image_path: str) -> Dict[str, Any]:
        if not self.is_ready:
            raise FileNotFoundError(
                f"Coarse router weights not found in {self.model_dir}. "
                "Run: python train_coarse_router.py --device cuda"
            )

        per_model = self._predict_probs(image_path)
        fused_probs = self._fuse_probabilities(per_model)
        ranking = self._build_ranking(fused_probs, self.idx_to_class)

        winner = ranking[0]
        category = winner["category"]
        confidence = winner["confidence"]
        second_conf = ranking[1]["confidence"] if len(ranking) > 1 else 0.0

        top_labels = {
            self.idx_to_class[int(np.argmax(probs))] for probs in per_model.values()
        }
        models_disagree = len(top_labels) > 1
        is_ambiguous = (
            confidence < 0.55
            or (confidence - second_conf) < 0.12
            or models_disagree
        )

        router_label = "+".join(sorted(per_model.keys())) + "_coarse"
        per_model_top = {
            name: self.idx_to_class[int(np.argmax(probs))]
            for name, probs in per_model.items()
        }

        return {
            "category": category,
            "coarse_only": True,
            "coarse_prediction": {
                "category": category,
                "confidence": confidence,
                "quality": (
                    "high"
                    if confidence >= 0.75 and not is_ambiguous
                    else "medium"
                    if confidence >= 0.55
                    else "low"
                ),
                "is_ambiguous": is_ambiguous,
                "router": router_label,
                "models_used": list(per_model.keys()),
            },
            "supported_types": self._load_supported_types(category),
            "ranking": ranking,
            "auto_detection": {
                "selected_category": category,
                "category_confidence": confidence,
                "quality": (
                    "high"
                    if confidence >= 0.75 and not is_ambiguous
                    else "medium"
                    if confidence >= 0.55
                    else "low"
                ),
                "is_ambiguous": is_ambiguous,
                "router": router_label,
                "models_used": list(per_model.keys()),
                "per_model_top_category": per_model_top,
                "raw_scores": {row["category"]: row["raw_score"] for row in ranking},
            },
        }

    def _load_supported_types(self, category: str) -> List[str]:
        if category == "tank":
            indices_path = THIS_DIR / "model" / "level1_class_indices.json"
        else:
            indices_path = THIS_DIR / "model_flat" / category / "class_indices.json"
        if not indices_path.is_file():
            return []
        with indices_path.open("r", encoding="utf-8") as handle:
            return sorted(json.load(handle).keys())
