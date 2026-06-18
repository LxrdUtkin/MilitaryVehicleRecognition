"""
Load test-set classification metrics from saved sklearn-style reports.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional

ML_MODEL_DIR = Path(__file__).resolve().parent

_CATEGORY_REPORT_PATHS: Dict[str, Dict[str, Path]] = {
    "tank": {
        "resnet50": ML_MODEL_DIR
        / "evaluation_results"
        / "classification_report_level1_resnet50.txt",
        "efficientnet": ML_MODEL_DIR
        / "evaluation_results"
        / "classification_report_level1_efficientnet.txt",
    },
}

_FLAT_CATEGORIES = ("apc", "bmp", "artillery", "aircraft", "helicopters", "drones")

for _category in _FLAT_CATEGORIES:
    _CATEGORY_REPORT_PATHS[_category] = {
        "resnet50": ML_MODEL_DIR
        / "model_flat"
        / _category
        / "results"
        / "resnet50_classification_report.txt",
        "efficientnet": ML_MODEL_DIR
        / "model_flat"
        / _category
        / "results"
        / "efficientnet_b0_classification_report.txt",
    }


def _parse_classification_report(text: str) -> Optional[Dict[str, float]]:
    """Extract accuracy and weighted-average precision, recall, F1."""
    accuracy: Optional[float] = None
    weighted: Optional[Dict[str, float]] = None

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("overall accuracy:"):
            match = re.search(r"([\d.]+)", stripped.split(":", 1)[1])
            if match:
                accuracy = float(match.group(1))
        elif stripped.lower().startswith("accuracy:") and "(" in stripped:
            match = re.search(r"Accuracy:\s*([\d.]+)", stripped, re.IGNORECASE)
            if match:
                accuracy = float(match.group(1))
        elif stripped.lower().startswith("accuracy") and "macro" not in stripped.lower() and "weighted" not in stripped.lower():
            parts = stripped.split()
            if parts and parts[0].lower() == "accuracy" and len(parts) >= 2:
                try:
                    accuracy = float(parts[1])
                except ValueError:
                    pass

        if stripped.lower().startswith("weighted avg"):
            parts = stripped.split()
            if len(parts) >= 4:
                try:
                    weighted = {
                        "precision": float(parts[-4]),
                        "recall": float(parts[-3]),
                        "f1_score": float(parts[-2]),
                    }
                except ValueError:
                    weighted = None

    if weighted:
        return {
            "accuracy": accuracy if accuracy is not None else weighted["recall"],
            "precision": weighted["precision"],
            "recall": weighted["recall"],
            "f1_score": weighted["f1_score"],
        }

    if accuracy is not None:
        return {
            "accuracy": accuracy,
            "precision": accuracy,
            "recall": accuracy,
            "f1_score": accuracy,
        }
    return None


def load_category_metrics(category: str) -> Dict[str, Dict[str, float]]:
    """Return test metrics for ResNet50 and EfficientNet for a category."""
    normalized = (category or "tank").strip().lower()
    paths = _CATEGORY_REPORT_PATHS.get(normalized)
    if not paths:
        return {}

    metrics: Dict[str, Dict[str, float]] = {}
    for model_key, report_path in paths.items():
        if not report_path.is_file():
            continue
        parsed = _parse_classification_report(report_path.read_text(encoding="utf-8"))
        if parsed:
            metrics[model_key] = {
                k: round(v, 4) for k, v in parsed.items()
            }
    return metrics


def load_all_metrics() -> Dict[str, Dict[str, Dict[str, float]]]:
    """Preload metrics for every supported category."""
    all_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    for category in _CATEGORY_REPORT_PATHS:
        category_metrics = load_category_metrics(category)
        if category_metrics:
            all_metrics[category] = category_metrics
    return all_metrics
