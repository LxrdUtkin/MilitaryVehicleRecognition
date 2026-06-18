"""
Coarse equipment routing for classification_target=all_equipment only.

If model/coarse_router/ has trained weights (resnet50_best.pth,
efficientnet_b0_best.pth), those 7-class routers are used and probabilities
are averaged. Otherwise falls back to legacy scoring across category heads.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PredictFn = Callable[[str, str], Dict[str, Any]]
TankPredictFn = Callable[[str], Dict[str, Any]]
FormatFlatFn = Callable[[Dict[str, Any]], Dict[str, Optional[Dict[str, Any]]]]

ALL_EQUIPMENT_CATEGORIES = (
    "tank",
    "apc",
    "bmp",
    "artillery",
    "aircraft",
    "helicopters",
    "drones",
)

CATEGORY_NUM_CLASSES: Dict[str, int] = {
    "tank": 5,
    "apc": 8,
    "bmp": 10,
    "artillery": 10,
    "aircraft": 12,
    "helicopters": 10,
    "drones": 9,
}

# Higher temperature → UI % closer to real ambiguity (avoids 96% on weak winners).
_SOFTMAX_TEMPERATURE = 0.18

# Below this raw domain score the winner is considered unreliable (OOD / confusion).
_LOW_RAW_SCORE_THRESHOLD = 0.22
_CLOSE_RAW_GAP_THRESHOLD = 0.06


def _model_probabilities(model: Optional[Dict[str, Any]]) -> Dict[str, float]:
    if not model:
        return {}
    raw = model.get("level1_probabilities") or model.get("probabilities") or {}
    return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}


def _single_model_domain_score(
    model: Optional[Dict[str, Any]],
    num_classes: int,
) -> float:
    """
    Comparable domain-fit score for one model output.

    Uses top-1 probability, margin to second class, and distribution certainty.
    Same formula for tank Level-1 head and every flat category head.
    """
    if not model:
        return 0.0

    num_classes = max(num_classes, 1)
    baseline = 1.0 / num_classes
    probs = _model_probabilities(model)

    if probs:
        sorted_probs = sorted(probs.values(), reverse=True)
        top1 = sorted_probs[0]
        margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else top1
        entropy = -sum(p * math.log(max(p, 1e-12)) for p in sorted_probs)
        max_entropy = math.log(len(sorted_probs))
        certainty = 1.0 - (entropy / max_entropy if max_entropy > 0 else 0.0)
    else:
        top1 = float(
            model.get("main_tank_confidence")
            or model.get("confidence")
            or model.get("overall_confidence")
            or 0.0
        )
        margin = top1
        certainty = top1

    margin_norm = min(1.0, margin / 0.20)
    # Multiplicative form: high only when class is sharp AND confident (reduces OOD false peaks).
    return top1 * margin_norm * max(certainty, 0.05)


def _category_domain_score(results: Dict[str, Any], num_classes: int) -> float:
    """Mean of per-model scores (identical treatment for every category)."""
    per_model = [
        _single_model_domain_score(results.get("resnet50"), num_classes),
        _single_model_domain_score(results.get("efficientnet"), num_classes),
    ]
    active = [score for score in per_model if score > 0]
    if not active:
        return 0.0
    return sum(active) / len(active)


def _assess_prediction_quality(
    raw_scores: Dict[str, float],
    ranking: List[Dict[str, Any]],
) -> Tuple[str, bool]:
    if not ranking:
        return "low", True

    best_raw = float(ranking[0].get("raw_score", 0.0))
    second_raw = float(ranking[1].get("raw_score", 0.0)) if len(ranking) > 1 else 0.0
    gap = best_raw - second_raw
    is_ambiguous = best_raw < _LOW_RAW_SCORE_THRESHOLD or gap < _CLOSE_RAW_GAP_THRESHOLD

    if best_raw >= 0.38 and gap >= 0.12:
        return "high", is_ambiguous
    if best_raw >= 0.28 and gap >= 0.08:
        return "medium", is_ambiguous
    return "low", is_ambiguous


def _softmax_category_pick(
    raw_scores: Dict[str, float],
) -> Tuple[str, float, List[Dict[str, Any]]]:
    if not raw_scores:
        raise FileNotFoundError("No category scores for all_equipment mode.")

    max_score = max(raw_scores.values())
    exp_scores = {
        cat: math.exp((score - max_score) / _SOFTMAX_TEMPERATURE)
        for cat, score in raw_scores.items()
    }
    total = sum(exp_scores.values()) or 1.0
    probabilities = {cat: exp_scores[cat] / total for cat in raw_scores}

    ranking = sorted(
        [
            {
                "category": cat,
                "confidence": round(prob, 4),
                "raw_score": round(raw_scores[cat], 4),
            }
            for cat, prob in probabilities.items()
        ],
        key=lambda item: item["confidence"],
        reverse=True,
    )
    return ranking[0]["category"], ranking[0]["confidence"], ranking


def load_supported_types(category: str, ml_model_dir: Path) -> List[str]:
    if category == "tank":
        indices_path = ml_model_dir / "model" / "level1_class_indices.json"
    else:
        indices_path = ml_model_dir / "model_flat" / category / "class_indices.json"

    if not indices_path.is_file():
        return []

    with indices_path.open("r", encoding="utf-8") as handle:
        class_indices = json.load(handle)
    return sorted(class_indices.keys())


_coarse_router = None
_coarse_router_checked = False


def _get_coarse_router(ml_model_dir: Path):
    """Load trained 7-class router if weights exist."""
    global _coarse_router, _coarse_router_checked
    if _coarse_router_checked:
        return _coarse_router

    _coarse_router_checked = True
    router_dir = ml_model_dir / "model" / "coarse_router"
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "predict_coarse", ml_model_dir / "predict_coarse.py"
        )
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        router = module.CoarseEquipmentRouter(router_dir)
        if router.is_ready:
            _coarse_router = router
    except Exception:
        _coarse_router = None
    return _coarse_router


def _predict_all_equipment_legacy(
    image_path: str,
    *,
    ml_model_dir: Path,
    tank_predict: TankPredictFn,
    flat_predict: PredictFn,
    format_flat: FormatFlatFn,
) -> Dict[str, Any]:
    raw_scores: Dict[str, float] = {}

    tank_results = tank_predict(image_path)
    raw_scores["tank"] = _category_domain_score(
        tank_results, CATEGORY_NUM_CLASSES["tank"]
    )

    for category in ALL_EQUIPMENT_CATEGORIES:
        if category == "tank":
            continue
        try:
            flat_raw = flat_predict(image_path, category)
            formatted = format_flat(flat_raw)
            n_classes = CATEGORY_NUM_CLASSES.get(category, 8)
            raw_scores[category] = _category_domain_score(formatted, n_classes)
        except FileNotFoundError:
            continue

    winner, confidence, ranking = _softmax_category_pick(raw_scores)
    quality, is_ambiguous = _assess_prediction_quality(raw_scores, ranking)
    supported_types = load_supported_types(winner, ml_model_dir)

    best_raw = ranking[0]["raw_score"] if ranking else 0.0
    display_confidence = round(min(confidence, best_raw * 1.15), 4) if is_ambiguous else round(confidence, 4)

    return {
        "category": winner,
        "coarse_only": True,
        "coarse_prediction": {
            "category": winner,
            "confidence": display_confidence,
            "quality": quality,
            "is_ambiguous": is_ambiguous,
        },
        "supported_types": supported_types,
        "ranking": ranking,
        "auto_detection": {
            "selected_category": winner,
            "category_confidence": display_confidence,
            "quality": quality,
            "is_ambiguous": is_ambiguous,
            "raw_scores": {k: round(v, 4) for k, v in raw_scores.items()},
            "router": "legacy_heads",
        },
    }


def predict_all_equipment(
    image_path: str,
    *,
    ml_model_dir: Path,
    tank_predict: TankPredictFn,
    flat_predict: PredictFn,
    format_flat: FormatFlatFn,
) -> Dict[str, Any]:
    router = _get_coarse_router(ml_model_dir)
    if router is not None:
        return router.predict(image_path)

    return _predict_all_equipment_legacy(
        image_path,
        ml_model_dir=ml_model_dir,
        tank_predict=tank_predict,
        flat_predict=flat_predict,
        format_flat=format_flat,
    )
