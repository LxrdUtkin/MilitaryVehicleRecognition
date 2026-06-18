"""
MilVision - Backend API

FastAPI backend for tank identification service.
"""

import os
import sys
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

# Configure logging first
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/predictions.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Add ml_model directory to path for imports
project_root = Path(__file__).parent.parent
ml_model_path = project_root / "ml_model"

# Add to Python path
if str(ml_model_path) not in sys.path:
    sys.path.insert(0, str(ml_model_path))

# Import HierarchicalTankPredictor and FlatCategoryPredictor
# Using importlib for dynamic import to avoid IDE warnings
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location("predict", ml_model_path / "predict.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec from {ml_model_path / 'predict.py'}")
    predict_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predict_module)
    HierarchicalTankPredictor = predict_module.HierarchicalTankPredictor  # type: ignore
    flat_spec = importlib.util.spec_from_file_location("predict_flat", ml_model_path / "predict_flat.py")
    if flat_spec is None or flat_spec.loader is None:
        raise ImportError(f"Could not load spec from {ml_model_path / 'predict_flat.py'}")
    flat_predict_module = importlib.util.module_from_spec(flat_spec)
    flat_spec.loader.exec_module(flat_predict_module)
    FlatCategoryPredictor = flat_predict_module.FlatCategoryPredictor  # type: ignore
    logger.info(f"Successfully imported HierarchicalTankPredictor from {ml_model_path / 'predict.py'}")
except Exception as e:
    # Fallback to regular import
    try:
        from predict import HierarchicalTankPredictor  # type: ignore
        from predict_flat import FlatCategoryPredictor  # type: ignore
        logger.info(f"Successfully imported HierarchicalTankPredictor (fallback method)")
    except ImportError as import_err:
        logger.error(f"Failed to import HierarchicalTankPredictor: {import_err}")
        logger.error(f"Original error: {e}")
        logger.error(f"Python path: {sys.path}")
        logger.error(f"ML model path: {ml_model_path}")
        logger.error(f"ML model path exists: {ml_model_path.exists()}")
        logger.error(f"predict.py exists: {(ml_model_path / 'predict.py').exists()}")
        raise

# Initialize FastAPI app
app = FastAPI(
    title="MilVision API",
    description="Класифікація військової техніки (танки + flat categories)",
    version="2.1.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictors
tank_predictor = None
flat_predictor = None
test_metrics_cache: Dict[str, Dict[str, Dict[str, float]]] = {}
_inference_times_sec: List[float] = []

CATEGORY_ALIASES = {
    "tank": "tank",
    "apc": "apc",
    "bmp": "bmp",
    "artillery": "artillery",
    "drones": "drones",
    "drone": "drones",
    "aircraft": "aircraft",
    "airplane": "aircraft",
    "helicopters": "helicopters",
    "helicopter": "helicopters",
}

# Backend category → value in frontend <select> (CLASSIFICATION_OPTIONS)
CATEGORY_TO_UI_TARGET = {
    "tank": "tank",
    "apc": "apc",
    "bmp": "bmp",
    "artillery": "artillery",
    "aircraft": "airplane",
    "helicopters": "helicopter",
    "drones": "drone",
}

def _format_flat_results(flat_results: Dict[str, Any]) -> Dict[str, Optional[Dict[str, Any]]]:
    return {
        "resnet50": {
            "main_tank": flat_results["resnet50"]["prediction"] if flat_results.get("resnet50") else None,
            "modification": None,
            "full_prediction": flat_results["resnet50"]["prediction"] if flat_results.get("resnet50") else None,
            "main_tank_confidence": flat_results["resnet50"]["confidence"] if flat_results.get("resnet50") else 0.0,
            "modification_confidence": 0.0,
            "overall_confidence": flat_results["resnet50"]["confidence"] if flat_results.get("resnet50") else 0.0,
            "level1_probabilities": flat_results["resnet50"]["probabilities"] if flat_results.get("resnet50") else {},
            "level2_probabilities": {}
        } if flat_results.get("resnet50") else None,
        "efficientnet": {
            "main_tank": flat_results["efficientnet"]["prediction"] if flat_results.get("efficientnet") else None,
            "modification": None,
            "full_prediction": flat_results["efficientnet"]["prediction"] if flat_results.get("efficientnet") else None,
            "main_tank_confidence": flat_results["efficientnet"]["confidence"] if flat_results.get("efficientnet") else 0.0,
            "modification_confidence": 0.0,
            "overall_confidence": flat_results["efficientnet"]["confidence"] if flat_results.get("efficientnet") else 0.0,
            "level1_probabilities": flat_results["efficientnet"]["probabilities"] if flat_results.get("efficientnet") else {},
            "level2_probabilities": {}
        } if flat_results.get("efficientnet") else None,
    }


def _predict_for_category(category: str, image_path: str) -> Dict[str, Any]:
    """Detailed inference for a single category (tank hierarchical or flat)."""
    if category == "tank":
        return tank_predictor.predict_tank(image_path)
    flat_results = flat_predictor.predict(image_path, category)
    return _format_flat_results(flat_results)


def _get_primary_result(results: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    resnet = results.get("resnet50")
    efficientnet = results.get("efficientnet")
    if resnet and efficientnet:
        resnet_strength = float(resnet.get("main_tank_confidence") or resnet.get("overall_confidence") or 0.0)
        efficient_strength = float(
            efficientnet.get("main_tank_confidence") or efficientnet.get("overall_confidence") or 0.0
        )
        return resnet if resnet_strength >= efficient_strength else efficientnet
    return resnet or efficientnet


def _load_test_metrics_cache() -> Dict[str, Dict[str, Dict[str, float]]]:
    try:
        import importlib.util

        metrics_spec = importlib.util.spec_from_file_location(
            "metrics_loader", ml_model_path / "metrics_loader.py"
        )
        if metrics_spec is None or metrics_spec.loader is None:
            raise ImportError("Could not load metrics_loader module")
        metrics_module = importlib.util.module_from_spec(metrics_spec)
        metrics_spec.loader.exec_module(metrics_module)
        return metrics_module.load_all_metrics()  # type: ignore
    except Exception as exc:
        logger.warning(f"Could not load test metrics: {exc}")
        return {}


def _get_test_metrics_for_category(category: str) -> Dict[str, Dict[str, float]]:
    normalized = (category or "tank").strip().lower()
    normalized = CATEGORY_ALIASES.get(normalized, normalized)
    return test_metrics_cache.get(normalized, {})


def _record_inference_time(duration_sec: float) -> Dict[str, float]:
    _inference_times_sec.append(duration_sec)
    avg_sec = sum(_inference_times_sec) / len(_inference_times_sec)
    return {
        "inference_time_ms": round(duration_sec * 1000, 2),
        "avg_inference_time_ms": round(avg_sec * 1000, 2),
    }


@app.on_event("startup")
async def startup_event():
    """Initialize predictors on startup"""
    global tank_predictor, flat_predictor, test_metrics_cache
    try:
        ml_model_dir = Path(__file__).parent.parent / "ml_model"
        model_dir = ml_model_dir / "model"
        
        level1_model_path = str(model_dir / "level1_main_tanks.pth")
        level1_class_indices_path = str(model_dir / "level1_class_indices.json")
        level2_model_dir = str(model_dir / "level2")
        
        logger.info(f"Loading hierarchical models...")
        logger.info(f"Level 1 model: {level1_model_path}")
        logger.info(f"Level 2 models: {level2_model_dir}")
        
        level1_efficientnet_model_path = str(model_dir / "level1_main_tanks_efficientnet.pth")
        level2_efficientnet_model_dir = str(model_dir / "level2_efficientnet")
        
        logger.info(f"Level 1 EfficientNet model: {level1_efficientnet_model_path}")
        logger.info(f"Level 2 EfficientNet models: {level2_efficientnet_model_dir}")
        
        tank_predictor = HierarchicalTankPredictor(
            level1_model_path=level1_model_path,
            level1_efficientnet_model_path=level1_efficientnet_model_path,
            level1_class_indices_path=level1_class_indices_path,
            level2_model_dir=level2_model_dir,
            level2_efficientnet_model_dir=level2_efficientnet_model_dir
        )
        flat_predictor = FlatCategoryPredictor(str(ml_model_dir / "model_flat"))
        test_metrics_cache = _load_test_metrics_cache()
        logger.info("✓ Hierarchical models loaded successfully!")
        logger.info("✓ Flat category predictor initialized successfully!")
        logger.info(f"✓ Loaded test metrics for {len(test_metrics_cache)} categories")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "MilVision API - Military Equipment Classification",
        "version": "2.1.0",
        "endpoints": {
            "/health": "Health check",
            "/predict": "POST - Upload image for equipment classification"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if tank_predictor is None or flat_predictor is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "message": "Models not loaded",
                "timestamp": datetime.now().isoformat()
            }
        )
    
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": True,
        "level1_classes": list(tank_predictor.level1_class_indices.keys()) if tank_predictor.level1_class_indices else [],
        "level2_models": list(tank_predictor.level2_models.keys()) if tank_predictor.level2_models else [],
        "flat_categories_available": sorted(
            [p.name for p in (Path(__file__).parent.parent / "ml_model" / "model_flat").iterdir() if p.is_dir()]
        ) if (Path(__file__).parent.parent / "ml_model" / "model_flat").exists() else []
    }


@app.post("/predict")
async def predict_tank(
    file: UploadFile = File(...),
    classification_target: Optional[str] = Form(default="tank"),
):
    """
    Predict tank type from uploaded image.
    
    Args:
        file: Image file (JPEG, PNG, etc.)
        
    Returns:
        JSON response with prediction results
    """
    if tank_predictor is None or flat_predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate file type
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Save uploaded file temporarily
    temp_dir = Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    
    temp_file_path = temp_dir / f"{datetime.now().timestamp()}_{file.filename}"
    
    try:
        # Save file
        with open(temp_file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        logger.info(
            f"Received image: {file.filename} ({len(content)} bytes), "
            f"classification_target={classification_target}"
        )
        
        normalized_target = (classification_target or "tank").strip().lower()
        normalized_target = CATEGORY_ALIASES.get(normalized_target, normalized_target)

        inference_start = time.perf_counter()

        # Use hierarchical models for tanks and flat models for the rest.
        detected_equipment_type = normalized_target
        auto_detection: Optional[Dict[str, Any]] = None
        coarse_only = False
        coarse_prediction: Optional[Dict[str, Any]] = None
        supported_types: Optional[List[str]] = None

        if normalized_target == "all_equipment":
            from all_equipment import predict_all_equipment

            auto_result = predict_all_equipment(
                str(temp_file_path),
                ml_model_dir=ml_model_path,
                tank_predict=tank_predictor.predict_tank,
                flat_predict=flat_predictor.predict,
                format_flat=_format_flat_results,
            )
            detected_equipment_type = auto_result["category"]
            all_equipment_ranking = auto_result.get("ranking", [])
            auto_detection = auto_result.get("auto_detection")
            coarse_prediction = auto_result.get("coarse_prediction")
            supported_types = auto_result.get("supported_types", [])
            auto_selected_target = CATEGORY_TO_UI_TARGET.get(
                detected_equipment_type, detected_equipment_type
            )

            logger.info(
                f"All-equipment coarse: category={detected_equipment_type}, "
                f"ui_target={auto_selected_target}, "
                f"confidence={coarse_prediction.get('confidence') if coarse_prediction else 'n/a'}"
            )

            try:
                results = _predict_for_category(
                    detected_equipment_type, str(temp_file_path)
                )
                coarse_only = False
                logger.info(
                    f"All-equipment detailed pass: category={detected_equipment_type}"
                )
            except Exception as detail_err:
                logger.warning(
                    f"Detailed prediction after coarse route failed: {detail_err}"
                )
                results = {}
                coarse_only = True
        elif normalized_target == "tank":
            results = tank_predictor.predict_tank(str(temp_file_path))
            all_equipment_ranking = []
        else:
            flat_results = flat_predictor.predict(str(temp_file_path), normalized_target)
            results = _format_flat_results(flat_results)
            all_equipment_ranking = []

        performance = _record_inference_time(time.perf_counter() - inference_start)
        metrics_category = detected_equipment_type if normalized_target == "all_equipment" else normalized_target
        test_metrics = _get_test_metrics_for_category(metrics_category)
        
        # Log predictions
        if results.get('resnet50'):
            resnet = results['resnet50']
            logger.info(
                f"ResNet50 Prediction: {resnet['full_prediction']} "
                f"(main: {resnet['main_tank']} {resnet['main_tank_confidence']:.2%}, "
                f"mod: {resnet['modification']} {resnet['modification_confidence']:.2%}) "
                f"for file: {file.filename}"
            )
        
        if results.get('efficientnet'):
            efficientnet = results['efficientnet']
            logger.info(
                f"EfficientNet Prediction: {efficientnet['full_prediction']} "
                f"(main: {efficientnet['main_tank']} {efficientnet['main_tank_confidence']:.2%}, "
                f"mod: {efficientnet['modification']} {efficientnet['modification_confidence']:.2%}) "
                f"for file: {file.filename}"
            )
        
        # Format response for frontend compatibility
        primary_result = _get_primary_result(results) if results else None

        if coarse_only and coarse_prediction:
            response = {
                "success": True,
                "classification_target": classification_target,
                "coarse_only": True,
                "coarse_prediction": coarse_prediction,
                "supported_types": supported_types or [],
                "detected_equipment_type": detected_equipment_type,
                "auto_selected_target": CATEGORY_TO_UI_TARGET.get(
                    detected_equipment_type, detected_equipment_type
                ),
                "all_equipment_ranking": all_equipment_ranking,
                "auto_detection": auto_detection,
                "tank_type": detected_equipment_type,
                "confidence": coarse_prediction.get("confidence", 0.0),
                "resnet50": None,
                "efficientnet": None,
                "prediction": {},
                "probabilities": {},
                "performance": performance,
                "test_metrics": test_metrics,
            }
            return JSONResponse(content=response)

        auto_selected_target = None
        if normalized_target == "all_equipment":
            auto_selected_target = CATEGORY_TO_UI_TARGET.get(
                detected_equipment_type, detected_equipment_type
            )

        response = {
            "success": True,
            "classification_target": classification_target,
            "coarse_only": False,
            "detected_equipment_type": detected_equipment_type,
            "auto_selected_target": auto_selected_target,
            "coarse_prediction": coarse_prediction if normalized_target == "all_equipment" else None,
            "supported_types": supported_types if normalized_target == "all_equipment" else None,
            "all_equipment_ranking": all_equipment_ranking,
            "auto_detection": auto_detection,
            "tank_type": primary_result["full_prediction"] if primary_result else "Unknown",  # For backward compatibility
            "confidence": primary_result["overall_confidence"] if primary_result else 0.0,  # For backward compatibility
            "resnet50": {
                "main_tank": results["resnet50"]["main_tank"] if results.get("resnet50") else None,
                "modification": results["resnet50"]["modification"] if results.get("resnet50") else None,
                "full_prediction": results["resnet50"]["full_prediction"] if results.get("resnet50") else None,
                "main_tank_confidence": round(results["resnet50"]["main_tank_confidence"], 4) if results.get("resnet50") else 0.0,
                "modification_confidence": round(results["resnet50"]["modification_confidence"], 4) if results.get("resnet50") else 0.0,
                "overall_confidence": round(results["resnet50"]["overall_confidence"], 4) if results.get("resnet50") else 0.0,
                "level1_probabilities": {k: round(v, 4) for k, v in results["resnet50"]["level1_probabilities"].items()} if results.get("resnet50") else {},
                "level2_probabilities": {k: round(v, 4) for k, v in results["resnet50"]["level2_probabilities"].items()} if results.get("resnet50") and results["resnet50"].get("level2_probabilities") else {}
            },
            "efficientnet": {
                "main_tank": results["efficientnet"]["main_tank"] if results.get("efficientnet") else None,
                "modification": results["efficientnet"]["modification"] if results.get("efficientnet") else None,
                "full_prediction": results["efficientnet"]["full_prediction"] if results.get("efficientnet") else None,
                "main_tank_confidence": round(results["efficientnet"]["main_tank_confidence"], 4) if results.get("efficientnet") else 0.0,
                "modification_confidence": round(results["efficientnet"]["modification_confidence"], 4) if results.get("efficientnet") else 0.0,
                "overall_confidence": round(results["efficientnet"]["overall_confidence"], 4) if results.get("efficientnet") else 0.0,
                "level1_probabilities": {k: round(v, 4) for k, v in results["efficientnet"]["level1_probabilities"].items()} if results.get("efficientnet") else {},
                "level2_probabilities": {k: round(v, 4) for k, v in results["efficientnet"]["level2_probabilities"].items()} if results.get("efficientnet") and results["efficientnet"].get("level2_probabilities") else {}
            },
            # Legacy format for backward compatibility
            "prediction": {
                "main_tank": primary_result["main_tank"] if primary_result else None,
                "modification": primary_result["modification"] if primary_result else None,
                "full_prediction": primary_result["full_prediction"] if primary_result else None,
                "main_tank_confidence": round(primary_result["main_tank_confidence"], 4) if primary_result else 0.0,
                "modification_confidence": round(primary_result["modification_confidence"], 4) if primary_result else 0.0,
                "overall_confidence": round(primary_result["overall_confidence"], 4) if primary_result else 0.0
            } if primary_result else {},
            "probabilities": {
                "level1": {k: round(v, 4) for k, v in primary_result["level1_probabilities"].items()} if primary_result else {},
                "level2": {k: round(v, 4) for k, v in primary_result["level2_probabilities"].items()} if primary_result and primary_result.get("level2_probabilities") else {}
            } if primary_result else {},
            "performance": performance,
            "test_metrics": test_metrics,
        }
        
        return JSONResponse(content=response)
        
    except HTTPException:
        raise
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    finally:
        if temp_file_path.exists():
            temp_file_path.unlink()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

