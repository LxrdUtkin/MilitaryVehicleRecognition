"""
FastAPI сервер для ієрархічної класифікації танків
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from predict import HierarchicalTankPredictor
import io
from PIL import Image

app = FastAPI(
    title="Tank Classification API",
    description="Ієрархічна класифікація танків: основні типи та модифікації",
    version="1.0.0"
)

# Дозволити CORS для фронтенду
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # В продакшені вкажіть конкретні домени
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Глобальний об'єкт предиктора (завантажується при старті)
predictor = None

@app.on_event("startup")
async def load_model():
    """Завантажує модель при старті сервера"""
    global predictor
    try:
        predictor = HierarchicalTankPredictor()
        print("✓ Модель завантажена успішно!")
    except Exception as e:
        print(f"❌ Помилка завантаження моделі: {e}")
        raise

@app.get("/")
async def root():
    """Головна сторінка API"""
    return {
        "message": "Tank Classification API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - завантажити зображення для класифікації",
            "/health": "GET - перевірка стану сервера",
            "/docs": "GET - інтерактивна документація Swagger"
        }
    }

@app.get("/health")
async def health_check():
    """Перевірка стану сервера та моделі"""
    if predictor is None:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "message": "Модель не завантажена"}
        )
    return {
        "status": "healthy",
        "model_loaded": True,
        "level1_classes": list(predictor.level1_class_indices.keys()) if predictor.level1_class_indices else [],
        "level2_models": list(predictor.level2_models.keys())
    }

@app.post("/predict")
async def predict_tank(file: UploadFile = File(...)):
    """
    Класифікує танк на зображенні
    
    Приймає зображення (jpg, png, jpeg) та повертає:
    - Основний тип танка (Level 1)
    - Модифікацію (Level 2)
    - Впевненість передбачення
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Модель не завантажена")
    
    # Перевірка типу файлу
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail="Файл повинен бути зображенням (jpg, png, jpeg)"
        )
    
    try:
        # Читаємо зображення
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Зберігаємо тимчасово для predict_tank
        import tempfile
        import os
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            image.save(tmp_file.name, 'JPEG')
            tmp_path = tmp_file.name
        
        try:
            # Робимо передбачення
            result = predictor.predict_tank(tmp_path)
            
            return {
                "success": True,
                "prediction": {
                    "main_tank": result["main_tank"],
                    "modification": result["modification"],
                    "full_prediction": result["full_prediction"],
                    "main_tank_confidence": round(result["main_tank_confidence"], 4),
                    "modification_confidence": round(result["modification_confidence"], 4),
                    "overall_confidence": round(result["overall_confidence"], 4)
                },
                "probabilities": {
                    "level1": {k: round(v, 4) for k, v in result["level1_probabilities"].items()},
                    "level2": {k: round(v, 4) for k, v in result["level2_probabilities"].items()} if result["level2_probabilities"] else {}
                }
            }
        finally:
            # Видаляємо тимчасовий файл
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
                
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Помилка обробки зображення: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

