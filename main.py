import uvicorn
import io
import joblib
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Union, Any

# Importamos la función de entrenamiento modificada y el DTO de entrada (SalesData)
# Asumimos que SalesData y train_and_save_models_from_data están en train_model.py
from train_model import train_and_save_models_from_data, SalesData
# Importamos la función de predicción (NOMBRE CORREGIDO)
from predict_model import generate_forecasts_from_model_buffer_monthly

# Configuración de Logging para ver el estado de la aplicación
import logging
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="API de Forecasting de Ventas para Múltiples Productos (Regresión OLS Log-Linear)",
    description="API que entrena un modelo de Regresión de Mínimos Cuadrados Ordinarios (OLS) con Log-Linearización, Tendencia y Estacionalidad para cada producto, y genera pronósticos usando un modelo binario enviado por el cliente."
)

# --- Definición de Esquemas de Respuesta para la Predicción ---

class ForecastDataPoint(BaseModel):
    """Estructura de un punto de datos del pronóstico."""
    ds: str
    yhat: float
    yhat_lower: float
    yhat_upper: float

class PredictionResultItem(BaseModel):
    """Resultado del pronóstico para un solo producto."""
    product_id: str
    metrics: Dict[str, Any]
    forecast: List[ForecastDataPoint]
    error: Union[str, None] = None

class PredictionApiResult(BaseModel):
    """Estructura completa de la respuesta JSON del endpoint /predict_forecast."""
    status: str
    total_products: int
    # CORREGIDO: Usamos meses en el esquema
    prediction_months: int 
    results: List[PredictionResultItem]

# ====================================================================
# ENDPOINTS
# ====================================================================

# --------------------------------------------------------------------
@app.post("/train_with_data", 
        summary="Entrenar y Devolver Modelo Binario",
        response_class=StreamingResponse)
async def train_and_return_model(data: List[SalesData]):
    """
    Recibe la lista de ventas históricas, entrena modelos optimizados, y devuelve el archivo .joblib binario en streaming.
    """
    if not data:
        raise HTTPException(status_code=400, detail="Se requiere enviar datos de ventas para el entrenamiento.")
    
    # Llamada síncrona a la función de entrenamiento
    model_buffer = train_and_save_models_from_data(data)
    
    if model_buffer is None:
        raise HTTPException(status_code=500, detail="Fallo al serializar el modelo en Python durante el entrenamiento.")

    # Devolver el buffer de memoria (BytesIO) como un stream binario
    return StreamingResponse(
        model_buffer,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": "attachment; filename=optimized_models.joblib"
        }
    )

# --------------------------------------------------------------------
@app.post("/predict_forecast", 
    summary="Generar Predicciones con Modelo Binario",
    response_model=PredictionApiResult
)
async def predict_forecast(
    # Recibe el modelo binario como un archivo
    model_file: UploadFile = File(..., description="El archivo binario (joblib) del resumen de modelos optimizados."),
    # CORREGIDO: Recibimos el parámetro correcto 'prediction_months'
    prediction_months: int = Form(3, description="Número de meses a predecir hacia el futuro (ej. 3).")
):
    """
    Recibe un archivo binario de modelo entrenado y el número de meses a predecir (prediction_months), 
    y genera un pronóstico estructurado para todos los productos contenidos en el modelo.
    """
    
    if prediction_months < 1:
        raise HTTPException(status_code=400, detail="El número de meses de predicción debe ser al menos 1.")
        
    try:
        # 1. Cargar el archivo binario del modelo en memoria (BytesIO)
        logging.info(f"Iniciando predicción. Recibiendo modelo binario: {model_file.filename} para {prediction_months} meses.")
        model_buffer = io.BytesIO(await model_file.read())
        
        # 2. Llama a la función de predicción con el nombre y parámetro CORRECTOS
        forecast_data = generate_forecasts_from_model_buffer_monthly(model_buffer, prediction_months)
        
        if "error" in forecast_data:
            logging.error(f"Fallo en predicción: {forecast_data['error']}")
            # Devolver un JSONResponse con el error si la función falló internamente
            raise HTTPException(status_code=500, detail=forecast_data["error"])
            
        return JSONResponse(content=forecast_data)
        
    except HTTPException:
        # Re-lanza HTTPException si ya se generó antes
        raise
    except Exception as e:
        logging.error(f"Error general en la predicción: {e}")
        raise HTTPException(status_code=500, detail=f"Error inesperado en el servidor: {e}")


# --------------------------------------------------------------------
@app.get("/")
async def root():
    """Punto de inicio de la API, confirma que el servicio de entrenamiento y predicción está activo."""
    return {
        "message": "Servicio de Forecasting de Ventas. Listo para recibir datos de entrenamiento o modelos para predicción.",
        "status": "Activo y corriendo."
    }
    
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
