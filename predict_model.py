import pandas as pd
import joblib
from io import BytesIO
from typing import Dict, Any, Union, List
import logging
from datetime import datetime
import numpy as np 

logging.basicConfig(level=logging.INFO)

# --- Funciones Dummy (eliminadas/simplificadas ya que no se usan) ---
def predict_wma(history_series: pd.Series, periods: int, window_size: int) -> List[float]:
    return [0.0] * periods
def predict_croston(history_series: pd.Series, periods: int, alpha: float) -> List[float]:
    return [0.0] * periods
def predict_naive(history_series: pd.Series, periods: int) -> List[float]:
    return [0.0] * periods
# ---------------------------------------------

# ====================================================================
# REGRESIÓN OLS PROPIA - FUNCIÓN DE PREDICCIÓN (ACTUALIZADA con LOG/EXP)
# ====================================================================

def _predict_ols_model(betas: List[float], regressors: List[str], last_t_index: int, periods: int, include_lag: int) -> List[float]:
    """
    Genera el pronóstico a 'periods' pasos usando los coeficientes OLS entrenados.
    Incluye la Transformación Logarítmica (ajustado para el log(1+y)).
    """
    
    yhat_list = []
    current_t = last_t_index + 1
    
    # Convertir betas a array de NumPy
    beta_hat = np.array(betas).reshape(-1, 1)
    
    # Generar la predicción paso a paso para 'periods'
    for i in range(periods):
        
        # 1. Determinar el mes de la predicción y features de tendencia
        month_forecast = (last_t_index + i) % 12 + 1 
        
        X_forecast_dict = {'const': 1, 't': current_t}
        
        # 2. Tendencia Cuadrática
        if 't_sq' in regressors:
            X_forecast_dict['t_sq'] = current_t ** 2
            
        # 3. Dummies de mes (m_2 a m_12)
        for m in range(2, 13): 
            dummy_col = f'm_{m}'
            if dummy_col in regressors:
                X_forecast_dict[dummy_col] = 1 if m == month_forecast else 0
        
        # 4. Lag 12
        if 'y_lag_12' in regressors:
            # CRÍTICO: Si el modelo usa Lag, se necesita la predicción del mes t-12.
            # Aquí, por simplicidad y falta de historial, asumimos 0 (esto subestima el pronóstico).
            X_forecast_dict['y_lag_12'] = 0 
            
        # 5. Alinear el vector de features con el orden de los regressors entrenados
        X_forecast_vector = []
        try:
            for col in regressors:
                # Si el regresor no es una dummy o lag, debe existir. 
                # Si es una dummy de mes (m_x) o 'y_lag_12' que no está en el diccionario, es 0.
                X_forecast_vector.append(X_forecast_dict.get(col, 0))
                
            X_forecast_vector = np.array(X_forecast_vector).reshape(1, -1)
            
        except Exception as e:
            logging.error(f"Error al construir el vector de regresores para t={current_t}: {e}")
            return [0.0] * periods
            
        # 6. Predicción en escala Logarítmica: y_hat_log = X_forecast * beta_hat
        yhat_log = np.dot(X_forecast_vector, beta_hat)[0][0]
        
        # 7. REVERSIÓN DE LA TRANSFORMACIÓN (np.expm1(y_log) = exp(y_log) - 1)
        yhat_untransformed = np.expm1(yhat_log)
        
        # 8. Almacenar y actualizar para el siguiente paso
        # La predicción no puede ser negativa y debe ser entera (ventas unitarias)
        final_yhat = max(0.0, round(float(yhat_untransformed), 0)) 
        yhat_list.append(final_yhat)
        current_t += 1
        
    return yhat_list

# ====================================================================
# FUNCIÓN PRINCIPAL DE PREDICCIÓN (MODIFICADA)
# ====================================================================

def generate_forecasts_from_model_buffer_monthly(
    model_buffer: BytesIO, 
    prediction_months: int 
) -> Dict[str, Any]:
    """
    Carga la configuración del modelo OLS entrenado (betas) y genera el pronóstico
    para 'prediction_months' meses.
    """
    
    try:
        model_buffer.seek(0)
        loaded_data: Dict[str, Any] = joblib.load(model_buffer) 
        
        # Aseguramos que la clave sea la que se generó en el entrenamiento ("OLS_Final_Trained")
        best_model_configs = loaded_data.get("best_model_configs")
        metrics_summary = loaded_data.get("metrics")
        
        if not isinstance(best_model_configs, dict) or not isinstance(metrics_summary, dict):
            keys_found = ", ".join(loaded_data.keys())
            raise KeyError(f"Las claves 'best_model_configs' o 'metrics' no son diccionarios válidos. Claves disponibles: [{keys_found}].")
        
        logging.info(f"Configuraciones cargadas. Procesando {len(best_model_configs)} productos.")
    
    except KeyError as ke:
        logging.error(f"Error de estructura del binario: {ke}")
        return {"error": f"Error al cargar el binario: {ke}. Verifique las claves de OLS: 'best_model_configs', 'metrics'."}

    except Exception as e:
        logging.error(f"Error al deserializar o cargar datos: {e}")
        return {"error": f"Error al cargar el binario: {e}"}

    forecast_results = []
    
    # 1. Generar las fechas futuras mensuales
    # Usamos la fecha actual como referencia para el inicio del pronóstico
    last_known_date = pd.to_datetime(datetime.now().date())
    start_of_next_month = (last_known_date + pd.DateOffset(months=1)).replace(day=1)
    
    future_dates = pd.date_range(start=start_of_next_month, 
                                periods=prediction_months, 
                                freq='MS')
    
    # 2. Iterar sobre las configuraciones del modelo
    for product_id, config in best_model_configs.items():
        
        # 2a. Extraer el modelo entrenado y los parámetros
        model_type = config.get("model_type")
        
        # Usamos la configuración por defecto de las métricas (del train_model)
        product_metrics = metrics_summary.get(product_id, {}) 
        
        # CRÍTICO: El modelo entrenado final se llama "OLS_Final_Trained"
        if model_type != "OLS_Final_Trained": 
            logging.warning(f"Modelo para {product_id} no es OLS_Final_Trained (es {model_type}). Usando 0.0.")
            yhat_list = [0.0] * prediction_months
        else:
            try:
                # Datos CRÍTICOS del modelo OLS entrenado
                betas = config.get("betas")
                regressors = config.get("regressors")
                last_t_index = config['params'].get('last_t_index', 0)
                include_lag = config['params'].get('include_lag', 0)
                
                if betas is None or regressors is None:
                    raise ValueError("Coeficientes OLS (betas/regressors) no encontrados.")

                # LLAMADA CLAVE: Generar la lista de pronósticos
                yhat_list = _predict_ols_model(betas, regressors, last_t_index, prediction_months, include_lag)
                
            except Exception as e:
                logging.error(f"Fallo en la predicción OLS para {product_id}: {e}")
                # En caso de error, volvemos a la predicción cero
                yhat_list = [0.0] * prediction_months
                
        
        # 2b. Crear los registros de pronóstico
        formatted_forecasts = []
        num_forecasts = min(len(future_dates), len(yhat_list))
        
        for ds, yhat in zip(future_dates[:num_forecasts], yhat_list[:num_forecasts]):
            formatted_forecasts.append({
                "ds": ds.strftime('%Y-%m-%d'), 
                "yhat": max(0.0, round(yhat, 0)), # Redondeamos a entero, son unidades de venta
                "yhat_lower": 0.0, 
                "yhat_upper": 0.0, 
            })
        
        # 2c. Formato de resultados
        product_forecast = {
            "product_id": product_id,
            "metrics": product_metrics,
            "forecast": formatted_forecasts
        }
        forecast_results.append(product_forecast)
        logging.info(f" -> {product_id}: Pronóstico OLS generado ({len(formatted_forecasts)} meses).")
            
    # La respuesta mantiene la misma estructura de salida
    return {
        "status": "success",
        "total_products": len(best_model_configs),
        "prediction_months": prediction_months, 
        "results": forecast_results
    }