import pandas as pd
import joblib
from io import BytesIO
from typing import List, Dict, Any, Union
from pydantic import BaseModel
import logging
import numpy as np
import os
from sklearn.metrics import mean_squared_error

# ====================================================================
# CONFIGURACIÓN DE ENTORNO Y LOGGING
# ====================================================================

# 1. Configurar Logging
logging.basicConfig(level=logging.INFO)

# Definición del Modelo de Datos (Inmutable)
class SalesData(BaseModel):
    product_id: str
    ds: str # Fecha (inicio de mes)
    y: int # Cantidad MENSUAL

# ====================================================================
# CONFIGURACIÓN DE MODELO PROPIO (REGRESIÓN OLS)
# ====================================================================

# Mínimos de datos requeridos (mantenidos)
MIN_MONTHS_REQUIRED = 12
MIN_DAYS_REQUIRED = 365 
# AJUSTADO: 4 meses de validación OOS, apropiado para 3 años de datos.
VALIDATION_PERIOD_MONTHS = 4 

# Parámetros de CONFIGURACIÓN FINAL 
FINAL_TREND_TYPE = 'quadratic'
FINAL_INCLUDE_LAG = 1
EXOGENOUS_REGRESSORS = [] 

# ====================================================================
# FUNCIONES DE MÉTRICAS (USANDO SMAPE)
# ====================================================================

def calculate_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula el Symmetric Mean Absolute Percentage Error (SMAPE)."""
    # Aseguramos que y_pred sea positivo para las métricas
    y_pred = np.maximum(0, y_pred) 
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    # Manejo de división por cero
    smape_val = np.where(denominator == 0, 0, numerator / denominator)
    return np.mean(smape_val)

# ====================================================================
# CLASE: REGRESIÓN OLS PROPIA (CON TRANSFORMACIÓN LOGARÍTMICA)
# ====================================================================

class OLSRegressor:
    """Regresor OLS con tendencias, estacionalidad y transformación Log/Exp."""
    
    def __init__(self, trend_type: str, include_lag: int, exogenous_regressors: List[str]):
        self.trend_type = trend_type
        self.include_lag = include_lag
        self.exogenous_regressors = exogenous_regressors
        self.betas: Union[np.ndarray, None] = None
        self.regressors: List[str] = []
        self._last_t_index = 0

    def _create_features(self, df_monthly: pd.DataFrame, is_predict: bool = False, use_log_y: bool = False) -> pd.DataFrame:
        """
        Crea las variables (features) de tendencia, estacionalidad y lag.
        """
        df = df_monthly.copy()
        
        # Seleccionar la columna 'y' (o 'y_log') a usar para el lag
        y_col = 'y_log' if use_log_y else 'y'
        
        # 1. Tendencia (t)
        if is_predict:
            start_t = self._last_t_index + 1
            df['t'] = np.arange(len(df)) + start_t
        else:
            df['t'] = np.arange(len(df)) + 1
            self._last_t_index = len(df) # Guardamos el último índice 't'
        
        # 2. Tendencia Cuadrática (t^2)
        if self.trend_type == 'quadratic': 
            df['t_sq'] = df['t'] ** 2
            
        # 3. Estacionalidad (Dummies de mes)
        df['month'] = df['ds'].dt.month
        month_dummies = pd.get_dummies(df['month'], prefix='m', drop_first=True, dtype=int)
        df = pd.concat([df, month_dummies], axis=1)

        # 4. Lag 12 (Se hace sobre la variable dependiente transformada si aplica)
        if self.include_lag == 1:
            if y_col in df.columns:
                 df['y_lag_12'] = df[y_col].shift(12) 
            else:
                 # Necesario si se llama a esta función antes de crear 'y_log'
                 df['y_lag_12'] = 0 

        # 5. Intercepción
        df['const'] = 1
        
        # Rellenar cualquier NaN generado por shift/lag con 0
        df = df.fillna(0) 

        return df

    def fit(self, df_train_full: pd.DataFrame) -> None:
        """Entrena el modelo OLS usando la versión logarítmica de y (np.log1p)."""
        
        # Paso 1: Transformación Logarítmica (Log(1 + y) para manejar y=0)
        df_train_full['y_log'] = np.log1p(df_train_full['y'])
        
        df_train_features = self._create_features(df_train_full, is_predict=False, use_log_y=True)
        
        # Nos aseguramos de entrenar con 'y_log'
        df_train_features = df_train_features.dropna(subset=['y_log'])
        Y_train = df_train_features['y_log'].values.reshape(-1, 1) 
        
        # Definición de columnas de regresores (X) 
        self.regressors = ['const', 't'] + [col for col in df_train_features.columns if col.startswith('m_')] + self.exogenous_regressors
        
        if self.trend_type == 'quadratic': 
            self.regressors.append('t_sq')
            
        if self.include_lag == 1:
            # y_lag_12 está presente y se creó usando y_log
            self.regressors.append('y_lag_12') 
            
        X_train = df_train_features[self.regressors].values
        
        if len(X_train) < len(self.regressors):
            logging.warning("Datos de entrenamiento OLS insuficientes.")
            self.betas = None
            return

        try:
            # CÁLCULO OLS: beta_hat = (X'X)^-1 * X'Y
            XtX = np.dot(X_train.T, X_train)
            XtX_inv = np.linalg.inv(XtX)
            XtY = np.dot(X_train.T, Y_train)
            
            self.betas = np.dot(XtX_inv, XtY).flatten()
            
        except np.linalg.LinAlgError:
            self.betas = None
        except Exception as e:
            logging.error(f"OLS training failed unexpectedly: {e}")
            self.betas = None

    def predict(self, df_test_full: pd.DataFrame) -> np.ndarray:
        """Realiza predicciones logarítmicas y las revierte a la escala original (np.expm1)."""
        if self.betas is None:
            return np.array([])
        
        # Creamos las features. Como 'y_log' no está en df_test_full,
        # el lag se crea con 0s, lo cual es correcto para la predicción OOS futura.
        df_test_features = self._create_features(df_test_full, is_predict=True, use_log_y=True)
        
        # Asegurar que todas las columnas necesarias para el modelo final estén presentes
        for col in self.regressors:
            if col not in df_test_features.columns:
                if col.startswith('m_') or col == 'y_lag_12' or col in self.exogenous_regressors:
                    df_test_features[col] = 0
                else:
                    logging.error(f"Columna crítica {col} falta en el set de prueba.")
                    return np.array([])

        X_test = df_test_features[self.regressors].values
        
        # Predicción en escala Logarítmica
        Y_hat_test_log = np.dot(X_test, self.betas).flatten()
        
        # Revertir la transformación: exp(Y_log) - 1
        Y_hat_test = np.expm1(Y_hat_test_log)
        
        # Las predicciones no pueden ser negativas
        Y_hat_test[Y_hat_test < 0] = 0 
        
        return Y_hat_test.round(0).astype(int) # Retornamos enteros

# ====================================================================
# FUNCIÓN PRIVADA PARA PROCESAR UN ÚNICO PRODUCTO 
# ====================================================================

def _process_single_product(product_id: str, df_product_daily: pd.DataFrame) -> Dict[str, Any]:
    """
    1. Realiza la validación OOS (Train/Test) para obtener métricas (confianza).
    2. Entrena el modelo final con TODOS los datos.
    """
    
    df_product_daily = df_product_daily.copy()
    initial_metrics = {"error": None, "SMAPE_Prueba": "N/A", "RMSE_Prueba": "N/A", "smape_float_prueba": float('inf')}
    
    df_product_daily['ds'] = pd.to_datetime(df_product_daily['ds'])

    # 1. AGRUPACIÓN A FRECUENCIA MENSUAL
    df_monthly = df_product_daily.set_index('ds').resample('MS').sum(numeric_only=True).reset_index()
    df_monthly['y'] = df_monthly['y'].astype(int) 
    
    total_months = len(df_monthly)
    
    # 1.1. COMPROBACIÓN DEL MÍNIMO DE MESES PARA VALIDACIÓN
    min_total_months = MIN_MONTHS_REQUIRED + VALIDATION_PERIOD_MONTHS
    if total_months < min_total_months:
        error_msg = f"Datos insuficientes para entrenamiento y prueba (Min: {min_total_months} meses). Solo hay {total_months}."
        error_result = {**initial_metrics, "error": error_msg}
        logging.warning(f" -> {product_id} ERROR: {error_msg}")
        return {
            "product_id": product_id,
            "best_model_config": {"model_type": "None", "params": {}, "betas": None, "regressors": None},
            "metrics": {"OLS": error_result},
            "best_model": "None"
        }
        
    # 2. DIVISIÓN TRAIN/TEST (Out-of-Sample)
    df_train_ols = df_monthly.iloc[:-VALIDATION_PERIOD_MONTHS].copy()
    df_test_ols = df_monthly.iloc[-VALIDATION_PERIOD_MONTHS:].copy()
    
    models_metrics = {}
    
    # ----------------------------------------
    # 3. ENTRENAMIENTO Y PRUEBA OOS (OBTENER MÉTRICAS)
    # ----------------------------------------
    logging.info(f" -> {product_id}: Realizando Validación OOS en {len(df_test_ols)} meses.")
    
    oos_ols_model = OLSRegressor(FINAL_TREND_TYPE, FINAL_INCLUDE_LAG, EXOGENOUS_REGRESSORS)
    oos_ols_model.fit(df_train_ols)
    
    Y_true_ols = df_test_ols['y'].values
    Y_pred_ols = oos_ols_model.predict(df_test_ols)
    
    if len(Y_true_ols) > 0 and oos_ols_model.betas is not None:
        smape_ols = calculate_smape(Y_true_ols, Y_pred_ols)
        rmse_ols = np.sqrt(mean_squared_error(Y_true_ols, Y_pred_ols))
        
        models_metrics["OLS"] = {
            "error": None, 
            "SMAPE_Prueba": f"{smape_ols * 100:.2f}%", 
            "RMSE_Prueba": f"{rmse_ols:.2f}",
            "smape_float_prueba": smape_ols,
            "Note": "Métricas OOS (Log/Exp)"
        }
        logging.info(f" -> {product_id} OLS OOS EXITOSO: SMAPE Prueba={models_metrics['OLS']['SMAPE_Prueba']}")
    else:
        models_metrics["OLS"] = {**initial_metrics, "error": "OLS OOS Failed"}
        
    # ----------------------------------------
    # 4. ENTRENAMIENTO FINAL (Con todos los datos para coeficientes de producción)
    # ----------------------------------------
    
    best_model_name = "OLS_Final_Trained"
    
    final_ols_model = OLSRegressor(FINAL_TREND_TYPE, FINAL_INCLUDE_LAG, EXOGENOUS_REGRESSORS)
    final_ols_model.fit(df_monthly)
    
    if final_ols_model.betas is not None:
        best_model_data = {
            "model_type": best_model_name,
            "params": {'trend_type': FINAL_TREND_TYPE, 'include_lag': FINAL_INCLUDE_LAG, 'last_t_index': final_ols_model._last_t_index},
            "betas": final_ols_model.betas.tolist(),
            "regressors": final_ols_model.regressors,
            "model_object_bytes": None 
        }
        models_metrics["OLS"]["betas_final"] = best_model_data["betas"]
        models_metrics["OLS"]["regressors_final"] = best_model_data["regressors"]
        logging.info(f" -> Producto finalizado ({product_id}): Coeficientes finales listos.")
    else:
        best_model_name = "None"
        best_model_data = {"model_type": "None", "params": {}, "betas": None, "regressors": None}
        models_metrics["OLS"]["error"] = (models_metrics["OLS"].get("error", "") + " | Final Training Failed").strip()
        logging.error(f" -> {product_id}: El entrenamiento OLS final falló.")


    # 5. RETORNO DEL RESULTADO
    return {
        "product_id": product_id,
        "best_model_config": best_model_data,
        "metrics": models_metrics, 
        "best_model": best_model_name
    }

# ====================================================================
# FUNCIÓN PRINCIPAL DE ENTRADA DE DATOS
# ====================================================================

def train_and_save_models_from_data(data: List[SalesData]) -> Union[BytesIO, None]:
    """
    Ejecuta el entrenamiento de modelos (SOLO OLS) para cada producto y guarda la configuración.
    """
    if not data:
        logging.info("La lista de datos de entrada está vacía.")
        return None
        
    logging.info(f"Iniciando entrenamiento con {len(data)} registros de entrada.")
    
    # Conversión de la lista de Pydantic a DataFrame
    df_raw = pd.DataFrame([d.model_dump() for d in data])
    df_raw['ds'] = pd.to_datetime(df_raw['ds'])
    
    logging.info("Nota: Los datos de entrada son tratados como VENTAS MENSUALES.")
    
    all_product_ids = df_raw['product_id'].unique()
    total_products = len(all_product_ids)
    
    products_data = {
        product_id: df_raw[df_raw['product_id'] == product_id].copy() 
        for product_id in all_product_ids
    }
    
    best_model_configs = {}
    metrics_summary = {}
    best_models_selected = {}
    
    final_summary = []

    logging.info(f"Iniciando procesamiento SECUENCIAL de {total_products} productos.")
    
    for i, pid in enumerate(all_product_ids):
        try:
            result = _process_single_product(pid, products_data[pid])
            
            best_model_configs[pid] = result['best_model_config'] 
            metrics_summary[pid] = result['metrics']
            best_models_selected[pid] = result['best_model']

            best_model = result['best_model']
            smape_prueba = result['metrics'].get('OLS', {}).get('SMAPE_Prueba', 'N/A')
            rmse_prueba = result['metrics'].get('OLS', {}).get('RMSE_Prueba', 'N/A')

            final_summary.append({
                "ID": pid,
                "Modelo": best_model,
                "SMAPE_Prueba": smape_prueba,
                "RMSE_Prueba": rmse_prueba
            })
            
            logging.info(f" -> Producto finalizado ({i+1}/{total_products}): {pid} -> Modelo Seleccionado: {result['best_model']}")
            
        except Exception as e:
            logging.error(f"Fallo grave e inesperado al procesar el producto {pid}: {e}")
            
    model_data = {
        "best_model_configs": best_model_configs, 
        "metrics": metrics_summary,
        "best_models_selected": best_models_selected, 
        "frequency": "M", 
        "config": {"model_type": "OLS ONLY (OOS Validation + Final Training)", "trend_type": FINAL_TREND_TYPE, "include_lag": FINAL_INCLUDE_LAG}
    }
    
    buffer = BytesIO()
    joblib.dump(model_data, buffer)
    buffer.seek(0)

    logging.info("\n" + "="*50)
    logging.info(f"ENTRENAMIENTO FINALIZADO. {len(best_model_configs)} configuraciones de modelo generadas.")
    logging.info("RESUMEN DE RESULTADOS POR PRODUCTO (MÉTRICAS DE CONFIANZA OOS):")
    logging.info("="*50)
    
    if final_summary:
        try:
            df_summary = pd.DataFrame(final_summary)
            print(df_summary.to_markdown(index=False))
        except Exception:
            for item in final_summary:
                logging.info(f"ID: {item['ID']} | Modelo: {item['Modelo']} | SMAPE Prueba: {item['SMAPE_Prueba']} | RMSE Prueba: {item['RMSE_Prueba']}")
    else:
        logging.info("No se procesó ningún producto exitosamente.")
        
    logging.info("="*50 + "\n")
    
    return buffer