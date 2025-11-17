# Usa una imagen base ligera de Python
FROM python:3.11-slim

# Establece el directorio de trabajo dentro del contenedor
WORKDIR /app

# Copia los archivos de dependencia y luego instala.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia el resto de la aplicación (código, modelo joblib, etc.)
COPY . .

# Expone el puerto por defecto de Uvicorn
EXPOSE 8000

# Comando para iniciar el servidor Uvicorn cuando el contenedor se ejecute
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]