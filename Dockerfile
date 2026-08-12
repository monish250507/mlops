# Stage 1: build React frontend
FROM node:22-alpine AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python runtime (versions pinned to match saved .pkl artifacts)
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
# Core numeric stack (pinned to match saved .pkl artifacts)
RUN pip install --no-cache-dir --timeout 120 --retries 5 \
        "numpy==1.26.4" "pandas==2.1.4" "scikit-learn==1.3.2" "joblib==1.3.2"
# FastAPI serving stack
RUN pip install --no-cache-dir --timeout 120 --retries 5 \
        "fastapi" "uvicorn[standard]" "python-multipart" "prometheus_client"
# Boosted trees + resampling
RUN pip install --no-cache-dir --timeout 120 --retries 5 \
        "xgboost==2.1.1" "lightgbm==4.6.0" "imbalanced-learn>=0.11.0"
# MLflow tracking + registry
RUN pip install --no-cache-dir --timeout 120 --retries 5 "mlflow==3.1.4"
# SHAP explainability
RUN pip install --no-cache-dir --timeout 120 --retries 5 "shap==0.49.1"
# TensorFlow CPU for the cheque/signature CNN.
# Tries PyPI first; falls back to the vendored wheel (present only in local build
# contexts where the VM network to PyPI is unreliable).
COPY wheels/ ./wheels/
RUN (pip install --no-cache-dir --timeout 180 --retries 6 "tensorflow-cpu==2.16.1" && echo "[TF] installed from PyPI") \
    || (if ls wheels/tensorflow-2.16.1-cp311*.whl >/dev/null 2>&1; then \
          pip install --no-cache-dir --timeout 120 --retries 5 wheels/tensorflow-2.16.1-cp311*.whl; \
        else \
          echo "[TF] ERROR: PyPI unreachable and no vendored wheel in build context"; exit 1; \
        fi)
# Image decoding
RUN pip install --no-cache-dir --timeout 120 --retries 5 "Pillow==10.3.0"
# Re-enforce training-version sklearn/joblib/imblearn (mlflow/shap/imblearn layers
# pull newer sklearn by default, which cannot unpickle the saved artifacts).
RUN pip install --no-cache-dir --timeout 120 --retries 5 \
        "scikit-learn==1.3.2" "joblib==1.3.2" "imbalanced-learn==0.12.4"

COPY api.py config.py train_all.py test_models.py ./
COPY pipeline/ ./pipeline/
COPY models/ ./models/
COPY --from=frontend /build/dist ./frontend/dist

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
