"""
api.py
------
FastAPI backend for the XENOS ML Platform.

Fixes applied:
  - Model artifacts loaded once at startup and cached in memory (no per-request I/O)
  - All model configuration sourced from config.py (single source of truth)
  - Input validation on retrain endpoint (CSV format + schema checks)
  - Dynamic training log file detection (not hardcoded to v6)
  - CORS configurable via environment variable
  - API key authentication for sensitive endpoints (train, predict)
  - Model cache invalidated on retrain so updated models are used immediately
"""

import os
import re
import io
import glob
import time
import json
import base64
import hashlib
import sqlite3
import urllib.request
import joblib
import pandas as pd
import numpy as np
import shap
import mlflow
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    matthews_corrcoef, log_loss, confusion_matrix, roc_curve,
    precision_recall_curve,
)

from config import (
    MODELS as MODELS_CONFIG, ROOT, DB_PATH, API_KEY, CORS_ORIGINS, MLFLOW_TRACKING_URI,
)
from pipeline.feature_configs import CREDIT_CARD_CONFIG, INSURANCE_CONFIG, CHEQUE_CONFIG, LOAN_CONFIG

from models.credit_card_model import train_credit_card_model
from models.insurance_model import train_insurance_model
from models.cheque_model import train_cheque_model

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(title="Xenos ML API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory model cache — loaded once at startup, invalidated on retrain
# ---------------------------------------------------------------------------
MODEL_CACHE: dict[str, dict[str, Any]] = {}
METRIC_CACHE: dict[str, dict[str, Any]] = {}
SHAP_CACHE: dict[str, dict[str, Any]] = {}

# Map model keys to their training functions
TRAIN_FNS = {
    "credit_card": train_credit_card_model,
    "insurance": train_insurance_model,
    "cheque": train_cheque_model,
}

# Map model keys to feature configs
FEATURE_CONFIGS = {
    "credit_card": CREDIT_CARD_CONFIG,
    "insurance": INSURANCE_CONFIG,
    "cheque": CHEQUE_CONFIG,
    "loan": LOAN_CONFIG,  # retired from the UI, kept for drift/alerts ops coverage
}

# Loan is no longer in MODELS_CONFIG (hidden from the UI) but still monitored.
LOAN_OPS_DATA_PATH = "data/loan/credit_risk_dataset.csv"
LOAN_MODEL_CONFIG = {
    "preprocessor": "saved_models/loan_preprocessor.pkl",
    "model": "saved_models/loan_lgbm_v4.pkl",
    "target": "loan_status",
    "threshold": 0.5650,
    "classes": ["No Default", "Default"],
}

# Models covered by drift/alerts/Grafana ops reporting.
DRIFT_MODELS = list(MODELS_CONFIG.keys()) + ["loan"]

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------
PREDICTIONS_TOTAL = Counter("predictions_total", "Total predictions served", ["model"])
PREDICTION_LATENCY = Histogram(
    "prediction_latency_ms",
    "Prediction latency in milliseconds",
    ["model"],
    buckets=(1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000),
)
TRAINING_RUNS_TOTAL = Counter("training_runs_total", "Total training runs", ["model"])
PREDICTIONS_ERRORS_TOTAL = Counter("predictions_errors_total", "Total failed predictions", ["model"])
MODEL_VERSION_INFO = Gauge("model_version_info", "Deployed model version", ["model", "version"])
FEATURE_DRIFT_PSI = Gauge("feature_drift_psi", "Feature PSI vs training reference", ["model", "feature"])
IMAGE_DRIFT_ZSCORE = Gauge("image_drift_zscore", "Recent image intensity z-score vs baseline", ["model"])
DRIFT_FLAG = Gauge("drift_detected", "Drift alert (1 = drifting)", ["model", "kind"])


def _loan_ops_version() -> str:
    """Version label for the retired loan model (kept for Grafana ops rows)."""
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.MlflowClient(mlflow.tracking.get_tracking_uri())
        versions = client.search_model_versions("name='XENOS-loan'")
        if versions:
            latest = max(versions, key=lambda v: int(v.version))
            return f"v{latest.version}"
    except Exception:
        pass
    return "retired"


def _load_model_cache():
    """Load all model artifacts into memory at startup."""
    for name, config in MODELS_CONFIG.items():
        model_path = ROOT / config["model"]
        prep_path = ROOT / config["preprocessor"]
        if model_path.exists() and prep_path.exists():
            version = _artifact_version(config)
            MODEL_CACHE[name] = {
                "model": joblib.load(model_path),
                "preprocessor": joblib.load(prep_path),
                "version": version,
            }
            MODEL_VERSION_INFO.labels(name, version).set(1)
    # Retired loan model stays visible in ops (Grafana deployed-versions table).
    loan_artifact = ROOT / "saved_models" / "loan_lgbm_v4.pkl"
    if loan_artifact.exists():
        MODEL_VERSION_INFO.labels("loan", _loan_ops_version()).set(1)


def _invalidate_cache(model_name: str):
    """Remove a model from the in-memory cache so the next request loads the updated artifact."""
    MODEL_CACHE.pop(model_name, None)
    METRIC_CACHE.pop(model_name, None)
    SHAP_CACHE.pop(model_name, None)


# ---------------------------------------------------------------------------
# Auth dependency
# ---------------------------------------------------------------------------
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(key: Optional[str] = Security(api_key_header)):
    """Validate API key for sensitive endpoints. Skip if no key is configured (dev mode)."""
    if not API_KEY:
        return
    if key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing API key")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS prediction_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, request_id TEXT NOT NULL,
        model_name TEXT NOT NULL, model_version TEXT NOT NULL, prediction TEXT NOT NULL,
        probability REAL NOT NULL, latency_ms REAL NOT NULL, input_hash TEXT NOT NULL, status TEXT NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS training_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, model_name TEXT NOT NULL,
        model_version_before TEXT NOT NULL, model_version_after TEXT NOT NULL,
        metrics_before TEXT, metrics_after TEXT, dataset_hash_before TEXT, dataset_hash_after TEXT, status TEXT NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS drift_features (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, model_name TEXT NOT NULL,
        features TEXT NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS image_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, model_name TEXT NOT NULL,
        mean_intensity REAL NOT NULL, std_intensity REAL NOT NULL
    )""")
    return conn


def _artifact_version(config: dict) -> str:
    path = ROOT / config["model"]
    return f"local-{datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime('%Y%m%d%H%M')}" if path.exists() else "unavailable"


def _find_latest_training_log() -> Optional[str]:
    """Auto-detect the latest training_log_v*.txt file by version number."""
    pattern = str(ROOT / "training_log_v*.txt")
    files = glob.glob(pattern)
    if not files:
        # Fallback: check for unversioned log
        fallback = ROOT / "training_log.txt"
        return str(fallback) if fallback.exists() else None
    # Sort by version number descending
    def _version(path):
        match = re.search(r"v(\d+)", path)
        return int(match.group(1)) if match else 0
    files.sort(key=_version, reverse=True)
    return files[0]


def dataset_profile(config: dict) -> dict[str, Any]:
    path = ROOT / config["data_path"]
    if not path.exists():
        return {"available": False}
    frame = pd.read_csv(path)
    target = config["target"]
    return {
        "available": True,
        "rows": len(frame),
        "columns": len(frame.columns),
        "dataset_version": hashlib.sha256(path.read_bytes()).hexdigest()[:12],
        "target_distribution": {str(k): int(v) for k, v in frame[target].value_counts(dropna=False).items()},
        "missing_values": int(frame.isna().sum().sum()),
        "updated_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
    }


def representative_sample(frame: pd.DataFrame, config: dict, maximum_rows: int = 5000) -> pd.DataFrame:
    """Create a deterministic, label-preserving sample for dashboard calculations."""
    if len(frame) <= maximum_rows:
        return frame
    feat_config = FEATURE_CONFIGS[config.get("_key", "credit_card")]
    positive = frame[frame[config["target"]] == feat_config["pos_label"]]
    negative = frame[frame[config["target"]] != feat_config["pos_label"]]
    positive_count = min(len(positive), max(1, round(maximum_rows * len(positive) / len(frame))))
    negative_count = min(len(negative), maximum_rows - positive_count)
    return pd.concat([
        positive.sample(n=positive_count, random_state=42),
        negative.sample(n=negative_count, random_state=42),
    ]).sample(frac=1, random_state=42)


def transformed_feature_names(model_name: str, preprocessor: Any, frame: pd.DataFrame) -> list[str]:
    """Return labels in exactly the order emitted by each saved preprocessor."""
    config = FEATURE_CONFIGS[model_name]
    if model_name == "credit_card":
        return [column for column in frame.columns if column not in {config["target"], *config["drop_cols"]}]
    if model_name == "cheque":
        return []
    categorical = list(preprocessor._cat_cols_present)
    numeric = list(preprocessor._num_cols_present)
    engineered = (
        ['claim_to_premium', 'injury_fraction', 'property_fraction', 'vehicle_fraction', 'net_capital']
        if model_name == 'insurance' else ['debt_to_income', 'interest_load']
    )
    return categorical + numeric + engineered


def shap_values_for_positive_class(values: Any) -> np.ndarray:
    """Normalise SHAP's version/model-specific multiclass output to (rows, features)."""
    array = values.values if hasattr(values, "values") else values
    array = np.asarray(array)
    if array.ndim == 3:
        return array[:, :, 1]
    if isinstance(values, list):
        return np.asarray(values[1])
    return array


# ---------------------------------------------------------------------------
# MLflow helpers
# ---------------------------------------------------------------------------
def _search_mlflow_runs(model_name: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
    """Return MLflow runs, optionally filtered to a single model via tag."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    filter_string = f"tags.model_name = '{model_name}'" if model_name else None
    runs = mlflow.search_runs(
        filter_string=filter_string,
        order_by=["start_time DESC"],
        max_results=limit,
    )
    if runs.empty:
        return []
    items = []
    for _, row in runs.iterrows():
        metrics = {
            k.replace("metrics.", ""): float(v)
            for k, v in row.items() if k.startswith("metrics.") and v is not None
        }
        params = {
            k.replace("params.", ""): str(v)
            for k, v in row.items() if k.startswith("params.") and v is not None
        }
        start = row.get("start_time")
        items.append({
            "run_id": str(row["run_id"]),
            "run_name": str(row.get("tags.mlflow.runName") or row.get("run_name") or row["run_id"][:8]),
            "start_time": start.isoformat() if start is not None else None,
            "status": str(row["status"]),
            "metrics": metrics,
            "params": params,
        })
    return items


def _latest_mlflow_run(model_name: str) -> Optional[dict[str, Any]]:
    runs = _search_mlflow_runs(model_name, limit=1)
    return runs[0] if runs else None


def _registry_versions(model_name: str) -> list[dict[str, Any]]:
    """Return registered model versions for a XENOS model from the MLflow registry."""
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.MlflowClient(mlflow.tracking.get_tracking_uri())
        versions = client.search_model_versions(f"name='XENOS-{model_name}'")
        return [
            {
                "version": v.version,
                "stage": v.current_stage,
                "status": v.status,
                "run_id": v.run_id,
                "created_at": v.creation_timestamp,
            }
        for v in sorted(versions, key=lambda x: int(x.version))
    ]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Drift monitoring
# ---------------------------------------------------------------------------
def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two 1-D distributions."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    eps = 1e-6
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    minv = min(expected.min(), actual.min())
    maxv = max(expected.max(), actual.max())
    if maxv - minv < 1e-9:
        maxv = minv + 1.0
    edges = np.linspace(minv, maxv, bins + 1)
    e_pct = np.histogram(expected, bins=edges)[0] / len(expected) + eps
    a_pct = np.histogram(actual, bins=edges)[0] / len(actual) + eps
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def _drift_reference(model_name: str) -> dict[str, np.ndarray]:
    """Sample numeric feature distributions from the training dataset."""
    config = MODELS_CONFIG.get(model_name, {})
    data_path = config.get("data_path") or (LOAN_OPS_DATA_PATH if model_name == "loan" else None)
    feat = FEATURE_CONFIGS[model_name]
    path = ROOT / data_path
    if not path.exists():
        return {}
    try:
        frame = pd.read_csv(path, nrows=20000)
    except Exception:
        return {}
    reference = {}
    for col in feat["num_cols"]:
        if col not in frame.columns:
            continue
        vals = pd.to_numeric(frame[col], errors="coerce").dropna()
        if len(vals) > 50:
            reference[col] = vals.sample(min(2000, len(vals)), random_state=42).to_numpy()
    return reference


def _drift_current(model_name: str, limit: int = 200) -> dict[str, np.ndarray]:
    """Aggregate numeric features from the recent prediction window."""
    conn = db()
    rows = conn.execute(
        "SELECT features FROM drift_features WHERE model_name=? ORDER BY id DESC LIMIT ?",
        (model_name, limit),
    ).fetchall()
    conn.close()
    columns: dict[str, list] = {}
    for r in reversed(rows):
        try:
            feats = json.loads(r["features"])
        except Exception:
            continue
        for k, v in feats.items():
            try:
                columns.setdefault(k, []).append(float(v))
            except (TypeError, ValueError):
                continue
    return {k: np.asarray(v) for k, v in columns.items() if len(v) >= 30}


def compute_tabular_drift(model_name: str) -> dict[str, Any]:
    """Feature-level PSI drift for a tabular model."""
    reference = _drift_reference(model_name)
    current = _drift_current(model_name)
    features: dict[str, Any] = {}
    flagged = False
    for col, ref_vals in reference.items():
        if col not in current:
            continue
        p = _psi(ref_vals, current[col])
        is_drift = p > 0.25
        features[col] = {"psi": round(p, 4), "drift": is_drift}
        FEATURE_DRIFT_PSI.labels(model_name, col).set(p)
        if is_drift:
            flagged = True
    DRIFT_FLAG.labels(model_name, "feature").set(1 if flagged else 0)
    return {
        "model": model_name,
        "kind": "feature_psi",
        "flagged": flagged,
        "features": features,
        "computed_at": now(),
    }


def compute_image_drift(model_name: str) -> dict[str, Any]:
    """Mean/std intensity drift for the image (cheque) model."""
    report = {"model": model_name, "kind": "image_statistics", "flagged": False, "computed_at": now()}
    config = MODELS_CONFIG[model_name]
    try:
        prep = joblib.load(ROOT / config["preprocessor"])
        baseline_mean = float(prep._baseline_mean_intensity)
        baseline_std = float(prep._baseline_std_intensity)
    except Exception:
        return report
    conn = db()
    rows = conn.execute(
        "SELECT mean_intensity FROM image_stats WHERE model_name=? ORDER BY id DESC LIMIT 200",
        (model_name,),
    ).fetchall()
    conn.close()
    if not rows:
        return report
    recent = np.array([r["mean_intensity"] for r in rows])
    recent_mean = float(recent.mean())
    z = (recent_mean - baseline_mean) / (baseline_std + 1e-6)
    flagged = abs(z) > 2.0
    report.update({
        "baseline_mean": round(baseline_mean, 4),
        "baseline_std": round(baseline_std, 4),
        "recent_mean": round(recent_mean, 4),
        "z_score": round(float(z), 3),
        "flagged": flagged,
    })
    IMAGE_DRIFT_ZSCORE.labels(model_name).set(float(z))
    DRIFT_FLAG.labels(model_name, "image").set(1 if flagged else 0)
    return report


def run_drift_update() -> None:
    for name in DRIFT_MODELS:
        try:
            if name == "cheque":
                compute_image_drift(name)
            else:
                compute_tabular_drift(name)
        except Exception:
            pass


def _drift_loop() -> None:
    while True:
        run_drift_update()
        time.sleep(60)


@app.get("/api/drift")
async def drift_report():
    items = {}
    for name in DRIFT_MODELS:
        try:
            items[name] = compute_image_drift(name) if name == "cheque" else compute_tabular_drift(name)
        except Exception as exc:
            items[name] = {"model": name, "error": str(exc)}
    return {"items": items, "generated_at": now()}


# ---------------------------------------------------------------------------
# Core evaluation + SHAP (with caching)
# ---------------------------------------------------------------------------
def explain_model(model_name: str) -> dict[str, Any]:
    config = MODELS_CONFIG[model_name]
    version = _artifact_version(config)
    cached = SHAP_CACHE.get(model_name)
    if cached and cached["version"] == version:
        return cached

    # Image models (CNN) have no tree structure — SHAP does not apply.
    if model_name == "cheque":
        result = {
            "version": version,
            "explainer": "CNN — SHAP not applicable (image model)",
            "evaluated_rows": 0,
            "features": [],
            "generated_at": now(),
        }
        SHAP_CACHE[model_name] = result
        return result

    # Use in-memory cache if available, else fall back to disk load
    if model_name in MODEL_CACHE:
        preprocessor = MODEL_CACHE[model_name]["preprocessor"]
        model = MODEL_CACHE[model_name]["model"]
    else:
        preprocessor = joblib.load(ROOT / config["preprocessor"])
        model = joblib.load(ROOT / config["model"])

    frame = pd.read_csv(ROOT / config["data_path"])
    config_with_key = {**config, "_key": model_name}
    sample = representative_sample(frame, config_with_key, maximum_rows=250)
    X, _ = preprocessor.transform(sample)
    estimator = model
    if hasattr(model, "calibrated_classifiers_"):
        estimator = model.calibrated_classifiers_[0].estimator
    values = shap_values_for_positive_class(shap.TreeExplainer(estimator)(X))
    names = transformed_feature_names(model_name, preprocessor, frame)
    if values.shape[1] != len(names):
        raise RuntimeError(f"SHAP feature shape mismatch: {values.shape[1]} values for {len(names)} names")
    impact = np.abs(values).mean(axis=0)
    result = {
        "version": version,
        "explainer": "TreeExplainer",
        "evaluated_rows": len(sample),
        "features": [
            {"feature": name, "mean_abs_shap": float(score)}
            for name, score in sorted(zip(names, impact), key=lambda item: item[1], reverse=True)
        ],
        "generated_at": now(),
    }
    SHAP_CACHE[model_name] = result
    return result


def evaluate_model(model_name: str) -> dict[str, Any]:
    config = MODELS_CONFIG[model_name]
    version = _artifact_version(config)
    cached = METRIC_CACHE.get(model_name)
    if cached and cached["version"] == version:
        return cached

    if model_name in MODEL_CACHE:
        prep = MODEL_CACHE[model_name]["preprocessor"]
        model = MODEL_CACHE[model_name]["model"]
    else:
        prep = joblib.load(ROOT / config["preprocessor"])
        model = joblib.load(ROOT / config["model"])

    frame = pd.read_csv(ROOT / config["data_path"])
    config_with_key = {**config, "_key": model_name}
    sample = representative_sample(frame, config_with_key)
    X, _ = prep.transform(sample)
    y = (sample[config["target"]].to_numpy() == FEATURE_CONFIGS[model_name]["pos_label"]).astype(int)
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= config["threshold"]).astype(int)
    fpr, tpr, _ = roc_curve(y, probs)
    precision_curve, recall_curve, _ = precision_recall_curve(y, probs)
    cm = confusion_matrix(y, preds, labels=[0, 1]).tolist()
    importance = getattr(model, "feature_importances_", None)
    if importance is None and hasattr(model, "calibrated_classifiers_"):
        estimator = getattr(model.calibrated_classifiers_[0], "estimator", None)
        importance = getattr(estimator, "feature_importances_", None)

    # Build feature importance with real feature names
    feature_names_list = transformed_feature_names(model_name, prep, frame)
    if importance is not None and len(importance) == len(feature_names_list):
        importance_pairs = sorted(zip(feature_names_list, importance), key=lambda x: x[1], reverse=True)[:12]
        feature_importance = [{"feature": name, "importance": float(v)} for name, v in importance_pairs]
    else:
        feature_importance = []

    metric = {
        "version": version,
        "evaluated_rows": len(sample),
        "metrics": {
            "accuracy": accuracy_score(y, preds),
            "precision": precision_score(y, preds, zero_division=0),
            "recall": recall_score(y, preds, zero_division=0),
            "f1": f1_score(y, preds, zero_division=0),
            "roc_auc": roc_auc_score(y, probs),
            "pr_auc": average_precision_score(y, probs),
            "balanced_accuracy": balanced_accuracy_score(y, preds),
            "matthews_correlation": matthews_corrcoef(y, preds),
            "log_loss": log_loss(y, probs, labels=[0, 1]),
        },
        "confusion_matrix": cm,
        "roc_curve": [{"x": float(x), "y": float(z)} for x, z in zip(fpr, tpr)],
        "pr_curve": [{"x": float(x), "y": float(z)} for x, z in zip(recall_curve, precision_curve)],
        "probability_distribution": [
            {"bucket": f"{i/10:.1f}-{(i+1)/10:.1f}", "count": int(((probs >= i/10) & (probs < (i+1)/10)).sum())}
            for i in range(10)
        ],
        "class_distribution": [
            {"name": config["classes"][0], "value": int((y == 0).sum())},
            {"name": config["classes"][1], "value": int((y == 1).sum())},
        ],
        "feature_importance": feature_importance,
        "generated_at": now(),
    }
    METRIC_CACHE[model_name] = metric
    return metric


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    data: list[dict] = Field(min_length=1, max_length=1000)


# ---------------------------------------------------------------------------
# Routes — Public (read-only)
# ---------------------------------------------------------------------------
@app.get("/api/audit-logs")
async def audit_logs(model_name: Optional[str] = None, type: str = "all", limit: int = 50, offset: int = 0):
    """Combined timeline of prediction + training events."""
    conn = db()
    safe_limit = min(limit, 200)
    results = []

    # Fetch prediction events
    if type in ("all", "prediction"):
        if model_name:
            pred_rows = conn.execute(
                "SELECT 'prediction' as event_type, id, created_at, model_name, model_version, "
                "prediction as detail1, probability as detail2, latency_ms as detail3, status "
                "FROM prediction_logs WHERE model_name=? ORDER BY id DESC LIMIT ? OFFSET ?",
                (model_name, safe_limit, offset),
            ).fetchall()
        else:
            pred_rows = conn.execute(
                "SELECT 'prediction' as event_type, id, created_at, model_name, model_version, "
                "prediction as detail1, probability as detail2, latency_ms as detail3, status "
                "FROM prediction_logs ORDER BY id DESC LIMIT ? OFFSET ?",
                (safe_limit, offset),
            ).fetchall()
        for row in pred_rows:
            results.append({
                "type": "prediction", "id": row["id"], "timestamp": row["created_at"],
                "model_name": row["model_name"], "model_version": row["model_version"],
                "detail": f"Predicted: {row['detail1']} (p={row['detail2']:.4f})",
                "latency_ms": row["detail3"], "status": row["status"],
            })

    # Fetch training events
    if type in ("all", "training"):
        if model_name:
            train_rows = conn.execute(
                "SELECT 'training' as event_type, id, created_at, model_name, "
                "model_version_before, model_version_after, metrics_after, status "
                "FROM training_events WHERE model_name=? ORDER BY id DESC LIMIT ? OFFSET ?",
                (model_name, safe_limit, offset),
            ).fetchall()
        else:
            train_rows = conn.execute(
                "SELECT 'training' as event_type, id, created_at, model_name, "
                "model_version_before, model_version_after, metrics_after, status "
                "FROM training_events ORDER BY id DESC LIMIT ? OFFSET ?",
                (safe_limit, offset),
            ).fetchall()
        for row in train_rows:
            results.append({
                "type": "training", "id": row["id"] + 1000000, "timestamp": row["created_at"],
                "model_name": row["model_name"],
                "model_version": f"{row['model_version_before']} → {row['model_version_after']}",
                "detail": f"Retrained: {row['metrics_after']}" if row["metrics_after"] else "Retrained",
                "latency_ms": None, "status": row["status"],
            })

    conn.close()
    # Sort by id descending (combined timeline)
    results.sort(key=lambda x: x["id"], reverse=True)
    return {"items": results[:safe_limit], "total": len(results), "limit": safe_limit, "offset": offset}


def _ping(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status < 400
    except Exception:
        return False


@app.get("/api/health")
async def health():
    services = {
        "fastapi": True,
        "model_artifacts": all((ROOT / c["model"]).exists() for c in MODELS_CONFIG.values()),
        "postgresql": False,
        "mlflow": _ping("http://mlflow:5000/health"),
        "prometheus": _ping("http://prometheus:9090/-/healthy"),
        "grafana": _ping("http://grafana:3000/api/health"),
        "airflow": False,
        "docker": True,
        "evidently": False,
    }
    return {
        "status": "healthy" if services["fastapi"] and services["model_artifacts"] else "degraded",
        "services": services,
        "checked_at": now(),
    }


@app.get("/api/datasets")
async def datasets():
    """Return detailed profiles for all datasets with version history."""
    conn = db()
    result = {}
    for name, config in MODELS_CONFIG.items():
        path = ROOT / config["data_path"]
        if not path.exists():
            result[name] = {"available": False}
            continue
        frame = pd.read_csv(path)
        feat_cfg = FEATURE_CONFIGS[name]
        target = config["target"]
        current_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:12]

        # Build schema info
        schema = []
        for col in frame.columns:
            dtype = "categorical" if col in feat_cfg["cat_cols"] else "numeric" if col in feat_cfg["num_cols"] else "id/drop" if col in feat_cfg.get("drop_cols", []) else "target" if col == target else "other"
            missing = int(frame[col].isna().sum())
            schema.append({"name": col, "type": dtype, "dtype": str(frame[col].dtype), "missing": missing})

        # Get version history from training_events
        history_rows = conn.execute(
            "SELECT created_at, model_version_before, model_version_after, dataset_hash_before, dataset_hash_after "
            "FROM training_events WHERE model_name=? AND dataset_hash_before != '' ORDER BY id DESC LIMIT 5",
            (name,),
        ).fetchall()
        version_history = []
        for row in history_rows:
            if row["dataset_hash_after"] and row["dataset_hash_before"] != row["dataset_hash_after"]:
                version_history.append({
                    "timestamp": row["created_at"],
                    "hash": row["dataset_hash_after"],
                    "model_version": row["model_version_after"],
                })

        result[name] = {
            "name": name,
            "display_name": name.replace("_", " ").title(),
            "path": config["data_path"],
            "available": True,
            "rows": len(frame),
            "columns": len(frame.columns),
            "schema": schema,
            "target": target,
            "target_distribution": {str(k): int(v) for k, v in frame[target].value_counts(dropna=False).items()},
            "missing_values": int(frame.isna().sum().sum()),
            "current_hash": current_hash,
            "version_history": version_history,
            "updated_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        }
    conn.close()
    return result


@app.get("/api/platform/overview")
async def platform_overview():
    evaluations = {name: evaluate_model(name) for name in MODELS_CONFIG}
    all_metrics = [item["metrics"] for item in evaluations.values()]
    conn = db()
    prediction_count = conn.execute(
        "SELECT COUNT(*) FROM prediction_logs WHERE date(created_at) = date('now')"
    ).fetchone()[0]
    conn.close()
    return {
        "models": len(MODELS_CONFIG),
        "production_models": sum((ROOT / c["model"]).exists() for c in MODELS_CONFIG.values()),
        "average": {
            key: sum(m[key] for m in all_metrics) / len(all_metrics)
            for key in ["accuracy", "precision", "recall", "f1"]
        },
        "predictions_today": prediction_count,
        "datasets": {name: dataset_profile(config) for name, config in MODELS_CONFIG.items()},
        "health": await health(),
        "generated_at": now(),
    }


@app.get("/api/models")
async def list_models():
    return [
        {
            "id": name,
            "name": name.replace("_", " ").title(),
            "version": _artifact_version(config),
            "model_type": TRAIN_FNS[name].__module__.split(".")[-1],
            "threshold": config["threshold"],
            "status": "production" if (ROOT / config["model"]).exists() else "unavailable",
            "dataset": dataset_profile(config),
        }
        for name, config in MODELS_CONFIG.items()
    ]


@app.get("/api/models/{model_name}")
async def model_detail(model_name: str):
    if model_name not in MODELS_CONFIG:
        raise HTTPException(status_code=404, detail="Model not found")
    config = MODELS_CONFIG[model_name]
    if not (ROOT / config["model"]).exists():
        raise HTTPException(status_code=404, detail="Model artifact missing")
    latest_run = None
    try:
        latest_run = _latest_mlflow_run(model_name)
    except Exception:
        pass
    return {
        "id": model_name,
        "name": model_name.replace("_", " ").title(),
        "version": _artifact_version(config),
        "status": "production",
        "threshold": config["threshold"],
        "classes": config["classes"],
        "target": config["target"],
        "model_type": TRAIN_FNS[model_name].__module__.split(".")[-1],
        "feature_config": FEATURE_CONFIGS[model_name],
        "dataset": dataset_profile(config),
        "evaluation": evaluate_model(model_name),
        "artifacts": {
            "model": config["model"],
            "preprocessor": config["preprocessor"],
            "mlflow_run": latest_run,
        },
        "registry": {
            "registered_name": f"XENOS-{model_name}",
            "versions": _registry_versions(model_name),
        },
    }


@app.get("/api/models/{model_name}/explainability")
async def model_explainability(model_name: str):
    if model_name not in MODELS_CONFIG:
        raise HTTPException(status_code=404, detail="Model not found")
    try:
        return explain_model(model_name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unable to generate SHAP values: {exc}")


@app.get("/api/prediction-logs")
async def prediction_logs(model_name: Optional[str] = None, limit: int = 50, offset: int = 0):
    conn = db()
    if model_name:
        rows = conn.execute(
            "SELECT * FROM prediction_logs WHERE model_name=? ORDER BY id DESC LIMIT ? OFFSET ?",
            (model_name, min(limit, 200), offset),
        ).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM prediction_logs WHERE model_name=?", (model_name,)).fetchone()[0]
    else:
        rows = conn.execute(
            "SELECT * FROM prediction_logs ORDER BY id DESC LIMIT ? OFFSET ?",
            (min(limit, 200), offset),
        ).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM prediction_logs").fetchone()[0]
    conn.close()
    return {"items": [dict(row) for row in rows], "total": total, "limit": min(limit, 200), "offset": offset}


@app.get("/api/metrics")
async def get_metrics():
    """Extract metrics from the latest training log (auto-detected)."""
    log_path = _find_latest_training_log()
    if not log_path:
        return {"error": "No training log found. Run train_all.py first."}

    try:
        with open(log_path, "r", encoding="utf-8") as f:
            content = f.read()
    except UnicodeDecodeError:
        with open(log_path, "r", encoding="utf-16") as f:
            content = f.read()

    metrics = {}
    blocks = content.split("============================================================")

    for block in blocks:
        if "MODEL 1" in block:
            name = "credit_card"
        elif "MODEL 2" in block:
            name = "insurance"
        elif "MODEL 3" in block:
            name = "cheque"
        else:
            continue

        acc_match = re.search(r"Raw accuracy\s+:\s+([\d\.]+)%", block)
        prec_match = re.search(r"macro avg\s+([\d\.]+)\s+([\d\.]+)\s+([\d\.]+)", block)

        metrics[name] = {
            "accuracy": float(acc_match.group(1)) if acc_match else 0.0,
            "precision": float(prec_match.group(1)) * 100 if prec_match else 0.0,
            "recall": float(prec_match.group(2)) * 100 if prec_match else 0.0,
            "f1": float(prec_match.group(3)) * 100 if prec_match else 0.0,
            "logs": block.strip(),
        }

    return metrics


@app.get("/api/mlflow/runs/{model_name}")
async def mlflow_runs(model_name: str, limit: int = 50):
    """Return MLflow training runs for a specific model."""
    if model_name not in MODELS_CONFIG:
        raise HTTPException(status_code=404, detail="Model not found")
    try:
        items = _search_mlflow_runs(model_name, limit=min(limit, 200))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unable to query MLflow: {exc}")
    return {"model_name": model_name, "runs": items}


@app.get("/api/mlflow/experiments")
async def mlflow_experiments():
    """Return MLflow experiment summaries with latest metrics per run group."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    try:
        experiments = mlflow.search_experiments()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unable to query MLflow: {exc}")
    items = []
    for experiment in experiments:
        runs = _search_mlflow_runs(limit=100)
        experiment_runs = [r for r in runs if r["run_name"].startswith(_experiment_prefix(experiment.name))]
        items.append({
            "experiment_id": experiment.experiment_id,
            "name": experiment.name,
            "run_count": len(experiment_runs),
            "latest_run": experiment_runs[0] if experiment_runs else None,
        })
    return {"experiments": items}


def _experiment_prefix(experiment_name: str) -> str:
    """Map a default MLflow experiment name back to a model run-name prefix."""
    lower = experiment_name.lower()
    if "credit" in lower:
        return "credit_card-"
    if "insurance" in lower:
        return "insurance-"
    if "cheque" in lower:
        return "cheque-"
    return ""


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus text-format metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------------------
# Routes — Protected (require API key in production)
# ---------------------------------------------------------------------------
def _image_row_to_tensor(row: dict) -> np.ndarray:
    """Decode a base64 image row into a 128x128 normalized grayscale tensor."""
    payload = (row.get("image_base64") or row.get("image") or "").split(",")[-1]
    if not payload:
        raise HTTPException(status_code=422, detail="Cheque prediction expects an 'image_base64' field per row")
    try:
        decoded = base64.b64decode(payload, validate=True)
    except Exception:
        raise HTTPException(status_code=422, detail="Invalid base64 image payload")
    try:
        from PIL import Image
        with Image.open(io.BytesIO(decoded)) as img:
            img = img.convert("L").resize((128, 128), Image.BILINEAR)
            return np.asarray(img, dtype=np.float32) / 255.0
    except Exception:
        raise HTTPException(status_code=422, detail="Unable to decode image — expected a valid PNG/JPEG")


@app.post("/api/predict/{model_name}")
async def predict(model_name: str, req: PredictRequest, _key: Optional[str] = Depends(verify_api_key)):
    # Retired loan model is routed to its hidden ops endpoint (not in MODELS_CONFIG).
    if model_name == "loan":
        return await predict_loan(req, _key)
    if model_name not in MODELS_CONFIG:
        raise HTTPException(status_code=404, detail="Model not found")

    config = MODELS_CONFIG[model_name]
    if not (ROOT / config["preprocessor"]).exists() or not (ROOT / config["model"]).exists():
        raise HTTPException(status_code=400, detail="Model or preprocessor artifacts missing. Train first.")

    # Image models receive base64-encoded signature images, not feature rows.
    if model_name == "cheque":
        try:
            started = time.perf_counter()
            request_id = hashlib.sha256(f"{now()}:{model_name}:{len(req.data)}".encode()).hexdigest()[:16]
            tensors = np.stack([_image_row_to_tensor(row) for row in req.data]).reshape(-1, 128, 128, 1)
            if model_name in MODEL_CACHE:
                model = MODEL_CACHE[model_name]["model"]
            else:
                model = joblib.load(ROOT / config["model"])
            y_prob = model.predict_proba(tensors)[:, 1]
            y_pred = (y_prob >= config["threshold"]).astype(int)
            results = [
                {"prediction": config["classes"][int(p)], "probability": float(prob), "raw_features": row}
                for prob, p, row in zip(y_prob, y_pred, req.data)
            ]
            latency_ms = (time.perf_counter() - started) * 1000
            PREDICTIONS_TOTAL.labels(model_name).inc(len(results))
            PREDICTION_LATENCY.labels(model_name).observe(latency_ms)
            conn = db()
            for result, row, t in zip(results, req.data, tensors):
                input_hash = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()
                conn.execute(
                    "INSERT INTO prediction_logs (created_at,request_id,model_name,model_version,prediction,probability,latency_ms,input_hash,status) VALUES (?,?,?,?,?,?,?,?,?)",
                    (now(), request_id, model_name, _artifact_version(config), result["prediction"], result["probability"], latency_ms / max(1, len(results)), input_hash, "success"),
                )
                conn.execute(
                    "INSERT INTO image_stats (created_at,model_name,mean_intensity,std_intensity) VALUES (?,?,?,?)",
                    (now(), model_name, float(t.mean()), float(t.std())),
                )
            conn.commit()
            conn.close()
            return {
                "request_id": request_id,
                "model_version": _artifact_version(config),
                "threshold": config["threshold"],
                "latency_ms": latency_ms,
                "results": results,
            }
        except HTTPException:
            raise
        except Exception as e:
            PREDICTIONS_ERRORS_TOTAL.labels(model_name).inc()
            raise HTTPException(status_code=500, detail=str(e))

    try:
        started = time.perf_counter()
        request_id = hashlib.sha256(f"{now()}:{model_name}:{len(req.data)}".encode()).hexdigest()[:16]

        # Use in-memory cache if available, else load from disk
        if model_name in MODEL_CACHE:
            prep = MODEL_CACHE[model_name]["preprocessor"]
            model = MODEL_CACHE[model_name]["model"]
        else:
            prep = joblib.load(ROOT / config["preprocessor"])
            model = joblib.load(ROOT / config["model"])

        df = pd.DataFrame(req.data)
        required = FEATURE_CONFIGS[model_name]["num_cols"] + FEATURE_CONFIGS[model_name]["cat_cols"]
        missing = sorted(set(required) - set(df.columns))
        if missing:
            raise HTTPException(status_code=422, detail=f"Missing required feature columns: {', '.join(missing)}")

        # Inject dummy target column if missing (preprocessor expects it)
        if config["target"] not in df.columns:
            df[config["target"]] = 0

        X, _ = prep.transform(df)
        y_prob = model.predict_proba(X)[:, 1]
        y_pred = (y_prob >= config["threshold"]).astype(int)

        results = []
        for i in range(len(y_pred)):
            results.append({
                "prediction": config["classes"][y_pred[i]],
                "probability": float(y_prob[i]),
                "raw_features": req.data[i],
            })

        latency_ms = (time.perf_counter() - started) * 1000
        PREDICTIONS_TOTAL.labels(model_name).inc(len(results))
        PREDICTION_LATENCY.labels(model_name).observe(latency_ms)
        conn = db()
        num_cols = FEATURE_CONFIGS[model_name]["num_cols"]
        for result, row in zip(results, req.data):
            input_hash = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()
            conn.execute(
                "INSERT INTO prediction_logs (created_at,request_id,model_name,model_version,prediction,probability,latency_ms,input_hash,status) VALUES (?,?,?,?,?,?,?,?,?)",
                (now(), request_id, model_name, _artifact_version(config), result["prediction"], result["probability"], latency_ms / max(1, len(results)), input_hash, "success"),
            )
            feats = {c: row.get(c) for c in num_cols if row.get(c) is not None}
            if feats:
                conn.execute(
                    "INSERT INTO drift_features (created_at,model_name,features) VALUES (?,?,?)",
                    (now(), model_name, json.dumps(feats, default=str)),
                )
        conn.commit()
        conn.close()
        return {
            "request_id": request_id,
            "model_version": _artifact_version(config),
            "threshold": config["threshold"],
            "latency_ms": latency_ms,
            "results": results,
        }

    except HTTPException:
        raise
    except Exception as e:
        PREDICTIONS_ERRORS_TOTAL.labels(model_name).inc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/loan")
async def predict_loan(req: PredictRequest, _key: Optional[str] = Depends(verify_api_key)):
    """Hidden ops endpoint for the retired loan model — keeps Grafana rows + drift alive."""
    config = LOAN_MODEL_CONFIG
    if not (ROOT / config["preprocessor"]).exists() or not (ROOT / config["model"]).exists():
        raise HTTPException(status_code=400, detail="Loan artifacts missing.")
    try:
        started = time.perf_counter()
        request_id = hashlib.sha256(f"{now()}:loan:{len(req.data)}".encode()).hexdigest()[:16]
        prep = joblib.load(ROOT / config["preprocessor"])
        model = joblib.load(ROOT / config["model"])
        df = pd.DataFrame(req.data)
        required = FEATURE_CONFIGS["loan"]["num_cols"] + FEATURE_CONFIGS["loan"]["cat_cols"]
        missing = sorted(set(required) - set(df.columns))
        if missing:
            raise HTTPException(status_code=422, detail=f"Missing required feature columns: {', '.join(missing)}")
        if config["target"] not in df.columns:
            df[config["target"]] = 0
        X, _ = prep.transform(df)
        y_prob = model.predict_proba(X)[:, 1]
        y_pred = (y_prob >= config["threshold"]).astype(int)
        results = [
            {"prediction": config["classes"][int(p)], "probability": float(prob), "raw_features": row}
            for prob, p, row in zip(y_prob, y_pred, req.data)
        ]
        latency_ms = (time.perf_counter() - started) * 1000
        PREDICTIONS_TOTAL.labels("loan").inc(len(results))
        PREDICTION_LATENCY.labels("loan").observe(latency_ms)
        conn = db()
        num_cols = FEATURE_CONFIGS["loan"]["num_cols"]
        for result, row in zip(results, req.data):
            input_hash = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()
            conn.execute(
                "INSERT INTO prediction_logs (created_at,request_id,model_name,model_version,prediction,probability,latency_ms,input_hash,status) VALUES (?,?,?,?,?,?,?,?,?)",
                (now(), request_id, "loan", _loan_ops_version(), result["prediction"], result["probability"], latency_ms / max(1, len(results)), input_hash, "success"),
            )
            feats = {c: row.get(c) for c in num_cols if row.get(c) is not None}
            if feats:
                conn.execute(
                    "INSERT INTO drift_features (created_at,model_name,features) VALUES (?,?,?)",
                    (now(), "loan", json.dumps(feats, default=str)),
                )
        conn.commit()
        conn.close()
        return {
            "request_id": request_id,
            "model_version": _loan_ops_version(),
            "threshold": config["threshold"],
            "latency_ms": latency_ms,
            "results": results,
        }
    except HTTPException:
        raise
    except Exception as e:
        PREDICTIONS_ERRORS_TOTAL.labels("loan").inc()
        raise HTTPException(status_code=500, detail=str(e))


def _champion_auc(model_name: str, exclude_run_id: Optional[str] = None) -> Optional[float]:
    """Return the best ROC-AUC among already-registered XENOS-{model} versions."""
    best = None
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.MlflowClient(mlflow.tracking.get_tracking_uri())
        versions = client.search_model_versions(f"name='XENOS-{model_name}'")
        for v in versions:
            if exclude_run_id and v.run_id == exclude_run_id:
                continue
            try:
                run = client.get_run(v.run_id)
                auc = run.data.metrics.get("roc_auc")
            except Exception:
                continue
            if auc is not None:
                best = max(best, float(auc)) if best is not None else float(auc)
    except Exception:
        pass
    return best


def _quality_gate(model_name: str, results: dict) -> dict[str, Any]:
    """Evaluate a freshly trained model against its quality gate and champion."""
    config = MODELS_CONFIG[model_name]
    min_acc = float(config.get("min_accuracy", 90.0))
    acc = float(results.get("raw_accuracy", 0.0))
    auc = float(results.get("roc_auc", 0.0))
    passed = acc >= min_acc and auc >= 0.5
    run = _latest_mlflow_run(model_name)
    champion = _champion_auc(model_name, exclude_run_id=run["run_id"] if run else None)
    beats_champion = champion is None or auc >= champion - 1e-6
    promoted = passed and beats_champion

    if run:
        try:
            client = mlflow.MlflowClient(mlflow.tracking.get_tracking_uri())
            client.set_tag(run["run_id"], "quality_gate_passed", str(promoted))
            client.set_tag(run["run_id"], "quality_gate_min_accuracy", str(min_acc))
            client.set_tag(run["run_id"], "quality_gate_champion_auc", "none" if champion is None else str(champion))
        except Exception:
            pass

    return {
        "passed": passed,
        "promoted": promoted,
        "beats_champion": beats_champion,
        "raw_accuracy": acc,
        "roc_auc": auc,
        "min_accuracy": min_acc,
        "champion_roc_auc": champion,
    }


@app.post("/api/train/{model_name}/rerun")
async def rerun(model_name: str, _key: Optional[str] = Depends(verify_api_key)):
    """Retrain model on its existing dataset without requiring file upload."""
    if model_name not in MODELS_CONFIG:
        raise HTTPException(status_code=404, detail="Model not found")
    config = MODELS_CONFIG[model_name]
    data_path = ROOT / config["data_path"]
    if not data_path.exists():
        raise HTTPException(status_code=400, detail=f"No dataset found at {config['data_path']}")

    # Capture metrics before retraining
    metrics_before = None
    version_before = _artifact_version(config)
    try:
        eval_data = evaluate_model(model_name)
        metrics_before = json.dumps(eval_data["metrics"])
    except Exception:
        pass

    dataset_hash_before = hashlib.sha256(data_path.read_bytes()).hexdigest()[:12]

    try:
        train_fn = TRAIN_FNS[model_name]
        results = train_fn(verbose=True)
        TRAINING_RUNS_TOTAL.labels(model_name).inc()

        _invalidate_cache(model_name)
        MODEL_CACHE[model_name] = {
            "model": joblib.load(ROOT / config["model"]),
            "preprocessor": joblib.load(ROOT / config["preprocessor"]),
            "version": _artifact_version(config),
        }

        version_after = _artifact_version(config)
        MODEL_VERSION_INFO.labels(model_name, version_after).set(1)
        gate = _quality_gate(model_name, results)
        metrics_after = json.dumps({k: v for k, v in results.items() if k != "model"})
        dataset_hash_after = hashlib.sha256(data_path.read_bytes()).hexdigest()[:12]

        # Log training event
        conn = db()
        conn.execute(
            "INSERT INTO training_events (created_at,model_name,model_version_before,model_version_after,"
            "metrics_before,metrics_after,dataset_hash_before,dataset_hash_after,status) VALUES (?,?,?,?,?,?,?,?,?)",
            (now(), model_name, version_before, version_after, metrics_before or "{}",
             metrics_after, dataset_hash_before, dataset_hash_after, "success"),
        )
        conn.commit()
        conn.close()

        return {"message": f"Successfully retrained {model_name}!", "metrics": results, "quality_gate": gate}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/train/{model_name}")
async def train(model_name: str, file: UploadFile = File(...), _key: Optional[str] = Depends(verify_api_key)):
    if model_name not in MODELS_CONFIG:
        raise HTTPException(status_code=404, detail="Model not found")

    config = MODELS_CONFIG[model_name]

    if model_name == "cheque":
        raise HTTPException(
            status_code=422,
            detail="Image models retrain on the bundled signature dataset via /api/train/cheque/rerun",
        )

    # --- Input validation ---
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=422, detail="Uploaded file must be a .csv file")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=422, detail="Uploaded file is empty")
    if len(content) > 100 * 1024 * 1024:  # 100 MB limit
        raise HTTPException(status_code=422, detail="File too large (max 100 MB)")

    # Validate CSV structure by attempting to parse it
    try:
        test_df = pd.read_csv(pd.io.common.BytesIO(content), nrows=5)
    except Exception:
        raise HTTPException(status_code=422, detail="Uploaded file is not a valid CSV")

    # Validate that required columns are present
    feat_config = FEATURE_CONFIGS[model_name]
    required_cols = set(feat_config["num_cols"] + feat_config["cat_cols"] + [config["target"]])
    actual_cols = set(test_df.columns)
    missing_cols = required_cols - actual_cols
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required columns: {', '.join(sorted(missing_cols))}. "
                   f"Expected {len(required_cols)} columns, found {len(actual_cols)}.",
        )

    # Capture metrics before retraining
    metrics_before = None
    version_before = _artifact_version(config)
    try:
        eval_data = evaluate_model(model_name)
        metrics_before = json.dumps(eval_data["metrics"])
    except Exception:
        pass

    dataset_hash_before = hashlib.sha256(Path(ROOT / config["data_path"]).read_bytes()).hexdigest()[:12] if Path(ROOT / config["data_path"]).exists() else "new"

    try:
        # Save validated file
        with open(ROOT / config["data_path"], "wb") as f:
            f.write(content)

        # Trigger training
        train_fn = TRAIN_FNS[model_name]
        results = train_fn(verbose=True)

        # Invalidate caches so the updated model is loaded on next request
        _invalidate_cache(model_name)
        # Reload into memory cache
        MODEL_CACHE[model_name] = {
            "model": joblib.load(ROOT / config["model"]),
            "preprocessor": joblib.load(ROOT / config["preprocessor"]),
            "version": _artifact_version(config),
        }

        version_after = _artifact_version(config)
        metrics_after = json.dumps({k: v for k, v in results.items() if k != "model"})
        dataset_hash_after = hashlib.sha256(Path(ROOT / config["data_path"]).read_bytes()).hexdigest()[:12]

        # Log training event
        conn = db()
        conn.execute(
            "INSERT INTO training_events (created_at,model_name,model_version_before,model_version_after,"
            "metrics_before,metrics_after,dataset_hash_before,dataset_hash_after,status) VALUES (?,?,?,?,?,?,?,?,?)",
            (now(), model_name, version_before, version_after, metrics_before or "{}",
             metrics_after, dataset_hash_before, dataset_hash_after, "success"),
        )
        conn.commit()
        conn.close()

        return {
            "message": f"Successfully retrained {model_name} model!",
            "metrics": results,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Serve compiled React frontend
# ---------------------------------------------------------------------------
FRONTEND_DIST = ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    @app.get("/", include_in_schema=False)
    async def dashboard():
        return FileResponse(FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-store"})

    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="dashboard")


# ---------------------------------------------------------------------------
# Startup event — load models into memory
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup_event():
    _load_model_cache()
    import threading
    threading.Thread(target=_drift_loop, daemon=True).start()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000)
