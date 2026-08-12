"""
config.py
---------
Single source of truth for all model configurations, thresholds, paths,
and class labels. Imported by api.py, test_models.py, and train_all.py
to eliminate duplication and threshold drift.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
API_KEY = os.environ.get("XENOS_API_KEY", "")
CORS_ORIGINS = os.environ.get("XENOS_CORS_ORIGINS", "*").split(",")
DB_PATH = ROOT / "platform_events.sqlite3"
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", str(ROOT / "mlruns"))

# ---------------------------------------------------------------------------
# Per-model configuration
# Each entry defines paths, thresholds, class labels, and data schema.
# Thresholds are the canonical values used everywhere -- api.py, test_models.py,
# and the training scripts write back their tuned thresholds here after retrain.
# ---------------------------------------------------------------------------
MODELS = {
    "credit_card": {
        "preprocessor": "saved_models/credit_card_preprocessor.pkl",
        "model": "saved_models/credit_card_xgb.pkl",
        "target": "Class",
        "threshold": 0.2710,
        "classes": ["Legit", "Fraud"],
        "data_path": "data/credit_card/creditcard.csv",
        "min_accuracy": 95.0,
    },
    "insurance": {
        "preprocessor": "saved_models/insurance_preprocessor.pkl",
        "model": "saved_models/insurance_brf.pkl",
        "target": "fraud_reported",
        "threshold": 0.5650,
        "classes": ["Legit", "Fraud"],
        "data_path": "data/insurance/insurance_claims.csv",
        "min_accuracy": 80.0,
    },
    "cheque": {
        "preprocessor": "saved_models/cheque_preprocessor.pkl",
        "model": "saved_models/cheque_cnn.pkl",
        "target": "label",
        "threshold": 0.2600,
        "classes": ["Genuine", "Forged"],
        "data_path": "data/cnn/manifest.csv",
        "min_accuracy": 88.0,
    },
}
