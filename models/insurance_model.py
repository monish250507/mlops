"""
insurance_model.py  (v5)
------------------------
BalancedRandomForestClassifier for insurance claim fraud detection.

Dataset  : data/insurance/insurance_claims.csv
Target   : fraud_reported  (Y=fraud, N=legit)
Challenge: Only 1,000 rows, 24.7% fraud.

Strategy (v5)
-------------
1. InsurancePreprocessor v2 — 5 engineered ratio features.
2. 70/15/15 stratified train/val/test split.
3. BalancedRandomForestClassifier — randomly under-samples each bootstrap
   sample so every tree trains on a perfectly balanced subset.
   1000 trees with max_depth=None to maximise signal capture.
4. Threshold tuning on VALIDATION set (no data leakage).
5. Final evaluation on held-out test set.
6. Write tuned threshold back to config.py.
"""

import os
import joblib
import numpy as np
import pandas as pd
import mlflow
from mlflow.pyfunc import PythonModel

from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    roc_auc_score,
)

from config import MLFLOW_TRACKING_URI
from pipeline.preprocessor import InsurancePreprocessor


class _RegistryModel(PythonModel):
    """Self-contained wrapper so each training run registers a loadable MLflow model."""
    def __init__(self, model_path: str, prep_path: str):
        self.model_path = model_path
        self.prep_path = prep_path

    def load_context(self, context):
        self._model = joblib.load(context.artifacts["model"])
        self._prep = joblib.load(context.artifacts["prep"])

    def predict(self, context, model_input):
        if not isinstance(model_input, pd.DataFrame):
            model_input = pd.DataFrame(model_input)
        X, _ = self._prep.transform(model_input)
        return self._model.predict_proba(X)[:, 1]

# ---------------------------------------------------------------------------
DATA_PATH   = os.path.join("data", "insurance", "insurance_claims.csv")
MODEL_PATH  = os.path.join("saved_models", "insurance_brf.pkl")
PIPE_PATH   = os.path.join("saved_models", "insurance_preprocessor.pkl")
RANDOM_SEED = 42
# ---------------------------------------------------------------------------


def _update_config_threshold(threshold: float) -> None:
    """Write the tuned threshold back to config.py so api.py and test_models.py stay in sync."""
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()

    import re
    pattern = r'("insurance":\s*\{[^}]*"threshold":\s*)([\d.]+)'
    replacement = rf'\g<1>{threshold:.4f}'
    new_content = re.sub(pattern, replacement, content, count=1, flags=re.DOTALL)

    with open(config_path, "w", encoding="utf-8") as f:
        f.write(new_content)


def train_insurance_model(verbose: bool = True) -> dict:
    """Train BalancedRandomForestClassifier for insurance fraud. Returns metrics dict."""

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.start_run(run_name="insurance-brf")
    mlflow.set_tag("model_name", "insurance")
    mlflow.log_params({
        "model": "BalancedRandomForestClassifier",
        "n_estimators": 1000,
        "max_depth": None,
        "max_features": "sqrt",
        "sampling_strategy": "all",
        "replacement": True,
        "bootstrap": True,
        "class_weight": "balanced_subsample",
        "split": "70/15/15",
    })

    print("\n" + "=" * 60)
    print("  MODEL 2 -- Insurance Claim Fraud  (BalancedRandomForest)")
    print("=" * 60)

    # ---- Load ---------------------------------------------------------------
    df = pd.read_csv(DATA_PATH)
    print(f"  Loaded {len(df):,} rows x {df.shape[1]} cols")

    # ---- Preprocess (v2 -- with engineered features) -------------------------
    preprocessor = InsurancePreprocessor()
    X, y = preprocessor.fit_transform(df)
    print(f"  Feature matrix: {X.shape}  |  Fraud rate: {y.mean()*100:.1f}%")

    # ---- 3-way split: 70 / 15 / 15 ----------------------------------------
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_temp
    )
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print(f"  Train fraud: {y_train.sum()} / {len(y_train)}")

    # ---- BalancedRandomForestClassifier -------------------------------------
    model = BalancedRandomForestClassifier(
        n_estimators=1000,
        max_depth=None,
        max_features="sqrt",
        min_samples_leaf=1,
        sampling_strategy="all",
        replacement=True,
        bootstrap=True,
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    print("  Fitting BalancedRandomForestClassifier (1000 trees)...")
    model.fit(X_train, y_train)

    # ---- Threshold tuning on VALIDATION set (no data leakage) ---------------
    y_val_prob = model.predict_proba(X_val)[:, 1]
    best_thresh, best_score = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.005):
        y_pred_t = (y_val_prob >= t).astype(int)
        score = accuracy_score(y_val, y_pred_t)
        if score > best_score:
            best_score, best_thresh = score, t

    # ---- Final evaluation on HELD-OUT TEST set ------------------------------
    y_test_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_test_prob >= best_thresh).astype(int)
    raw_acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_test_prob)

    if verbose:
        print(f"\n  Best threshold : {best_thresh:.3f}")
        print(f"  Raw accuracy   : {raw_acc*100:.2f}%")
        print(f"  Balanced acc   : {bal_acc*100:.2f}%")
        print(f"  ROC-AUC        : {roc_auc:.4f}")
        print("\n  Classification Report:")
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    # ---- Save artifacts -----------------------------------------------------
    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(preprocessor, PIPE_PATH)
    print(f"  [OK] Model saved -> {MODEL_PATH}")

    # ---- Sync threshold to centralized config --------------------------------
    _update_config_threshold(best_thresh)
    print(f"  [OK] Threshold {best_thresh:.4f} written to config.py")

    mlflow.log_metrics({
        "raw_accuracy": raw_acc,
        "balanced_accuracy": bal_acc,
        "roc_auc": roc_auc,
        "threshold": best_thresh,
    })
    mlflow.log_artifact(MODEL_PATH)
    mlflow.log_artifact(PIPE_PATH)

    mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=_RegistryModel(MODEL_PATH, PIPE_PATH),
        artifacts={"model": MODEL_PATH, "prep": PIPE_PATH},
        registered_model_name="XENOS-insurance",
        pip_requirements=["joblib", "pandas", "numpy", "scikit-learn", "imbalanced-learn"],
    )
    mlflow.end_run()

    return {
        "model": "BalancedRF (Insurance Fraud)",
        "raw_accuracy": round(raw_acc * 100, 2),
        "balanced_accuracy": round(bal_acc * 100, 2),
        "roc_auc": round(roc_auc, 4),
        "threshold": best_thresh,
    }


if __name__ == "__main__":
    train_insurance_model()
