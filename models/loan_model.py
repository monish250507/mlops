"""
loan_model.py  (v5)
-------------------
LightGBM + sample_weight + CalibratedClassifierCV for credit-risk detection.

Dataset  : data/loan/credit_risk_dataset.csv
Target   : loan_status  (1=default, 0=healthy)

Strategy (v5)
-------------
1. LoanPreprocessor v2 — engineered features (debt_to_income, interest_load).
2. 70 / 15 / 15 split:
     - 70% train  — model fitting
     - 15% val    — calibration + threshold tuning (held out from training)
     - 15% test   — final unbiased evaluation
3. LightGBM with best params from v3 search + compute_sample_weight('balanced')
   instead of is_unbalance=True.  This produces MUCH better calibrated probs.
4. CalibratedClassifierCV(method='isotonic', cv='prefit') on val set to fix
   probability scale.
5. Threshold tuning on VALIDATION set (no data leakage).
6. Final evaluation on held-out test set.
7. Write tuned threshold back to config.py.
"""

import os
import joblib
import numpy as np
import pandas as pd
import mlflow
from mlflow.pyfunc import PythonModel

import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    roc_auc_score,
)

from config import MLFLOW_TRACKING_URI
from pipeline.preprocessor import LoanPreprocessor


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
DATA_PATH   = os.path.join("data", "loan", "credit_risk_dataset.csv")
MODEL_PATH  = os.path.join("saved_models", "loan_lgbm_v4.pkl")
PIPE_PATH   = os.path.join("saved_models", "loan_preprocessor.pkl")
RANDOM_SEED = 42

# Best hyperparameters from v3 RandomizedSearchCV
BEST_PARAMS = {
    "subsample":         1.0,
    "reg_lambda":        0.0,
    "reg_alpha":         0.5,
    "num_leaves":        63,
    "n_estimators":      800,
    "min_split_gain":    0.05,
    "min_child_samples": 10,
    "max_depth":         6,
    "learning_rate":     0.05,
    "colsample_bytree":  0.7,
}
# ---------------------------------------------------------------------------


def _update_config_threshold(threshold: float) -> None:
    """Write the tuned threshold back to config.py so api.py and test_models.py stay in sync."""
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()

    import re
    pattern = r'("loan":\s*\{[^}]*"threshold":\s*)([\d.]+)'
    replacement = rf'\g<1>{threshold:.4f}'
    new_content = re.sub(pattern, replacement, content, count=1, flags=re.DOTALL)

    with open(config_path, "w", encoding="utf-8") as f:
        f.write(new_content)


def train_loan_model(verbose: bool = True) -> dict:
    """Train calibrated LightGBM credit risk model. Returns metrics dict."""

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.start_run(run_name="loan-lgbm-calibrated")
    mlflow.set_tag("model_name", "loan")
    mlflow.log_params({
        "model": "LGBMClassifier + CalibratedClassifierCV(isotonic)",
        "num_leaves": BEST_PARAMS["num_leaves"],
        "max_depth": BEST_PARAMS["max_depth"],
        "learning_rate": BEST_PARAMS["learning_rate"],
        "n_estimators": BEST_PARAMS["n_estimators"],
        "subsample": BEST_PARAMS["subsample"],
        "colsample_bytree": BEST_PARAMS["colsample_bytree"],
        "class_weight": "balanced_sample_weight",
        "calibration": "isotonic",
        "split": "70/15/15",
    })

    print("\n" + "=" * 60)
    print("  MODEL 3 -- Loan / Credit Risk  (LightGBM + Calibration)")
    print("=" * 60)

    # ---- Load ---------------------------------------------------------------
    df = pd.read_csv(DATA_PATH)
    print(f"  Loaded {len(df):,} rows x {df.shape[1]} cols")

    # ---- Preprocess (v2 -- with engineered features) -------------------------
    preprocessor = LoanPreprocessor()
    X, y = preprocessor.fit_transform(df)
    print(f"  Feature matrix: {X.shape}  |  Default rate: {y.mean()*100:.1f}%")

    # ---- 3-way split: 70 / 15 / 15 ------------------------------------------
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_temp
    )
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # ---- Balanced sample weights (not is_unbalance -- better calibration) ---
    sample_weights = compute_sample_weight("balanced", y_train)

    # ---- LightGBM with best v3 params + early stopping on val ---------------
    base_model = lgb.LGBMClassifier(
        **BEST_PARAMS,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    callbacks = [
        lgb.early_stopping(stopping_rounds=50, verbose=False),
        lgb.log_evaluation(period=-1),
    ]
    print("  Fitting LightGBM with balanced sample_weight + early stopping...")
    base_model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        callbacks=callbacks,
    )
    print(f"  Best iteration: {base_model.best_iteration_}")

    # ---- Probability calibration on val set ---------------------------------
    print("  Calibrating probabilities (isotonic regression on val set)...")
    cal_model = CalibratedClassifierCV(base_model, method="isotonic", cv="prefit")
    cal_model.fit(X_val, y_val)

    # ---- Threshold tuning on VALIDATION set (no data leakage) ---------------
    y_val_prob = cal_model.predict_proba(X_val)[:, 1]
    best_thresh, best_score = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.001):
        y_pred_t = (y_val_prob >= t).astype(int)
        score = accuracy_score(y_val, y_pred_t)
        if score > best_score:
            best_score, best_thresh = score, t

    # ---- Final evaluation on HELD-OUT TEST set ------------------------------
    y_test_prob = cal_model.predict_proba(X_test)[:, 1]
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
        print(classification_report(y_test, y_pred, target_names=["Healthy", "Default"]))

    # ---- Save artifacts -----------------------------------------------------
    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(cal_model, MODEL_PATH)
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
        registered_model_name="XENOS-loan",
        pip_requirements=["joblib", "pandas", "numpy", "scikit-learn", "lightgbm"],
    )
    mlflow.end_run()

    return {
        "model": "LightGBM+Calib (Loan Credit Risk)",
        "raw_accuracy": round(raw_acc * 100, 2),
        "balanced_accuracy": round(bal_acc * 100, 2),
        "roc_auc": round(roc_auc, 4),
        "threshold": best_thresh,
    }


if __name__ == "__main__":
    train_loan_model()
