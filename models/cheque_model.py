"""
cheque_model.py
---------------
Keras CNN for cheque / signature fraud detection (binary image classification).

Dataset  : data/cnn/manifest.csv + data/cnn/{genuine,forged}/*.png
Target   : label  (0 = genuine, 1 = forged)

Architecture (128x128 grayscale input)
--------------------------------------
Conv2D(32, 3x3) -> ReLU -> MaxPool(2x2)
Conv2D(64, 3x3) -> ReLU -> MaxPool(2x2)
Conv2D(128, 3x3) -> ReLU -> MaxPool(2x2)
Flatten -> Dense(256) -> Dropout(0.5) -> Dense(1) -> Sigmoid

Strategy
--------
1. 70 / 15 / 15 stratified train / val / test split.
2. EarlyStopping on validation loss (restore best weights).
3. Threshold tuning on the VALIDATION set (no leakage).
4. Final unbiased evaluation on the held-out test set.
5. Save the Keras model (.keras) plus a joblib-picklable ChequeCnnWrapper so the
   shared API pipeline (joblib.load + predict_proba) works identically to the
   tabular models.
6. Log to MLflow and register as XENOS-cheque; write threshold back to config.py.
"""

import os
import joblib
import numpy as np
import pandas as pd
import mlflow
from mlflow.pyfunc import PythonModel

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    roc_auc_score,
)

from config import MLFLOW_TRACKING_URI
from pipeline.preprocessor import ChequePreprocessor

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

IMG_SIZE = 128

# ---------------------------------------------------------------------------
DATA_PATH  = os.path.join("data", "cnn", "manifest.csv")
MODEL_PATH = os.path.join("saved_models", "cheque_cnn.pkl")
KERAS_PATH = os.path.join("saved_models", "cheque_cnn.keras")
PIPE_PATH  = os.path.join("saved_models", "cheque_preprocessor.pkl")
RANDOM_SEED = 42
# ---------------------------------------------------------------------------


class ChequeCnnWrapper:
    """
    Joblib-picklable sklearn-style wrapper around a Keras CNN.

    Stores only the path to the .keras artifact and loads the model lazily on
    first predict so joblib.dump/load never has to pickle a TF graph. Exposes
    predict_proba() returning a 2-column matrix like every other XENOS model.
    """

    def __init__(self, keras_path: str):
        self.keras_path = keras_path
        self._model = None

    def _load(self):
        if self._model is None:
            from tensorflow import keras
            self._model = keras.models.load_model(self.keras_path)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._load()
        p = self._model.predict(np.asarray(X, dtype=np.float32), verbose=0)[:, 0]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.column_stack([1 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class _RegistryModel(PythonModel):
    """Self-contained MLflow pyfunc wrapper (same pattern as the tabular models)."""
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


def _build_cnn():
    from tensorflow import keras
    model = keras.Sequential([
        keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
        keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _update_config_threshold(threshold: float) -> None:
    """Write the tuned threshold back to config.py."""
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()
    import re
    pattern = r'("cheque":\s*\{[^}]*"threshold":\s*)([\d.]+)'
    replacement = rf'\g<1>{threshold:.4f}'
    new_content = re.sub(pattern, replacement, content, count=1, flags=re.DOTALL)
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(new_content)


def train_cheque_model(verbose: bool = True) -> dict:
    """Train the Keras CNN cheque/signature fraud model. Returns metrics dict."""

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.start_run(run_name="cheque-cnn")
    mlflow.set_tag("model_name", "cheque")
    mlflow.log_params({
        "model": "Keras CNN (Conv2D 32/64/128 -> Dense 256)",
        "input_size": f"{IMG_SIZE}x{IMG_SIZE}x1",
        "optimizer": "Adam(lr=1e-3)",
        "loss": "binary_crossentropy",
        "dropout": 0.5,
        "early_stopping_patience": 4,
        "max_epochs": 25,
        "batch_size": 32,
        "split": "70/15/15",
    })

    print("\n" + "=" * 60)
    print("  MODEL 3 — Cheque / Signature Fraud  (CNN / Keras)")
    print("=" * 60)

    # ---- Load manifest + images --------------------------------------------
    df = pd.read_csv(DATA_PATH)
    print(f"  Loaded manifest: {len(df)} signature images")
    preprocessor = ChequePreprocessor()
    X, y = preprocessor.fit_transform(df)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    print(f"  Image tensor: {X.shape}  |  Forged rate: {y.mean()*100:.1f}%")

    # ---- 3-way split: 70 / 15 / 15 -----------------------------------------
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_temp
    )
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # ---- CNN -----------------------------------------------------------------
    from tensorflow import keras
    model = _build_cnn()
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]
    print("  Training CNN (CPU)…")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=25,
        batch_size=32,
        callbacks=callbacks,
        verbose=1 if verbose else 0,
    )

    # ---- Threshold tuning on VALIDATION set (no data leakage) --------------
    y_val_prob = model.predict(X_val, verbose=0)[:, 0]
    best_thresh, best_acc = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        acc = accuracy_score(y_val, (y_val_prob >= t).astype(int))
        if acc > best_acc:
            best_acc, best_thresh = acc, t

    # ---- Final evaluation on HELD-OUT TEST set -----------------------------
    y_test_prob = model.predict(X_test, verbose=0)[:, 0]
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
        print(classification_report(y_test, y_pred, target_names=["Genuine", "Forged"]))

    # ---- Save artifacts ------------------------------------------------------
    os.makedirs("saved_models", exist_ok=True)
    model.save(KERAS_PATH)
    wrapper = ChequeCnnWrapper(KERAS_PATH)
    joblib.dump(wrapper, MODEL_PATH)
    joblib.dump(preprocessor, PIPE_PATH)
    print(f"  [OK] Keras model saved  -> {KERAS_PATH}")
    print(f"  [OK] Model saved        -> {MODEL_PATH}")

    # ---- Sync threshold to centralized config --------------------------------
    _update_config_threshold(best_thresh)
    print(f"  [OK] Threshold {best_thresh:.4f} written to config.py")

    mlflow.log_metrics({
        "raw_accuracy": raw_acc,
        "balanced_accuracy": bal_acc,
        "roc_auc": roc_auc,
        "threshold": best_thresh,
        "val_accuracy": float(history.history["val_accuracy"][-1]),
    })
    mlflow.log_artifact(KERAS_PATH)
    mlflow.log_artifact(MODEL_PATH)
    mlflow.log_artifact(PIPE_PATH)

    mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=_RegistryModel(MODEL_PATH, PIPE_PATH),
        artifacts={"model": MODEL_PATH, "prep": PIPE_PATH},
        registered_model_name="XENOS-cheque",
        pip_requirements=["joblib", "pandas", "numpy", "scikit-learn", "tensorflow", "Pillow"],
    )
    mlflow.end_run()

    return {
        "model": "Cheque/Signature Fraud (CNN)",
        "raw_accuracy": round(raw_acc * 100, 2),
        "balanced_accuracy": round(bal_acc * 100, 2),
        "roc_auc": round(roc_auc, 4),
        "threshold": best_thresh,
    }


if __name__ == "__main__":
    train_cheque_model()
