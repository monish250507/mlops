"""
test_models.py
--------------
A standalone script to test the three trained models on a random sample
of data to simulate how you would pass new/unseen data to the pipelines.

Uses the centralized config.py to stay in sync with api.py and training scripts.

Usage:
  python test_models.py
"""

import os
import joblib
import warnings
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, classification_report

from config import MODELS

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def run_test_for_model(name, config):
    print("\n" + "=" * 60)
    print(f"  TESTING MODEL: {name.replace('_', ' ').upper()}")
    print("=" * 60)

    # 1. Simulate pulling new, unseen data
    data_path = os.path.join(BASE_DIR, config["data_path"])
    if not os.path.exists(data_path):
        print(f"  [ERROR] Data file not found: {data_path}")
        return

    df_full = pd.read_csv(data_path)

    # Stratified sampling so we guarantee some minority class in the test set
    try:
        from sklearn.model_selection import train_test_split
        _, test_df = train_test_split(df_full, test_size=200, stratify=df_full[config["target"]], random_state=123)
    except ValueError:
        test_df = df_full.sample(n=200, random_state=123)

    print(f"  --> Simulating new data feed with {len(test_df)} random records...")

    # 2. Load the trained Preprocessor and Model
    prep_path = os.path.join(BASE_DIR, config["preprocessor"])
    model_path = os.path.join(BASE_DIR, config["model"])

    if not os.path.exists(prep_path) or not os.path.exists(model_path):
        print("  [ERROR] Saved model or preprocessor not found. Run train_all.py first!")
        return

    preprocessor = joblib.load(prep_path)
    model = joblib.load(model_path)
    print("  --> Pipelines successfully loaded from disk.")

    # 3. Preprocess the data
    X_processed, y_true = preprocessor.transform(test_df)

    # 4. Predict using the optimal threshold from centralized config
    y_prob = model.predict_proba(X_processed)[:, 1]
    threshold = config["threshold"]
    y_pred = (y_prob >= threshold).astype(int)

    # 5. Evaluate and Display
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = 0.0

    print(f"  --> Applied Decision Threshold: {threshold:.4f}")
    print(f"  --> TEST SET ACCURACY:     {acc*100:.2f}%")
    print(f"  --> BALANCED ACCURACY:     {bal_acc*100:.2f}%")
    print(f"  --> ROC-AUC:               {auc:.4f}")
    print()

    print("  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=config["classes"]))

    print("  --- PREDICTION EXAMPLES (First 5 records) ---")
    print("  Actual        | Predicted     | Fraud/Default Probability")
    print("  ---------------------------------------------------------")

    classes = config["classes"]
    for i in range(min(5, len(y_true))):
        actual_label = classes[y_true[i]]
        pred_label = classes[y_pred[i]]
        prob = y_prob[i]
        indicator = "[OK]" if actual_label == pred_label else "[FAIL]"
        print(f"  {actual_label:<13} | {pred_label:<13} | {prob:.2%} {indicator}")


if __name__ == "__main__":
    for name, config in MODELS.items():
        run_test_for_model(name, config)

    print("\n" + "=" * 60)
    print("  Testing Complete!")
    print("=" * 60 + "\n")
