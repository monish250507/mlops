"""
train_all.py
------------
Master orchestrator — runs preprocessing and training for all three
XENOS fraud/risk models sequentially, then prints a consolidated
accuracy report with per-model accuracy gates from config.py.

Usage:
    python train_all.py
"""

import sys
import io
import time

# Force UTF-8 output on Windows so Unicode in sub-modules is safe
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from models.credit_card_model import train_credit_card_model
from models.insurance_model   import train_insurance_model
from models.cheque_model       import train_cheque_model
from config import MODELS


SEPARATOR = "=" * 64


def print_final_report(results: list) -> None:
    """Print a consolidated accuracy table with per-model gates."""
    print("\n\n" + SEPARATOR)
    print("  XENOS -- Final Training Results")
    print(SEPARATOR)
    header = f"  {'Model':<38} {'Raw Acc%':>9} {'Bal Acc%':>9} {'ROC-AUC':>8}  Status"
    print(header)
    print("-" * 64)

    all_pass = True
    for r in results:
        acc = r["raw_accuracy"]
        # Map result model name back to config key for the per-model gate
        model_key = None
        lowered = r["model"].lower()
        for key, cfg in MODELS.items():
            if lowered.startswith(key.split("_")[0]) or key.split("_")[0] in lowered:
                model_key = key
                break
        min_acc = MODELS[model_key]["min_accuracy"] if model_key else 92.0
        status = "PASS" if acc >= min_acc else "FAIL"
        if acc < min_acc:
            all_pass = False
        print(
            f"  {r['model'][:38]:<38} "
            f"{r['raw_accuracy']:>9.2f} "
            f"{r['balanced_accuracy']:>9.2f} "
            f"{r.get('roc_auc', 0.0):>8.4f}  [{status}]"
        )

    print(SEPARATOR)
    if all_pass:
        print("\n  [SUCCESS] All models meet their accuracy targets!\n")
    else:
        print("\n  [WARNING] One or more models missed their targets — review above.\n")


def main():
    start = time.time()
    results = []

    results.append(train_credit_card_model(verbose=True))
    results.append(train_insurance_model(verbose=True))
    results.append(train_cheque_model(verbose=True))

    print_final_report(results)
    elapsed = time.time() - start
    print(f"  Total training time: {elapsed:.1f}s\n")


if __name__ == "__main__":
    main()
