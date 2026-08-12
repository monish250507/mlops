# XENOS — Locked Implementation Deviations

Date: 2026-08-10

The original 14-day plan (`XENOS_2Week_Plan.pdf`) was adapted per the locked decisions.
This file is the single source of truth for what changed and why.

## 1. Third model replaced: loan -> Cheque / Signature Fraud CNN

- Old: LightGBM on `credit_risk_dataset.csv` (`/predict/loan`).
- New: Keras CNN on 128x128 grayscale signature scans
  (`Conv2D 32/64/128, 3x3 -> ReLU -> MaxPool -> Flatten -> Dense 256 + Dropout(0.5) -> sigmoid`).
- Dataset: `data/cnn/` (`genuine/`, `forged/`, `manifest.csv`). Real CEDAR signature
  dataset (NIJ) in place: 1320 genuine (`original_*.png`) + 1320 forged (`forgeries_*.png`),
  extracted from `signatures.rar`. The previous 600-image synthetic stand-in is preserved
  under `data/cnn/synthetic/` for reproducibility.
- Final retrain (2026-08-11): 98.74% raw/balanced accuracy, 0.9988 ROC-AUC,
  threshold 0.26 -> registered as `XENOS-cheque` version-2, quality gate passed and
  promoted (beats champion v1).
- Trained via `POST /api/train/cheque/rerun`; quality gate `min_accuracy: 88.0`.
- Registered in MLflow as `XENOS-cheque`. Threshold written back to `config.py`.
- Artifacts: `saved_models/cheque_cnn.pkl` (wrapper), `saved_models/cheque_cnn.keras`,
  `saved_models/cheque_preprocessor.pkl`.

## 2. Loan kept but retired

- Old loan artifacts (`saved_models/loan_*.pkl`) and the `XENOS-loan` MLflow registry entry
  are preserved.
- Hidden from the UI: `/api/models` returns only `credit_card`, `insurance`, `cheque`.
- Still monitored in ops: hidden `POST /api/predict/loan` keeps the Grafana
  `Deployed model versions` table at 4 rows and feeds loan feature drift.
- Feature schema restored in `pipeline/feature_configs.py` (`LOAN_CONFIG`).

## 3. Drift detection

- No Evidently. Built-in, served by `GET /api/drift`:
  - Tabular PSI per numeric feature (threshold 0.25) for `credit_card`, `insurance`, `loan`.
  - Image intensity z-score vs training baseline (threshold |z| > 2) for `cheque`.
- Prometheus gauges: `feature_drift_psi`, `image_drift_zscore`, `drift_detected`.

## 4. Diagnostic agent

- LangChain / LLM agent explicitly out of scope (locked). No agent service.

## 5. DVC

- Local-only: `dvc init --no-scm`; `dvc add data/cnn data/credit_card data/insurance data/loan`.
- No S3/remote backend. `.dvc` files + `.dvc/cache` committed/tracked locally.
- `data/cnn` re-added after the CEDAR swap (dir hash `6cf5b7b6…`, ~253 MB; cache ~387 MB).

## 6. Monitoring / alerts

- Grafana dashboard `xenos-ml-dashboard` (12 panels) covers all 4 registered models:
  prediction rate, latency, total predictions, error rate, training runs, backend up,
  deployed model versions, feature drift PSI, image z-score, drift alerts.
- Alert rules (provisioned, 4): prediction error rate, p95 latency,
  feature drift (credit_card/insurance/loan), image intensity drift (cheque).

## 7. Frontend

- React SPA served by the backend at :8000. Nav: Overview, Credit Card, Insurance,
  Cheque / Signature Fraud, plus Datasets/Retraining/Monitoring/Audit Log.
- Loan intentionally absent from the UI.
