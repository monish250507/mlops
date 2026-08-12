# XENOS — MLOps Platform

End-to-end MLOps demo platform combining **classical ML** (credit-card fraud, insurance
claims) with a **computer-vision CNN** (cheque/signature forgery), wrapped in a
production-style stack:

- **Backend & UI** — FastAPI + React SPA
- **Experiment tracking & model registry** — MLflow
- **Monitoring & alerting** — Prometheus + Grafana
- **Dataset versioning** — DVC (local-only cache)

---

## 1. Architecture

| Service                        | URL                        | Notes                                        |
|--------------------------------|----------------------------|----------------------------------------------|
| Backend API + Web UI (FastAPI/React) | http://localhost:8000 | Swagger docs at http://localhost:8000/docs |
| MLflow (tracking + registry)   | http://localhost:5000      | 4 registered models (`XENOS-*`)              |
| Prometheus (metrics)           | http://localhost:9090      | `/api/metrics` scraped from the backend      |
| Grafana (dashboards/alerts)    | http://localhost:3000      | login `admin` / `admin`                      |

## 2. Models

| Model            | Type                          | Dataset                                                     | Notes |
|------------------|-------------------------------|-------------------------------------------------------------|-------|
| `credit_card`    | XGBoost (fraud detection)     | `data/credit_card/creditcard.csv` (284,807 rows)            | threshold 0.271 |
| `insurance`       | Stacked ensemble (RandomForest + ExtraTrees + Bagging) | `data/insurance/insurance_claims.csv` | threshold 0.565 |
| `cheque`         | Keras CNN (128×128 grayscale) | `data/cnn/` — real **CEDAR** signatures (1320 genuine + 1320 forged) | 98.7% acc, 0.9988 ROC-AUC, threshold 0.26 |
| `loan` *(retired)* | LightGBM                     | `data/loan/credit_risk_dataset.csv`                         | hidden from the UI, still monitored in ops |

Quality gate: retrained models must reach `min_accuracy: 88.0` and beat the current
champion (by ROC-AUC) to be "promoted".

## 3. Quick start (Docker — recommended)

Requirements: Docker Desktop (WSL2 backend), ~16 GB RAM, ~10 GB free disk.

```bash
git clone https://github.com/monish250507/mlops.git
cd mlops

docker compose up --build
```

The first build downloads TensorFlow (~600 MB) and installs the Python stack; allow
**20–60 minutes**. Then open:

- Web UI: http://localhost:8000
- Swagger: http://localhost:8000/docs
- MLflow: http://localhost:5000
- Grafana: http://localhost:3000 (admin/admin)
- Prometheus: http://localhost:9090

> The backend serves a pre-trained model for every service, so the platform is
> fully functional immediately after startup — no training required.

### Windows convenience scripts

- `run_dashboard.cmd` — starts the backend locally (no Docker) as a detached process.
- `stop_dashboard.cmd` — stops it.

## 4. Run without Docker (local dev)

**Backend** (Python 3.11 recommended; requires the saved `.pkl` artifacts):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

**Frontend** (dev mode, hot reload):

```bash
cd frontend
npm install
npm run dev                     # Vite dev server (proxies /api to :8000)
```

`npm run build` produces the production bundle served by FastAPI at `:8000`.

## 5. API

Interactive docs: http://localhost:8000/docs

| Endpoint                      | Description                                          |
|-------------------------------|------------------------------------------------------|
| `POST /api/predict/{model}`   | Predict. `credit_card`/`insurance` take feature rows; `cheque` takes `image_base64`. |
| `GET  /api/models`            | Registered models + dataset metadata                 |
| `POST /api/train/{model}`     | Retrain on an uploaded CSV (tabular models)          |
| `POST /api/train/{model}/rerun` | Retrain on the bundled dataset (e.g. `cheque`)     |
| `GET  /api/drift`             | Feature-drift PSI (tabular) + image intensity z-score (CNN) |
| `GET  /api/metrics`           | Prometheus metrics endpoint                          |

Set `XENOS_API_KEY` (compose env) to require an API key; leave empty for local demo.

### Retraining the CNN

```bash
curl -X POST http://localhost:8000/api/train/cheque/rerun
```

Trains on `data/cnn/manifest.csv`, tunes the decision threshold, registers a new
`XENOS-cheque` version in MLflow and re-validates it against the quality gate.

## 6. Datasets & DVC

```
data/
├── cnn/            # signature images: genuine/ (1320), forged/ (1320), manifest.csv
│   └── synthetic/  # original 600-image synthetic stand-in (for reproducibility)
├── credit_card/    # creditcard.csv (Git LFS)
├── insurance/      # insurance_claims.csv
└── loan/           # credit_risk_dataset.csv
```

- `data/credit_card/creditcard.csv` (143 MB) is tracked with **Git LFS**.
- All other datasets are tracked with **DVC**: `data/cnn.dvc`,
  `data/credit_card.dvc`, etc. The cache is **local-only**
  (`dvc init --no-scm`, no remote) and lives in `.dvc/cache/` (not committed).
- Verify integrity with `dvc status`; re-register changes with `dvc add data/...`.

## 7. Monitoring

- **Grafana dashboard** `xenos-ml-dashboard` (12 panels): prediction rates, p95
  latency, error rates, training-run count, deployed model versions, feature-drift
  PSI per model, image-intensity z-score, drift alerts.
- **Alert rules** (4, provisioned): prediction error rate, p95 latency,
  feature drift (`feature_drift_psi > 0.25`), image drift (`|z| > 2`).
- Config lives in `deploy/grafana/` and `deploy/prometheus/prometheus.yml`.

## 8. Testing

```bash
python test_models.py
```

Loads the saved artifacts, simulates 200 unseen rows per model, and reports
accuracy + example predictions.

## 9. Repository layout

```
├── api.py                  # FastAPI app: serving, training, drift, metrics
├── config.py               # central thresholds/paths (training writes back)
├── train_all.py            # offline training script
├── test_models.py          # offline model evaluation
├── pipeline/               # preprocessors + feature configs
├── models/                 # model definitions (incl. ChequeCnnWrapper)
├── frontend/               # React SPA (Vite + TypeScript)
├── deploy/                 # prometheus + grafana provisioning
├── saved_models/           # trained artifacts (.pkl / .keras)
├── mlruns/                 # MLflow runs + registry (versioned)
├── data/                   # datasets (.dvc tracked; creditcard.csv via LFS)
└── docs/                   # plan + implementation-deviation notes
```

## 10. Troubleshooting

- **`'SimpleImputer' object has no attribute '_fill_dtype'`** — scikit-learn is
  pinned to `1.3.2` (see `requirements.txt`/Dockerfile) to match the saved
  artifacts. Do not upgrade sklearn/joblib/imbalanced-learn.
- **Slow `docker compose build` on TensorFlow** — the build prefers PyPI; on
  machines with a flaky VM network, drop the
  `tensorflow-2.16.1-cp311*.whl` wheel into `wheels/` first (see `wheels/README.md`).
- **API key 401s** — unset `XENOS_API_KEY` for the local demo, or send the key.
- **OneDrive placeholders** — keep the repository fully downloaded (not
  "cloud-only") before building; placeholder files break `COPY`/`dvc add`.
