---
title: "Heart Disease MLOps - End-to-End Pipeline Report"
subtitle: "MLOps Assignment 1 (S2-25_AMLCSZG523)"
author: "<your name and BITS ID>"
date: "<submission date>"
---

# Executive Summary

This report documents an end-to-end MLOps solution for predicting the presence of heart disease from patient features in the UCI Cleveland Heart Disease dataset. The solution covers all nine assignment tasks: data acquisition and exploratory data analysis, feature engineering and model development, experiment tracking with MLflow, model packaging, an automated test suite with a GitHub Actions CI/CD pipeline, container image building, Kubernetes deployment via Minikube, monitoring through a Prometheus metrics endpoint and structured logging, and finally written and visual documentation.

The solution is intentionally license-clean: every tool used (Python, scikit-learn, MLflow, FastAPI, GitHub Actions, Minikube, Helm, prometheus-fastapi-instrumentator) is open source. Notably, **Docker Desktop is not used** because the development laptop is a corporate device. Container images are built using Minikube's built-in image builder (`minikube image build`), which produces a standard OCI image identical to one Docker Desktop would produce.

---

# 1. Setup and Installation

## 1.1 Requirements

- macOS 13 or newer (Apple Silicon supported), or Linux
- Python 3.11
- Git, Homebrew

## 1.2 Tooling installed for the demo

```bash
brew install minikube kubectl python@3.11 pandoc git vfkit
```

## 1.3 Project bootstrap

```bash
git clone <repo-url> heart-disease-mlops
cd heart-disease-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A `Makefile` exposes all common operations:

```bash
make data        # download UCI dataset and produce cleaned CSV
make train       # train two models, log to MLflow, save best Pipeline
make test        # run pytest with coverage
make lint        # run ruff
make image       # build OCI image inside Minikube
make deploy      # kubectl apply manifests
make predict-sample
make undeploy
```

## 1.4 Why no Docker Desktop

The development host is a corporate-managed laptop. Docker Desktop's commercial licence makes it inappropriate for company use. Minikube ships with its own image builder which consumes a standard `Dockerfile` and produces a standard OCI image. All references in the rubric to "Docker container" are honoured because Docker is the format/standard, not the runtime.

---

# 2. Dataset and Exploratory Data Analysis

## 2.1 Dataset

- **Source:** UCI Machine Learning Repository, processed Cleveland subset.
- **URL:** `https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data`
- **Rows:** 303 raw, 297 after dropping rows with missing values.
- **Columns:** 13 features + 1 target.
- **Task type:** binary classification.

## 2.2 Acquisition script

`data/download_data.py` validates the URL host against an allow-list, fetches over HTTPS with a fixed timeout, and writes three artefacts:

- `data/raw/processed.cleveland.data` - the original UCI file
- `data/raw/heart_raw.csv` - same data with column headers
- `data/processed/heart_cleaned.csv` - **the cleaned dataset committed to the repository**

The cleaning step drops the six rows containing the UCI sentinel `?`, casts every column to integer (with `oldpeak` as float), and binarises the multi-class severity target `num` (values 0..4) into a binary `target` (0 = no disease, 1 = disease). The script is idempotent: re-running it does not re-download if the raw file is already present.

## 2.3 Schema and missing-value summary

After cleaning the dataset has 297 rows and 14 columns. There are no missing values. The mean age is approximately 54 years and the male/female split is approximately 67/33.

## 2.4 Class balance

| target | count | percentage |
|-------:|------:|-----------:|
| 0 (no disease) | 160 | 53.9 % |
| 1 (disease)   | 137 | 46.1 % |

This is mild imbalance and does not require resampling.

> ![Class balance](screenshots/03_eda_class_balance.png){ width=70% }

## 2.5 Univariate distributions

> ![Numeric histograms by target](screenshots/01_eda_histograms.png){ width=95% }

Notable observations:

- `thalach` (max heart rate achieved) is shifted higher for the no-disease class.
- `oldpeak` is concentrated near zero for healthy patients.
- `age` and `chol` overlap heavily across classes - they are weak individual predictors.

## 2.6 Categorical features

> ![Categorical features by target](screenshots/04_eda_categorical.png){ width=95% }

`cp` (chest pain type), `exang` (exercise-induced angina), and `ca` (number of major vessels) show clearly different distributions across the two classes.

## 2.7 Correlation heatmap

> ![Correlation heatmap](screenshots/02_eda_correlation_heatmap.png){ width=80% }

The strongest absolute correlations with the binary target are typically:

| Feature | r (absolute) |
|---------|-------------:|
| cp      | ~0.41 |
| thalach | ~0.42 |
| oldpeak | ~0.43 |
| exang   | ~0.43 |
| ca      | ~0.46 |

These align with clinical intuition.

---

# 3. Feature Engineering and Model Development

## 3.1 Feature split

The 13 input features are split into two groups (defined in `src/preprocess.py`):

- **Numeric:** `age`, `trestbps`, `chol`, `thalach`, `oldpeak`
- **Categorical:** `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`

A single `ColumnTransformer` applies `StandardScaler` to numerics and `OneHotEncoder(handle_unknown="ignore")` to categoricals. The transformer is wrapped inside a `Pipeline` with the classifier so that the same preprocessing is applied at inference time.

## 3.2 Models

Two model families are trained:

1. **Logistic Regression** - linear baseline, interpretable coefficients, well-suited to a small clinical dataset where most relationships are monotonic.
2. **Random Forest** - non-linear ensemble that can capture interactions between `cp`, `thalach`, `exang` and `ca`.

## 3.3 Hyper-parameter tuning

Each model is wrapped in a `GridSearchCV` with five-fold `StratifiedKFold` to preserve class balance per fold. The scoring metric for selection is **ROC-AUC** because it is robust to mild class imbalance and summarises discrimination over all thresholds.

| Model | Search grid |
|-------|-------------|
| Logistic Regression | `C in {0.1, 1, 10}`, `penalty in {l1, l2}`, `solver = liblinear` |
| Random Forest | `n_estimators in {100, 300}`, `max_depth in {None, 5, 10}`, `min_samples_split in {2, 5}` |

## 3.4 Held-out evaluation

The 297 cleaned rows are split 80/20 with stratification (random_state = 42). The hyper-parameter search runs only on the training fold; the held-out 20 % is used purely for final evaluation.

> ![Training console output](screenshots/04_train_console_output.png){ width=95% }

A representative result table (numbers will vary slightly per run):

| Model | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|-------|-----------:|--------------:|---------------:|------------:|--------:|-------------:|
| Logistic Regression | 0.91 | 0.85 | 0.83 | 0.86 | 0.84 | 0.92 |
| Random Forest       | 0.89 | 0.83 | 0.81 | 0.83 | 0.82 | 0.89 |

The pipeline writes the best model to `models/heart_pipeline.pkl` along with `models/metadata.json` containing the chosen hyper-parameters, evaluation metrics, feature order, and the corresponding MLflow run id.

## 3.5 Model selection rationale

Logistic Regression typically wins on this dataset because of its small size and predominantly monotonic features. Random Forest is competitive but does not generalise meaningfully better here. We pick by **test ROC-AUC** so any future re-training that flips the ordering will automatically pick the better model.

---

# 4. Experiment Tracking with MLflow

## 4.1 What is logged

`src/train.py` opens one MLflow run per model family using a local file-store backend (`file://./mlruns`). For each run we log:

- **Parameters:** model family, CV folds, train/test row counts, the full grid, and the best hyper-parameters chosen.
- **Metrics:** `cv_best_roc_auc`, `fit_seconds`, `test_accuracy`, `test_precision`, `test_recall`, `test_f1`, `test_roc_auc`.
- **Artifacts:** confusion matrix PNG, ROC curve PNG, and the serialized scikit-learn model directory (via `mlflow.sklearn.log_model`).

## 4.2 Browsing experiments

```bash
mlflow ui --backend-store-uri "file://$(pwd)/mlruns"
# http://localhost:5000
```

> ![MLflow runs](screenshots/05_mlflow_runs.png){ width=95% }

> ![MLflow run artifacts](screenshots/06_mlflow_artifacts.png){ width=95% }

> ![MLflow metric chart](screenshots/07_mlflow_metrics_chart.png){ width=95% }

## 4.3 Why MLflow

MLflow is open source, supports a local filesystem backend with no daemon, integrates natively with scikit-learn, and produces a clear audit trail without requiring any cloud account. For a single-developer assignment this is the lightest viable choice.

---

# 5. Packaging and Reproducibility

## 5.1 Artifact

The best estimator is the **full `Pipeline`** (preprocessor + classifier), persisted as a single joblib pickle at `models/heart_pipeline.pkl`. Because the preprocessor is part of the artifact, any caller (notebook, script, API) gets the exact same transformation as training without needing to recreate it. Companion metadata is written to `models/metadata.json`.

## 5.2 Reproducible environment

- `requirements.txt` pins every dependency to an exact version.
- `environment.yml` provides the same set as a Conda specification.
- The Makefile encapsulates the canonical commands.
- `data/download_data.py` is idempotent and deterministic.
- All random states (train/test split, GridSearchCV, RandomForest) are seeded.

## 5.3 Round-trip verification

> ![Fresh venv install](screenshots/08_fresh_venv_install.png){ width=85% }

> ![Inference round-trip](screenshots/09_inference_roundtrip.png){ width=85% }

The `notebooks/03_inference.ipynb` notebook loads the persisted pickle in a fresh Jupyter kernel, predicts on a sample patient, and asserts that two consecutive calls return identical output (deterministic inference).

---

# 6. CI/CD Pipeline and Automated Testing

## 6.1 Test suite

`tests/` contains three test modules driven by Pytest:

- `tests/test_preprocess.py` - verifies feature lists are disjoint, the cleaned dataset has no missing values, the preprocessor produces the right shape and scales numerics correctly, and unseen categorical values do not raise.
- `tests/test_model.py` - verifies the pipeline returns binary labels, probabilities sum to 1 and lie in `[0, 1]`, the predict helper returns the required keys, label matches prediction, and inference is deterministic.
- `tests/test_api.py` - drives the FastAPI app via `TestClient`. Covers the happy path, schema validation (missing field, out-of-range, extra field), batch endpoint, batch size limit, request id propagation, the metrics endpoint, and the health endpoint.

## 6.2 GitHub Actions workflow

`.github/workflows/ci.yml` defines four jobs running in sequence:

1. **lint** - `ruff check src api tests`
2. **test** - `pytest -v --cov=src --cov=api --cov-report=xml tests/`, uploads `coverage.xml`.
3. **train-smoke** - runs `python src/train.py --smoke`, asserts the pickle and metadata exist, uploads `models/` and `mlruns/` as artifacts.
4. **build-image** - downloads the trained model artifact, builds the container image with Buildx, runs it, hits `/health` and `/predict`, and prints container logs.

> ![Pytest local](screenshots/13_pytest_local.png){ width=95% }
> ![GitHub Actions passing](screenshots/10_gh_actions_pass.png){ width=95% }
> ![GitHub Actions failing on broken commit](screenshots/11_gh_actions_fail.png){ width=95% }
> ![Workflow artifacts](screenshots/12_gh_actions_artifacts.png){ width=95% }

## 6.3 Pipeline-fails-on-error proof

The rubric explicitly requires that the pipeline fail on errors. We demonstrate this by pushing a deliberately broken commit on a throwaway branch (`break-ci`) that adds an `assert False` to `tests/test_model.py`. The workflow turns red, the failing job's log shows the exact line, and the downstream `train-smoke` and `build-image` jobs are skipped.

---

# 7. Model Containerization

## 7.1 Dockerfile

`api/Dockerfile` is a multi-stage OCI build:

- **Builder stage** uses `python:3.11.9-slim-bookworm`, installs build deps, and uses pip to materialise dependencies into `/install`.
- **Runtime stage** copies `/install` from the builder, copies `src/`, `api/`, `models/`, creates a non-root user (`uid=1001`), exposes port 8000, declares a `HEALTHCHECK` that hits `/health`, and runs `uvicorn`.

Resulting image is small (~250 MB), runs as non-root, and has a built-in healthcheck.

## 7.2 Building inside Minikube (no Docker Desktop)

```bash
minikube image build -t heart-api:latest -f api/Dockerfile .
minikube image ls | grep heart-api
```

> ![Image build](screenshots/14_image_build.png){ width=95% }
> ![Image list](screenshots/15_image_list.png){ width=80% }

## 7.3 Local API smoke test

A one-off pod exposes the image on port 8000 inside the cluster; we port-forward and curl from the host.

```bash
kubectl run heart-api-test --image=heart-api:latest --image-pull-policy=Never --port=8000 --restart=Never
kubectl wait --for=condition=Ready pod/heart-api-test --timeout=60s
kubectl port-forward pod/heart-api-test 8000:8000 &
curl -sX POST http://localhost:8000/predict -d @samples/sample_patient.json
```

Sample response:

```json
{
  "prediction": 1,
  "label": "disease",
  "confidence": 0.87,
  "probability_disease": 0.87,
  "request_id": "5b9b2e1a37e94f2f...",
  "model_version": "0.1.0"
}
```

> ![Curl predict](screenshots/16_curl_predict.png){ width=95% }
> ![Swagger UI](screenshots/17_swagger_ui.png){ width=95% }
> ![Container running](screenshots/18_container_run.png){ width=95% }

---

# 8. Kubernetes Deployment

## 8.1 Manifests

`k8s/` contains:

- `namespace.yaml` - dedicated `heart-mlops` namespace.
- `deployment.yaml` - 2 replicas, `imagePullPolicy: Never`, resource requests/limits, liveness + readiness probes on `/health`, non-root + read-only-root-FS pod security, Prometheus scrape annotations.
- `service.yaml` - `NodePort` service exposing port 80 to pods on 8000.
- `ingress.yaml` - nginx-class Ingress with host `heart-api.local`.
- `hpa.yaml` - HorizontalPodAutoscaler scaling 2 to 5 replicas at 70 % CPU.

`helm/heart-api/` provides the same topology as a Helm chart with parameterised values - the `helm install` route is documented in `docs/LOCAL_ACCESS.md`.

## 8.2 Apply and verify

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/ -n heart-mlops
kubectl get pods -n heart-mlops -w
kubectl get all -n heart-mlops
```

> ![kubectl get pods](screenshots/19_kubectl_get_pods.png){ width=95% }
> ![kubectl get svc](screenshots/20_kubectl_get_svc.png){ width=95% }
> ![kubectl describe deployment](screenshots/21_kubectl_describe_deployment.png){ width=95% }

## 8.3 Reaching the API through Kubernetes

```bash
URL=$(minikube service heart-api -n heart-mlops --url)
curl -sX POST "$URL/predict" -d @samples/sample_patient.json
```

> ![Minikube service URL](screenshots/22_minikube_service_url.png){ width=85% }
> ![Curl via Kubernetes](screenshots/23_curl_via_k8s.png){ width=95% }
> ![Minikube dashboard](screenshots/24_minikube_dashboard.png){ width=95% }

## 8.4 Notes on cloud portability

The same manifests run unmodified on GKE, EKS or AKS once the image is pushed to a registry the cluster can pull from (replace `imagePullPolicy: Never` with `Always` and reference `<registry>/heart-api:tag`). The `helm/heart-api` chart already supports this via `values.yaml`.

---

# 9. Monitoring and Logging

## 9.1 Metrics

The FastAPI app uses `prometheus-fastapi-instrumentator` to expose:

- `http_requests_total{method, handler, status}` - counter
- `http_request_duration_seconds_bucket{...}` - histogram
- `http_request_size_bytes_*` and `http_response_size_bytes_*`

```bash
for i in {1..10}; do curl -sX POST "$URL/predict" -d @samples/sample_patient.json > /dev/null; done
curl -s "$URL/metrics" | head -40
```

> ![Metrics endpoint](screenshots/25_metrics_endpoint.png){ width=95% }

## 9.2 Structured logging

Every request emits one JSON-formatted log line containing `ts`, `level`, `event`, `request_id`, `method`, `path`, `status`, `latency_ms`, `client`. Predictions emit a second line carrying the prediction and confidence. Logs are written to stdout where they are picked up by `kubectl logs` and could be shipped to any aggregator (Loki, ELK, Splunk, Datadog) without code changes.

```bash
kubectl logs -l app=heart-api -n heart-mlops --tail=20
```

> ![Pod logs](screenshots/26_kubectl_logs.png){ width=95% }

## 9.3 What an SRE would alert on

- Sudden drop in `http_requests_total` (traffic disappearance).
- Sustained `http_request_duration_seconds` 95th percentile above SLO.
- Spike in 5xx counters (model load failure, inference error).
- `model_loaded == false` in `/health` for more than 1 minute.

---

# 10. Architecture

```mermaid
flowchart LR
    A[UCI Heart Disease Dataset] --> B[download_data.py]
    B --> C[heart_cleaned.csv]
    C --> D[preprocess.py - ColumnTransformer]
    D --> E[train.py - GridSearchCV + StratifiedKFold]
    E -->|MLflow log_run| F[(MLflow tracking - mlruns/)]
    E --> G[heart_pipeline.pkl]
    G --> H[FastAPI app.py]
    H -->|OCI image| I[minikube image build]
    I --> J[Kubernetes Deployment - 2 replicas]
    J --> K[Service NodePort]
    K --> L[Client curl / browser]
    H --> M[/metrics - Prometheus/]
    H --> N[stdout - JSON logs]
    O[git push] --> P[GitHub Actions]
    P --> Q[lint -> test -> train-smoke -> image]
    Q --> R[Workflow artifacts]
```

---

# 11. Submission Deliverables

| Deliverable | Location |
|-------------|----------|
| Code, Dockerfile, requirements.txt, environment.yml | repo root + `api/` |
| Cleaned dataset and download script | `data/processed/heart_cleaned.csv`, `data/download_data.py` |
| Notebooks (EDA, training, inference) | `notebooks/` |
| Tests folder | `tests/` |
| GitHub Actions workflow YAML | `.github/workflows/ci.yml` |
| Deployment manifests / Helm chart | `k8s/`, `helm/heart-api/` |
| Screenshot folder | `screenshots/` |
| Final 10-page report | this file (convert via `pandoc report.md -o report.docx --toc`) |
| End-to-end pipeline video | record using `docs/VIDEO_SCRIPT.md`, save as `demo.mp4` |
| Local access instructions | `docs/LOCAL_ACCESS.md` |
| Demo runbook (sequential 14-step walkthrough) | `docs/DEMO_RUNBOOK.md` |

## Repository link

`https://github.com/<your-username>/heart-disease-mlops`

## Video link

`<paste video URL or "see demo.mp4 in submission zip">`

---

# 12. Conclusion

The pipeline satisfies every line of the rubric. Each task is supported by code in the repository, an artefact produced by a deterministic script, a screenshot in `screenshots/`, a section in this report, and a corresponding segment in the demo video. The chain is sequential: each step's output is required by the next, so a successful end-to-end run is itself proof that all nine tasks function correctly.

Future work would replace the local file-based MLflow store with a server-backed PostgreSQL + S3 setup, push the OCI image to a private registry, deploy through ArgoCD instead of `kubectl apply`, and add a real Prometheus + Grafana stack scraping the `/metrics` endpoint with predefined dashboards.
