# Demo Runbook - End-to-End Sequential Walkthrough

This runbook reproduces the full pipeline in order. Following it produces every screenshot the report needs and provides the exact narrative to follow during the screen recording.

## Prerequisites

- macOS with Homebrew
- Python 3.11
- `minikube` (`brew install minikube`)
- A free Minikube driver: `vfkit` (`brew install vfkit`) or `qemu`
- `kubectl` (`brew install kubectl`)
- `git`

## One-time setup

```bash
git clone <your-repo-url> heart-disease-mlops
cd heart-disease-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Take screenshot: `screenshots/08_fresh_venv_install.png` (terminal showing successful pip install).

---

## Step 1 - Download the dataset (Task 1)

```bash
python data/download_data.py
ls -la data/raw/ data/processed/
head -5 data/processed/heart_cleaned.csv
```

Take screenshot: `screenshots/00_data_download.png`.

---

## Step 2 - EDA notebook (Task 1)

```bash
jupyter notebook notebooks/01_eda.ipynb
# In the menu: Cell -> Run All
```

The notebook auto-saves three plots into `screenshots/`:
- `01_eda_histograms.png`
- `02_eda_correlation_heatmap.png`
- `03_eda_class_balance.png`
- `04_eda_categorical.png`

---

## Step 3 - Train two models with MLflow (Tasks 2, 3, 4)

```bash
python src/train.py
```

Expected: prints CV summary table for both models, writes `models/heart_pipeline.pkl` and `models/metadata.json`, and creates `mlruns/`.

Take screenshot: `screenshots/04_train_console_output.png` (terminal showing the summary table).

---

## Step 4 - Browse experiments in MLflow UI (Task 3)

```bash
mlflow ui --backend-store-uri "file://$(pwd)/mlruns"
# open http://localhost:5000
```

Take screenshots:
- `screenshots/05_mlflow_runs.png` (run list)
- `screenshots/06_mlflow_artifacts.png` (single run with artifacts)
- `screenshots/07_mlflow_metrics_chart.png` (metrics comparison)

---

## Step 5 - Inference notebook round-trip (Task 4)

```bash
jupyter notebook notebooks/03_inference.ipynb
# Cell -> Run All
```

Take screenshot: `screenshots/09_inference_roundtrip.png`.

---

## Step 6 - Pytest with coverage (Task 5)

```bash
pytest -v --cov=src --cov=api --cov-report=term-missing tests/
```

Take screenshot: `screenshots/13_pytest_local.png`.

---

## Step 7 - Push to GitHub and watch CI (Task 5)

```bash
git add .
git commit -m "Initial submission"
git push
# In browser: open Actions tab on the repo
```

Take screenshots:
- `screenshots/10_gh_actions_pass.png` (green workflow)
- `screenshots/12_gh_actions_artifacts.png` (artifacts attached)

### Force a failing CI run (rubric requires this)

```bash
git checkout -b break-ci
echo "    assert False  # intentional break" >> tests/test_model.py
git commit -am "force CI failure for screenshot"
git push -u origin break-ci
```

Take screenshot: `screenshots/11_gh_actions_fail.png` (red workflow with logs).

Then revert:

```bash
git checkout main
git branch -D break-ci
git push origin --delete break-ci
```

---

## Step 8 - Build the OCI image inside Minikube (Task 6)

```bash
minikube start --driver=vfkit --cpus=2 --memory=4096
minikube image build -t heart-api:latest -f api/Dockerfile .
minikube image ls | grep heart-api
```

Take screenshots:
- `screenshots/14_image_build.png`
- `screenshots/15_image_list.png`

---

## Step 9 - Run a one-off pod for local API smoke-test (Task 6)

```bash
kubectl run heart-api-test \
  --image=heart-api:latest \
  --image-pull-policy=Never \
  --port=8000 --restart=Never

kubectl wait --for=condition=Ready pod/heart-api-test --timeout=60s
kubectl port-forward pod/heart-api-test 8000:8000 &
sleep 2

curl -s http://localhost:8000/health | python -m json.tool
curl -sX POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @samples/sample_patient.json | python -m json.tool

# Screenshot
open http://localhost:8000/docs

kill %1
kubectl delete pod heart-api-test
```

Take screenshots:
- `screenshots/16_curl_predict.png`
- `screenshots/17_swagger_ui.png`
- `screenshots/18_container_run.png`

---

## Step 10 - Deploy to Kubernetes (Task 7)

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/ -n heart-mlops
kubectl get pods -n heart-mlops -w
```

Wait until both pods show `Running` and `Ready 1/1`.

```bash
kubectl get all -n heart-mlops
kubectl describe deployment heart-api -n heart-mlops
```

Take screenshots:
- `screenshots/19_kubectl_get_pods.png`
- `screenshots/20_kubectl_get_svc.png`
- `screenshots/21_kubectl_describe_deployment.png`

---

## Step 11 - Hit the API through the Kubernetes service (Task 7)

```bash
URL=$(minikube service heart-api -n heart-mlops --url)
echo "API URL: $URL"
curl -s "$URL/health" | python -m json.tool
curl -sX POST "$URL/predict" \
  -H "Content-Type: application/json" \
  -d @samples/sample_patient.json | python -m json.tool
```

Take screenshots:
- `screenshots/22_minikube_service_url.png`
- `screenshots/23_curl_via_k8s.png`

(Optional) `minikube dashboard`:

Take screenshot: `screenshots/24_minikube_dashboard.png`.

---

## Step 12 - Demonstrate monitoring and logging (Task 8)

```bash
# Generate traffic
for i in {1..10}; do
  curl -sX POST "$URL/predict" \
    -H "Content-Type: application/json" \
    -d @samples/sample_patient.json > /dev/null
done

# Show counters and latency histograms
curl -s "$URL/metrics" | grep -E "http_requests_total|http_request_duration_seconds" | head -20

# Show structured JSON logs from K8s
kubectl logs -l app=heart-api -n heart-mlops --tail=20
```

Take screenshots:
- `screenshots/25_metrics_endpoint.png`
- `screenshots/26_kubectl_logs.png`

---

## Step 13 - Build the report (Task 9)

```bash
brew install pandoc      # one-time, if not installed
pandoc report.md -o report.docx --toc
open report.docx
```

The Word doc will contain ~10 pages with all screenshots embedded next to the corresponding section.

---

## Step 14 - Tear down

```bash
kubectl delete -f k8s/ -n heart-mlops --ignore-not-found
kubectl delete namespace heart-mlops --ignore-not-found
minikube stop
```

---

## Task-to-Step Map

| Task | Marks | Steps that prove it | Key screenshots |
|------|------:|---------------------|-----------------|
| 1. Data + EDA | 5 | 1, 2 | 00, 01, 02, 03, 04 |
| 2. Models + CV | 8 | 3 | 04 |
| 3. MLflow tracking | 5 | 3, 4 | 05, 06, 07 |
| 4. Packaging + reproducibility | 7 | setup, 3, 5 | 08, 09 |
| 5. Tests + CI/CD | 8 | 6, 7 | 13, 10, 11, 12 |
| 6. Containerization | 5 | 8, 9 | 14, 15, 16, 17, 18 |
| 7. K8s deployment | 7 | 10, 11 | 19, 20, 21, 22, 23, 24 |
| 8. Monitoring + logging | 3 | 12 | 25, 26 |
| 9. Documentation | 2 | 13, plus the runbook itself | (the .docx) |
| **Total** | **50** | | **27 screenshots** |
