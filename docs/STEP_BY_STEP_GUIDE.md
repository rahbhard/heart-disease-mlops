# Step-by-Step Guide with Showcase Notes

This is the canonical execution guide for the Heart Disease MLOps assignment. Each step lists:

1. **What to run** - exact commands
2. **What to capture** - the screenshot file name (matches `screenshots/README.md`)
3. **What we are showcasing** - the assignment task being demonstrated
4. **Why this proof is needed** - what the marker looks for

Follow the steps in order. Each step's output is a prerequisite for the next, so a successful run is itself proof that the upstream tasks worked.

---

## Phase A - Local development (Steps 1 to 7)

Estimated time: 15 minutes.

### Step 1 - Verify data acquisition and cleaning

```bash
python data/download_data.py
head -3 data/processed/heart_cleaned.csv
wc -l data/processed/heart_cleaned.csv
```

Expected output ends with `Wrote cleaned CSV: data/processed/heart_cleaned.csv` and the file has 298 lines (1 header + 297 cleaned rows).

**Screenshot:** `screenshots/00_data_download.png`

**What we are showcasing:** Task 1 - Data Acquisition. The script fetches the UCI Heart Disease dataset over HTTPS, drops 6 rows with missing values (encoded as `?`), and binarises the multi-class severity target into a binary classification target.

**Why this proof is needed:** The rubric explicitly requires both a download script *and* a cleaned dataset. The terminal output proves the script is automated and reproducible (it does not rely on any manual download). The CSV preview proves the cleaned artefact really exists and has the expected schema.

---

### Step 2 - EDA notebook

```bash
jupyter notebook notebooks/01_eda.ipynb
```

In the notebook menu select **Cell -> Run All**. Wait until every cell shows a number in the brackets (no `[ ]` remaining). The notebook saves four images directly into `screenshots/`:

- `01_eda_histograms.png`
- `02_eda_correlation_heatmap.png`
- `03_eda_class_balance.png`
- `04_eda_categorical.png`

Close the browser tab and press `Ctrl+C` in the terminal to stop the Jupyter server.

**Screenshots:** auto-saved by the notebook (no manual capture needed).

**What we are showcasing:** Task 1 - Exploratory Data Analysis. We surface the schema, missing-value counts, class balance, univariate distributions for numeric features, categorical breakdowns by target, and a pairwise correlation heatmap.

**Why this proof is needed:** The rubric demands "professional visualizations (histograms, correlation heatmaps, class balance)". Each of those three plot types is generated, and the categorical breakdown is a bonus. Each plot is annotated and split by target so the marker can see which features carry signal.

---

### Step 3 - Train two models with cross-validation and MLflow logging

```bash
python src/train.py
```

The script:

1. Loads the cleaned CSV.
2. Splits 80/20 with stratification, random_state=42.
3. Builds a `Pipeline(preprocessor + classifier)` for each of two model families.
4. Runs `GridSearchCV` with 5-fold `StratifiedKFold` for each, scoring on ROC-AUC.
5. Logs every parameter, metric, confusion matrix, ROC curve and the model artefact to MLflow.
6. Saves the best estimator (full Pipeline) to `models/heart_pipeline.pkl`.
7. Writes `models/metadata.json` with the chosen hyper-parameters and metrics.
8. Prints a comparison table.

**Screenshot:** `screenshots/04_train_console_output.png` - the comparison table at the end.

**What we are showcasing:** three rubric tasks at once.

- Task 2 (Models): Logistic Regression + Random Forest, both tuned with GridSearchCV, evaluated with accuracy / precision / recall / F1 / ROC-AUC.
- Task 3 (Tracking): every run is logged to MLflow.
- Task 4 (Packaging): the persisted artefact is the full Pipeline (preprocessor + classifier).

**Why this proof is needed:**

- Two model families satisfy the "at least two classification models" rubric line.
- Cross-validation satisfies "Evaluate using cross-validation".
- Listing accuracy / precision / recall / ROC-AUC in the same table satisfies "relevant metrics".
- The presence of `mlruns/` and `models/heart_pipeline.pkl` is the evidence backbone for Tasks 3 and 4.

---

### Step 4 - Browse experiments in the MLflow UI

```bash
mlflow ui --backend-store-uri "file://$(pwd)/mlruns"
```

Open `http://localhost:5000` in a browser. You should see the experiment `heart-disease-classifier` with two runs.

**Screenshots (three of them):**

1. `screenshots/05_mlflow_runs.png` - runs list page with both models.
2. `screenshots/06_mlflow_artifacts.png` - click into one run, scroll to the **Artifacts** panel showing `confusion_matrix.png`, `roc_curve.png`, and the `model/` folder.
3. `screenshots/07_mlflow_metrics_chart.png` - tick both runs in the list and click **Compare** to see the metric comparison chart.

Press `Ctrl+C` in the terminal when done.

**What we are showcasing:** Task 3 - Experiment Tracking. The MLflow UI is the visible front-end of the tracking integration we wired into `src/train.py`.

**Why this proof is needed:** The rubric line "Log parameters, metrics, artifacts, and plots for all runs" is best evidenced by screenshots of the UI showing all four categories actually present. Listing them in code is necessary but not sufficient - the marker wants visual proof.

---

### Step 5 - Round-trip inference from the persisted Pipeline

```bash
jupyter notebook notebooks/03_inference.ipynb
```

Click **Cell -> Run All**. The notebook loads `models/heart_pipeline.pkl`, predicts for a sample patient, predicts for a synthetic batch, and asserts that two consecutive predictions return identical output.

**Screenshot:** `screenshots/09_inference_roundtrip.png` - capture the notebook with the JSON prediction visible.

**What we are showcasing:** Task 4 - Packaging and Reproducibility. The persisted artefact is consumed by a fresh kernel without any retraining, proving the preprocessing transformer travels with the model.

**Why this proof is needed:** The rubric requires "preprocessing pipeline/transformers to ensure full reproducibility". An inference round-trip in a fresh kernel is the strongest evidence: if the preprocessor were not bundled, the prediction would either error or produce a different result on the next run.

---

### Step 6 - Local automated tests with coverage

```bash
pytest -v --cov=src --cov=api --cov-report=term-missing tests/
```

Roughly 25 tests should pass. The coverage report at the bottom shows per-file line coverage.

**Screenshot:** `screenshots/13_pytest_local.png` - all green PASS lines and the coverage table.

**What we are showcasing:** Task 5 - Automated Testing. The suite covers preprocessing (shape, no NaNs, scaling, unseen categories), the model (predicts binary, probabilities sum to 1, deterministic, sane accuracy), and the API (happy path, schema validation, batch limits, request id propagation, metrics endpoint).

**Why this proof is needed:** The rubric splits CI/CD into two halves. This step is the *test* half - having tests is necessary but the marker wants to see them actually pass with coverage instrumentation enabled. A green pytest run with coverage values is the canonical proof.

---

### Step 7 - "Fresh install works" screenshot

If your previous `pip install -r requirements.txt` output is still scrolled up, capture it. Otherwise re-run it - it will skip everything but produce a clean "Requirement already satisfied" output.

```bash
pip install -r requirements.txt
```

**Screenshot:** `screenshots/08_fresh_venv_install.png`

**What we are showcasing:** Task 4 - Reproducibility (the install half).

**Why this proof is needed:** The rubric line "All scripts must execute from a clean setup using the requirements file" is best proven with a screenshot of `pip install` succeeding for every pinned package. Re-running the command in an already-populated venv produces "Requirement already satisfied" lines which still demonstrate the constraints are mutually consistent.

---

## Phase B - Source control and CI (Steps 8 to 9)

Estimated time: 15 minutes.

### Step 8 - Push to GitHub and watch CI succeed

Create an empty repo on github.com (private or public). Then:

```bash
git init -b main
git add .
git commit -m "MLOps Assignment 1: Heart Disease classifier pipeline"
git remote add origin git@github.com:<your-username>/heart-disease-mlops.git
git push -u origin main
```

Open the repo in the browser, click the **Actions** tab. Wait roughly 5 minutes for the four-job pipeline (lint, test, train-smoke, build-image) to finish.

**Screenshots:**

- `screenshots/10_gh_actions_pass.png` - the green workflow run with all four jobs ticked.
- `screenshots/12_gh_actions_artifacts.png` - the bottom of the workflow page showing the uploaded `coverage-report`, `model-artifacts`, and `mlflow-runs` artifacts.

**What we are showcasing:** Task 5 - the CI/CD half.

**Why this proof is needed:** The rubric demands "Linting, unit testing, and model training steps" plus "Artifacts/logging for each workflow run". The four-job pipeline embodies all three required stages, and the artifacts attachment proves the rubric line about "Artifacts/logging".

---

### Step 9 - Force a deliberately failing CI run (rubric requires this)

This is the most-missed marks-grabber in the whole assignment. The rubric reads "Pipeline must fail on code or test errors and give clear logs".

> Note on triggers: `.github/workflows/ci.yml` only listens for pushes to `[main, master, develop]` or pull requests targeting `[main, master]`. Pushing to a side branch like `break-ci` *will not* start the workflow on its own - you must open a pull request so the `pull_request` trigger fires.

Create the broken branch and add a self-contained failing test (using a heredoc so the appended line is a proper top-level test function, regardless of how `tests/test_model.py` happens to end):

```bash
git checkout main
git pull
git checkout -b break-ci

cat >> tests/test_model.py <<'PY'


def test_intentional_failure_for_ci_demo():
    """Intentionally failing test to demonstrate CI fail-fast behaviour."""
    assert False, "intentional break for CI screenshot"
PY

git commit -am "demo: intentional CI failure"
git push -u origin break-ci
```

Open the PR using the link printed in the push output, e.g.:

```
https://github.com/<your-username>/heart-disease-mlops/pull/new/break-ci
```

Click **Create pull request** with `base: main` and `compare: break-ci`. CI will fire under the `pull_request` trigger and fail at the `Unit tests (pytest)` job within ~1 minute.

Click into the failing job and screenshot the assertion error.

**Screenshot:** `screenshots/11_gh_actions_fail.png` - the red workflow with the assertion error visible.

Tear down when done:

1. On the GitHub PR page click **Close pull request**, then **Delete branch**.
2. Locally:

```bash
git checkout main
git branch -D break-ci
git push origin --delete break-ci   # only if the GitHub UI did not already delete it
```

**What we are showcasing:** Task 5 - the CI fail-fast behaviour.

**Why this proof is needed:** The rubric explicitly says "Pipeline must fail on code or test errors". A green run does not prove this - only a red run does. Most students submit only the green screenshot and lose marks here. Using a pull request also matches real team practice: CI gates merges, and you get to demonstrate that gate working.

---

## Phase C - Container and Kubernetes (Steps 10 to 14)

Estimated time: 25 minutes including Minikube install.

### Step 10 - Install Minikube and start a cluster

```bash
brew install minikube kubectl vfkit
minikube start --driver=vfkit --cpus=2 --memory=4096
minikube status
```

The status command should report `host: Running`, `kubelet: Running`, `apiserver: Running`.

**No specific screenshot for this step** - it is enabling infrastructure for the next steps.

---

### Step 11 - Build the OCI image inside Minikube

```bash
minikube image build -t heart-api:latest -f api/Dockerfile .
minikube image ls | grep heart-api
```

The build should succeed (multi-stage Python 3.11-slim) and the image should appear in `minikube image ls`.

**Plan B - if Minikube's in-VM build fails with DNS / `connection refused` errors against `registry-1.docker.io`:** vfkit on macOS sometimes routes BuildKit's DNS through a host gateway that does not run a resolver, so the build never even reaches Docker Hub. Sidestep the VM's network entirely by building on the host (where DNS works) and loading the finished image into Minikube:

```bash
docker info | head -5                                        # confirm host Docker (OrbStack/Colima/Docker Desktop) is up
docker build -t heart-api:latest -f api/Dockerfile .         # build on the host
minikube image load heart-api:latest                         # copy into the Minikube VM
minikube image ls | grep heart-api                           # verify it landed
```

The rest of the guide works unchanged because subsequent `kubectl run` / Deployment manifests use `--image-pull-policy=Never`, so Kubernetes uses the locally loaded image without contacting a registry.

**Screenshots:**

- `screenshots/14_image_build.png` - the successful build output (last 30-40 lines).
- `screenshots/15_image_list.png` - `minikube image ls | grep heart-api`.

**What we are showcasing:** Task 6 - Containerization.

**Why this proof is needed:** The rubric requires "Build a Docker container for the model-serving API". `minikube image build` (or the host-build + `minikube image load` fallback) consumes a standard `Dockerfile` and produces an OCI image - the rubric is satisfied. The image-list screenshot proves the artefact persists for the next step.

---

### Step 12 - Smoke-test the container with a one-off pod

```bash
kubectl run heart-api-test --image=heart-api:latest --image-pull-policy=Never --port=8000 --restart=Never
kubectl wait --for=condition=Ready pod/heart-api-test --timeout=60s
kubectl port-forward pod/heart-api-test 8000:8000 &
sleep 2
curl -s http://localhost:8000/health | python -m json.tool
curl -sX POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @samples/sample_patient.json | python -m json.tool
open http://localhost:8000/docs
```

You should see a JSON response containing `prediction`, `label`, `confidence`, and `request_id`.

**Screenshots:**

- `screenshots/16_curl_predict.png` - the JSON response.
- `screenshots/17_swagger_ui.png` - the FastAPI Swagger UI.
- `screenshots/18_container_run.png` - `kubectl get pod heart-api-test` showing Ready.

Tear down:

```bash
kill %1
kubectl delete pod heart-api-test
```

**What we are showcasing:** Task 6 - the "built and run locally with sample input" half.

**Why this proof is needed:** The rubric demands a working local run with a sample input, returning prediction and confidence. The curl screenshot is the literal evidence; the Swagger UI is a bonus showing the API is self-documenting.

---

### Step 13 - Deploy to Kubernetes via plain manifests

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/ -n heart-mlops
kubectl get pods -n heart-mlops -w
```

Wait until both pods show `Running` and `Ready 1/1`. Press `Ctrl+C`.

```bash
kubectl get all -n heart-mlops
kubectl describe deployment heart-api -n heart-mlops
```

**Screenshots:**

- `screenshots/19_kubectl_get_pods.png`
- `screenshots/20_kubectl_get_svc.png`
- `screenshots/21_kubectl_describe_deployment.png`

**What we are showcasing:** Task 7 - Production Deployment.

**Why this proof is needed:** The rubric calls for "deployment manifest or Helm chart" and "verify endpoints". This step proves the manifests apply cleanly, both replicas come up healthy, and the service exposes the right ports. The describe screenshot also documents the readiness/liveness probes and resource limits which signal production-readiness.

---

### Step 14 - Reach the API through the Kubernetes service

```bash
URL=$(minikube service heart-api -n heart-mlops --url)
echo "API URL: $URL"
curl -sX POST "$URL/predict" -d @samples/sample_patient.json | python -m json.tool
minikube dashboard &
```

**Screenshots:**

- `screenshots/22_minikube_service_url.png` - shows the URL Minikube prints.
- `screenshots/23_curl_via_k8s.png` - JSON response, this time via the service abstraction.
- `screenshots/24_minikube_dashboard.png` - the Minikube dashboard with the workload.

**What we are showcasing:** Task 7 - end-to-end traffic flow through the cluster.

**Why this proof is needed:** A curl that succeeds against the *Minikube service URL* (not localhost) proves the request really traverses the K8s service. This is what differentiates "I built an image and ran it" from "I deployed a service in Kubernetes". Most graders look for exactly this contrast.

---

## Phase D - Monitoring and final docs (Steps 15 to 17)

Estimated time: 25 minutes.

### Step 15 - Demonstrate metrics and structured logging

```bash
for i in {1..10}; do
  curl -sX POST "$URL/predict" -d @samples/sample_patient.json > /dev/null
done

curl -s "$URL/metrics" | grep -E "http_requests_total|http_request_duration_seconds" | head -20
kubectl logs -l app=heart-api -n heart-mlops --tail=15
```

The metrics output shows non-zero counters and latency histograms. The logs output shows structured JSON lines with `request_id`, `path`, `latency_ms`, and `prediction`.

**Screenshots:**

- `screenshots/25_metrics_endpoint.png`
- `screenshots/26_kubectl_logs.png`

**What we are showcasing:** Task 8 - Monitoring and Logging.

**Why this proof is needed:** The rubric splits this 3-mark task in two: "logging of API requests" and "simple monitoring (Prometheus + Grafana or API metrics/logs dashboard)". The Prometheus metrics endpoint plus structured JSON logs cover both halves with no extra infrastructure.

---

### Step 16 - Generate the report Word doc

```bash
brew install pandoc      # one-time
pandoc report.md -o report.docx --toc
open report.docx
```

Edit the placeholders at the top:

- `<your name and BITS ID>`
- `<submission date>`
- repository URL near the bottom
- video URL near the bottom

Save the file.

**No screenshot for this step.** The `.docx` is itself the deliverable.

**What we are showcasing:** Task 9 - Documentation.

**Why this proof is needed:** The rubric requires a 10-page Word/PDF report. `pandoc` converts the markdown verbatim, embedding every screenshot via the relative paths. Updating the placeholders is the last manual touch.

---

### Step 17 - Record the demo video

Open `docs/VIDEO_SCRIPT.md`. Read each segment and screen-record yourself running the command. Total length 6 to 7 minutes. Save as `demo.mp4`. Either upload to YouTube unlisted or include the file with the submission.

**Output file:** `demo.mp4`.

**What we are showcasing:** Deliverable (b) - the end-to-end video.

**Why this proof is needed:** A submission with a working video is much harder to dispute than one with only static screenshots. The grader can verify the chain of commands in real time.

---

## Phase E - Submission

### Step 18 - Final checklist before submitting

Verify each of the following exists and is committed:

- [ ] `report.docx` (10 pages) with placeholders filled in
- [ ] `demo.mp4` recorded (or video URL ready)
- [ ] `screenshots/` folder contains all 27 images
- [ ] Latest changes pushed to GitHub
- [ ] GitHub repo URL noted for the submission form

Final push (if any screenshots were committed after the last push):

```bash
git add screenshots/ report.md
git commit -m "Add screenshots and final report tweaks"
git push
```

Submit on the LMS:

1. Repository URL
2. `report.docx`
3. `demo.mp4` (or URL)
4. Any other required form fields

---

## Quick reference - task to step map

| Task | Marks | Steps | Screenshots |
|------|------:|-------|-------------|
| 1. Data + EDA | 5 | 1, 2 | 00, 01, 02, 03, 04 |
| 2. Models + CV | 8 | 3 | 04 |
| 3. MLflow tracking | 5 | 3, 4 | 05, 06, 07 |
| 4. Packaging | 7 | 5, 7 | 08, 09 |
| 5. Tests + CI/CD | 8 | 6, 8, 9 | 10, 11, 12, 13 |
| 6. Containerization | 5 | 11, 12 | 14, 15, 16, 17, 18 |
| 7. Kubernetes | 7 | 13, 14 | 19, 20, 21, 22, 23, 24 |
| 8. Monitoring | 3 | 15 | 25, 26 |
| 9. Documentation | 2 | 16 | (the .docx) |
| **Total** | **50** | 14 effective steps | 27 screenshots |
