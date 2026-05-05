# End-to-End Pipeline Video Script

Target length: **6 to 7 minutes**. Tools: QuickTime screen recording (Cmd+Shift+5) or OBS. Speak slowly and read directly from the script for each segment.

## 0:00 - 0:30 - Intro

> "This is the end-to-end MLOps pipeline I built for the Heart Disease classifier. I will walk through nine tasks: data acquisition, modelling, experiment tracking, packaging, automated tests, CI/CD, containerization, Kubernetes deployment, and monitoring. The repository is on GitHub - here is the URL on screen."

Show: GitHub repo home page, hover over key directories.

## 0:30 - 1:00 - Task 1: Data and EDA

> "Step one - I run the download script which fetches the UCI Heart Disease dataset, cleans the six rows with missing values, and binarises the target. Then I open the EDA notebook and run all cells - here are the histograms, the correlation heatmap, and the class balance plot."

Show:
- `python data/download_data.py`
- `head data/processed/heart_cleaned.csv`
- Notebook scrolling through plots

## 1:00 - 1:45 - Task 2: Models and CV

> "Step two - I run the training script. It fits Logistic Regression and Random Forest, both wrapped in a single Pipeline that includes the preprocessor. GridSearchCV with five-fold stratified cross-validation tunes each, and I report accuracy, precision, recall, F1, and ROC-AUC for both models."

Show: `python src/train.py` running, terminal printing the comparison table.

## 1:45 - 2:30 - Task 3: MLflow

> "Step three - I open the MLflow UI. Each model trained as its own run, with full parameters, metrics, the confusion matrix and ROC curve as artifacts, and the serialized model. I can compare the two runs side by side."

Show: `mlflow ui`, browser at `http://localhost:5000`, click into a run, scroll through artifacts.

## 2:30 - 3:00 - Task 4: Packaging

> "Step four - the best Pipeline is saved as a single joblib pickle. I open the inference notebook in a fresh kernel - it loads the pickle and predicts for a sample patient with no retraining. The preprocessor is bundled with the model so any new input gets the same transformation as training data."

Show: `notebooks/03_inference.ipynb` running successfully.

## 3:00 - 3:45 - Task 5: Tests and CI

> "Step five - I run pytest locally with coverage. All tests pass. Then I show GitHub Actions - first a green workflow with linting, tests, training smoke run, and image build. Then I show the deliberately failing run on the break-ci branch. The pipeline exits with a clear error log, satisfying the rubric requirement that CI must fail on errors."

Show:
- `pytest -v --cov=src --cov=api tests/`
- GitHub Actions tab - green run
- GitHub Actions tab - red run on break-ci branch (open the failing job log)

## 3:45 - 4:30 - Task 6: Container

> "Step six - I build the OCI image inside Minikube using its built-in image builder. No Docker Desktop required. The image is a minimal multi-stage build, runs as non-root, has a healthcheck. I run a one-off pod, port-forward, and curl the predict endpoint - here is the JSON response with prediction and confidence."

Show:
- `minikube image build -t heart-api:latest -f api/Dockerfile .`
- `minikube image ls | grep heart-api`
- `kubectl run heart-api-test ...`
- `curl -X POST localhost:8000/predict -d @samples/sample_patient.json`
- Browser: `http://localhost:8000/docs`

## 4:30 - 5:15 - Task 7: Kubernetes

> "Step seven - I apply the Kubernetes manifests. Deployment with two replicas, resource limits, liveness and readiness probes. The Service exposes port 80 to the pods on 8000. I get the URL from `minikube service`, curl through it, and the API responds via the Kubernetes service abstraction, not the container directly."

Show:
- `kubectl apply -f k8s/`
- `kubectl get pods -n heart-mlops -w`
- `kubectl get all -n heart-mlops`
- `minikube service heart-api -n heart-mlops --url`
- `curl -X POST <url>/predict -d @samples/sample_patient.json`

## 5:15 - 5:45 - Task 8: Monitoring and logging

> "Step eight - I fire ten requests in a loop and inspect the metrics endpoint. The Prometheus counters increment, and the latency histogram is populated. Then I tail the pod logs - every request is one structured JSON line with the request id, path, latency, status, and prediction."

Show:
- `for i in {1..10}; do curl ... > /dev/null; done`
- `curl <url>/metrics | grep http_requests_total`
- `kubectl logs -l app=heart-api -n heart-mlops --tail=15`

## 5:45 - 6:15 - Task 9: Report

> "Step nine - the report is a Markdown document converted to Word with pandoc. It has ten pages: setup instructions, EDA summary, modelling decisions, experiment tracking, architecture diagram, CI/CD walkthrough, deployment, monitoring, and links to this video and the repository."

Show: `report.docx` open in Word, scroll through pages.

## 6:15 - 6:45 - Architecture and close

> "Here is the architecture: the data flows through the preprocessor and Pipeline, MLflow records every experiment, the resulting pickle is loaded by the FastAPI service which is built into a Minikube image and deployed via the Kubernetes manifests. CI runs on every push. Thank you."

Show: architecture Mermaid diagram from the report.

## Recording Tips

- Use a single zsh terminal so window switches are minimal.
- Pre-stage all screenshots and the GitHub tab before recording.
- Record at 1080p or higher.
- Save as `demo.mp4` and either upload to YouTube unlisted or attach to your submission.
