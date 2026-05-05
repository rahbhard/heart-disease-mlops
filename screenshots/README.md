# Screenshots Checklist

Capture each item below at the indicated step in `docs/DEMO_RUNBOOK.md`. File names match the embeds inside `report.md`, so naming consistency is important.

## Task 1 - Data and EDA (5 marks)

| File | What it shows | Captured at runbook step |
|------|---------------|--------------------------|
| `00_data_download.png` | Terminal output of `python data/download_data.py` showing rows downloaded and cleaned | Step 1 |
| `01_eda_histograms.png` | Numeric feature histograms split by target | auto-saved by notebook |
| `02_eda_correlation_heatmap.png` | Correlation heatmap | auto-saved by notebook |
| `03_eda_class_balance.png` | Class balance bar chart | auto-saved by notebook |
| `04_eda_categorical.png` | Categorical features split by target | auto-saved by notebook |

## Task 2 - Models + Cross-validation (8 marks)

| File | What it shows | Captured at runbook step |
|------|---------------|--------------------------|
| `04_train_console_output.png` | Terminal showing CV summary table for both models | Step 3 |

## Task 3 - MLflow Experiment Tracking (5 marks)

| File | What it shows | Captured at runbook step |
|------|---------------|--------------------------|
| `05_mlflow_runs.png` | MLflow runs list with both models | Step 4 |
| `06_mlflow_artifacts.png` | A single run with logged artifacts (confusion matrix, ROC curve, model) | Step 4 |
| `07_mlflow_metrics_chart.png` | MLflow metric comparison chart | Step 4 |

## Task 4 - Packaging and reproducibility (7 marks)

| File | What it shows | Captured at runbook step |
|------|---------------|--------------------------|
| `08_fresh_venv_install.png` | Fresh `pip install -r requirements.txt` succeeds | one-time setup |
| `09_inference_roundtrip.png` | Inference notebook successfully loading the pickle and predicting | Step 5 |

## Task 5 - Tests + CI/CD (8 marks)

| File | What it shows | Captured at runbook step |
|------|---------------|--------------------------|
| `13_pytest_local.png` | Local pytest run with coverage table | Step 6 |
| `10_gh_actions_pass.png` | Green workflow run on GitHub Actions | Step 7 |
| `11_gh_actions_fail.png` | Red workflow run with the assertion error visible | Step 7 (force-fail) |
| `12_gh_actions_artifacts.png` | Workflow artifacts (model, coverage, mlruns) attached | Step 7 |

## Task 6 - Containerization (5 marks)

| File | What it shows | Captured at runbook step |
|------|---------------|--------------------------|
| `14_image_build.png` | `minikube image build` output (image built) | Step 8 |
| `15_image_list.png` | `minikube image ls` showing the heart-api image | Step 8 |
| `16_curl_predict.png` | `curl -X POST localhost:8000/predict` returning JSON | Step 9 |
| `17_swagger_ui.png` | Swagger UI at `/docs` | Step 9 |
| `18_container_run.png` | `kubectl get pod` showing the test pod running | Step 9 |

## Task 7 - Kubernetes deployment (7 marks)

| File | What it shows | Captured at runbook step |
|------|---------------|--------------------------|
| `19_kubectl_get_pods.png` | Both deployment pods Running, 1/1 Ready | Step 10 |
| `20_kubectl_get_svc.png` | NodePort service exposing port 80 -> 8000 | Step 10 |
| `21_kubectl_describe_deployment.png` | Deployment details with replicas, image, probes | Step 10 |
| `22_minikube_service_url.png` | `minikube service ... --url` output | Step 11 |
| `23_curl_via_k8s.png` | `curl <minikube-url>/predict` returning JSON via the K8s service | Step 11 |
| `24_minikube_dashboard.png` | Optional - `minikube dashboard` showing the workload | Step 11 |

## Task 8 - Monitoring and logging (3 marks)

| File | What it shows | Captured at runbook step |
|------|---------------|--------------------------|
| `25_metrics_endpoint.png` | `/metrics` showing `http_requests_total` and `http_request_duration_seconds` | Step 12 |
| `26_kubectl_logs.png` | `kubectl logs ...` output with structured JSON request logs | Step 12 |

## Task 9 - Documentation (2 marks)

This is the report itself - no screenshot needed. The grader opens `report.docx`.

## Total: 27 screenshots
