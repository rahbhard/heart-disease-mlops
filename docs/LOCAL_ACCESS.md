# Local Access Instructions

The Heart Disease classifier runs locally on Minikube. There is no public deployed URL because the assignment was completed on a corporate laptop without a cloud account. This document explains how a grader can reproduce the deployment from scratch and reach the API.

## Prerequisites

- macOS 13+ or Linux (Windows works through WSL2)
- Homebrew (or apt/yum)
- 4 GB free RAM, 2 free CPUs

## Install once

```bash
brew install minikube kubectl python@3.11 pandoc git
brew install vfkit          # macOS Apple-Silicon-friendly free hypervisor
```

## Start the cluster

```bash
minikube start --driver=vfkit --cpus=2 --memory=4096
minikube status
```

If `vfkit` is not available, fall back to `qemu`:

```bash
brew install qemu
minikube start --driver=qemu --cpus=2 --memory=4096
```

## Build the image (no Docker Desktop required)

Minikube ships its own image builder.

```bash
git clone <repo-url>
cd heart-disease-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python data/download_data.py
python src/train.py
minikube image build -t heart-api:latest -f api/Dockerfile .
```

## Deploy

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/ -n heart-mlops
kubectl get pods -n heart-mlops -w
```

Wait for both pods to show `1/1 Running`.

## Reach the API

```bash
URL=$(minikube service heart-api -n heart-mlops --url)
echo "API URL: $URL"
```

Health check:

```bash
curl -s "$URL/health" | python -m json.tool
```

Single prediction:

```bash
curl -sX POST "$URL/predict" \
  -H "Content-Type: application/json" \
  -d @samples/sample_patient.json | python -m json.tool
```

Expected response shape:

```json
{
  "prediction": 1,
  "label": "disease",
  "confidence": 0.87,
  "probability_disease": 0.87,
  "request_id": "<uuid>",
  "model_version": "0.1.0"
}
```

Batch prediction (limit 100):

```bash
curl -sX POST "$URL/predict/batch" \
  -H "Content-Type: application/json" \
  -d @samples/sample_batch.json | python -m json.tool
```

Interactive Swagger UI:

```bash
open "$URL/docs"
```

Prometheus metrics:

```bash
curl -s "$URL/metrics" | head -40
```

Pod logs (structured JSON):

```bash
kubectl logs -l app=heart-api -n heart-mlops --tail=20
```

## Tear down

```bash
kubectl delete -f k8s/ -n heart-mlops --ignore-not-found
kubectl delete namespace heart-mlops --ignore-not-found
minikube stop
```

## Optional: deploy via the Helm chart instead of plain manifests

```bash
kubectl create namespace heart-mlops
helm install heart-api helm/heart-api -n heart-mlops
helm uninstall heart-api -n heart-mlops
```
