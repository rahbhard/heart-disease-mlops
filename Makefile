.PHONY: help install data train test lint clean image deploy undeploy logs predict-sample

help:
	@echo "Heart Disease MLOps - common commands"
	@echo "  make install      - install python dependencies"
	@echo "  make data         - download UCI dataset and produce cleaned CSV"
	@echo "  make train        - run training (logs to MLflow, saves pickle)"
	@echo "  make test         - run pytest with coverage"
	@echo "  make lint         - run ruff linter"
	@echo "  make image        - build OCI image inside Minikube"
	@echo "  make deploy       - kubectl apply k8s manifests"
	@echo "  make undeploy     - kubectl delete k8s manifests"
	@echo "  make logs         - tail kubernetes pod logs"
	@echo "  make predict-sample - send sample predict request"
	@echo "  make clean        - remove generated artifacts"

install:
	pip install -r requirements.txt

data:
	python data/download_data.py

train:
	python src/train.py

test:
	pytest -v --cov=src --cov=api --cov-report=term-missing tests/

lint:
	ruff check src api tests

image:
	minikube image build -t heart-api:latest -f api/Dockerfile .

deploy:
	kubectl apply -f k8s/

undeploy:
	kubectl delete -f k8s/ --ignore-not-found

logs:
	kubectl logs -l app=heart-api --tail=50 -f

predict-sample:
	@URL=$$(minikube service heart-api --url); \
	echo "Calling $$URL/predict ..."; \
	curl -sX POST $$URL/predict \
	  -H "Content-Type: application/json" \
	  -d @samples/sample_patient.json | python -m json.tool

clean:
	rm -rf mlruns mlartifacts models/*.pkl __pycache__ .pytest_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
