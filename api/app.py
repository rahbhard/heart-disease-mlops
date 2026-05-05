"""FastAPI service for the Heart Disease classifier.

Endpoints:
    GET  /             - basic banner
    GET  /health       - liveness/readiness probe
    POST /predict      - JSON in, prediction + confidence out
    GET  /metrics      - Prometheus metrics (added by instrumentator)
    GET  /docs         - Swagger UI (FastAPI default)

Production-readiness notes:
    - Loads the persisted ``Pipeline`` once at startup, not per request.
    - Pydantic v2 models validate every input; bad payloads return 422 with
      a clear field-level error message.
    - Every request is logged as a single structured JSON line.
    - The ``Instrumentator`` exposes counters, latency histograms, and
      request size metrics on ``/metrics``.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, ConfigDict, Field
from pythonjsonlogger import jsonlogger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_pipeline, predict  # noqa: E402

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "heart_pipeline.pkl"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
APP_VERSION = "0.1.0"


def _configure_logging() -> logging.Logger:
    """Wire structured JSON logging on stdout (12-factor friendly)."""
    handler = logging.StreamHandler()
    formatter = jsonlogger.JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        rename_fields={"asctime": "ts", "levelname": "level"},
    )
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO)
    logging.getLogger("uvicorn.access").handlers = [handler]
    return logging.getLogger("heart-api")


LOGGER = _configure_logging()


class PatientFeatures(BaseModel):
    """A single patient record. Field bounds protect against bad inputs."""

    model_config = ConfigDict(extra="forbid")

    age: int = Field(..., ge=1, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="0 = female, 1 = male")
    cp: int = Field(..., ge=0, le=4, description="Chest pain type")
    trestbps: int = Field(..., ge=50, le=260, description="Resting blood pressure (mm Hg)")
    chol: int = Field(..., ge=50, le=700, description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG result")
    thalach: int = Field(..., ge=40, le=260, description="Max heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise-induced angina")
    oldpeak: float = Field(..., ge=-5.0, le=10.0, description="ST depression")
    slope: int = Field(..., ge=0, le=3, description="Slope of peak exercise ST")
    ca: int = Field(..., ge=0, le=4, description="Number of major vessels (0-3)")
    thal: int = Field(..., ge=0, le=7, description="Thal status")


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="0 = no disease, 1 = disease")
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probability_disease: float = Field(..., ge=0.0, le=1.0)
    request_id: str
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once on startup so every request is fast."""
    LOGGER.info(
        "Starting heart-api",
        extra={"event": "startup", "model_path": str(MODEL_PATH), "version": APP_VERSION},
    )
    try:
        app.state.pipeline = load_pipeline(MODEL_PATH)
        app.state.model_loaded = True
        LOGGER.info("Model loaded", extra={"event": "model_loaded", "model_path": str(MODEL_PATH)})
    except FileNotFoundError as exc:
        app.state.pipeline = None
        app.state.model_loaded = False
        LOGGER.error("Model load failed", extra={"event": "model_load_failed", "error": str(exc)})
    yield
    LOGGER.info("Shutting down heart-api", extra={"event": "shutdown"})


app = FastAPI(
    title="Heart Disease Classifier API",
    description="Predicts presence of heart disease from patient features.",
    version=APP_VERSION,
    lifespan=lifespan,
)

Instrumentator(
    should_group_status_codes=True,
    should_ignore_untemplated=True,
    excluded_handlers=["/metrics", "/health"],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


@app.middleware("http")
async def request_logger(request: Request, call_next):
    """Log one structured JSON line per request with latency + status."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    LOGGER.info(
        "request",
        extra={
            "event": "request",
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "latency_ms": round(elapsed_ms, 2),
            "client": request.client.host if request.client else None,
        },
    )
    response.headers["x-request-id"] = request_id
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all to ensure errors are logged consistently and never leak tracebacks."""
    LOGGER.exception(
        "unhandled exception",
        extra={"event": "unhandled_exception", "path": request.url.path},
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "internal server error"},
    )


@app.get("/", include_in_schema=False)
def index() -> Dict[str, str]:
    return {
        "service": "heart-disease-classifier",
        "version": APP_VERSION,
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if getattr(app.state, "model_loaded", False) else "degraded",
        model_loaded=getattr(app.state, "model_loaded", False),
        model_path=str(MODEL_PATH),
        version=APP_VERSION,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(payload: PatientFeatures, request: Request) -> PredictionResponse:
    if not getattr(app.state, "model_loaded", False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run training first.",
        )
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    try:
        results = predict(app.state.pipeline, [payload.model_dump()])
    except Exception as exc:
        LOGGER.exception(
            "prediction failure",
            extra={"event": "predict_error", "request_id": request_id, "error": str(exc)},
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="prediction error",
        ) from exc

    result = results[0]
    LOGGER.info(
        "prediction",
        extra={
            "event": "prediction",
            "request_id": request_id,
            "prediction": result["prediction"],
            "confidence": result["confidence"],
        },
    )
    return PredictionResponse(
        prediction=result["prediction"],
        label=result["label"],
        confidence=result["confidence"],
        probability_disease=result["probability_disease"],
        request_id=request_id,
        model_version=APP_VERSION,
    )


@app.post("/predict/batch", response_model=List[PredictionResponse])
def predict_batch(payload: List[PatientFeatures], request: Request) -> List[PredictionResponse]:
    """Optional batch endpoint. Each record is validated independently."""
    if not getattr(app.state, "model_loaded", False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run training first.",
        )
    if len(payload) > 100:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Batch size limited to 100 records.",
        )
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    records = [p.model_dump() for p in payload]
    results = predict(app.state.pipeline, records)
    LOGGER.info(
        "batch_prediction",
        extra={
            "event": "batch_prediction",
            "request_id": request_id,
            "batch_size": len(payload),
        },
    )
    return [
        PredictionResponse(
            **r,
            request_id=request_id,
            model_version=APP_VERSION,
        )
        for r in results
    ]
