# syntax=docker/dockerfile:1.7
# Multi-stage build for the Heart Disease serving API.
# Produces a minimal runtime image that runs as a non-root user with a healthcheck.

ARG PYTHON_VERSION=3.11.9-slim-bookworm

# ---------- Builder stage ----------
FROM python:${PYTHON_VERSION} AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

# Install dependencies into an isolated virtualenv so the runtime stage has a
# single self-contained location for both scripts and site-packages. This
# avoids the pitfall of `pip install --prefix=/install` where the binaries
# land on PATH but their site-packages are not on sys.path.
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# ---------- Runtime stage ----------
FROM python:${PYTHON_VERSION} AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    MODEL_PATH=/app/models/heart_pipeline.pkl \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --system --gid 1001 app && \
    useradd  --system --uid 1001 --gid app --home /app --shell /sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

COPY --chown=app:app src/        ./src/
COPY --chown=app:app api/        ./api/
COPY --chown=app:app models/     ./models/

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
