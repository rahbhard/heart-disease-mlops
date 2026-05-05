"""Inference helper for the Heart Disease classifier.

This module exposes ``load_pipeline()`` and ``predict()`` so the same code
path is exercised by:
  - the FastAPI service (``api/app.py``)
  - the inference notebook (``notebooks/03_inference.ipynb``)
  - the unit tests (``tests/test_model.py``)

It also doubles as a CLI for a quick smoke-test:

    python src/predict.py --sample
    python src/predict.py --json '{"age": 63, ...}'
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import ALL_FEATURES  # noqa: E402

LOGGER = logging.getLogger("predict")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "heart_pipeline.pkl"

SAMPLE_PATIENT: dict[str, Any] = {
    "age": 63,
    "sex": 1,
    "cp": 3,
    "trestbps": 145,
    "chol": 233,
    "fbs": 1,
    "restecg": 0,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 2.3,
    "slope": 0,
    "ca": 0,
    "thal": 1,
}


def load_pipeline(path: Path | str = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the persisted ``Pipeline`` (preprocessor + classifier)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Model file not found at {p}. Run `python src/train.py` first."
        )
    return joblib.load(p)


def _coerce_to_dataframe(records: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Validate inputs and project them onto the expected feature order."""
    df = pd.DataFrame(list(records))
    missing = [c for c in ALL_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    return df[ALL_FEATURES]


def predict(
    pipeline: Pipeline, records: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Run inference and return a list of ``{prediction, confidence}`` dicts."""
    X = _coerce_to_dataframe(records)
    proba = pipeline.predict_proba(X)
    preds = pipeline.predict(X)
    out: list[dict[str, Any]] = []
    for p, row in zip(preds, proba, strict=False):
        confidence = float(row[int(p)])
        out.append(
            {
                "prediction": int(p),
                "label": "disease" if int(p) == 1 else "no_disease",
                "confidence": round(confidence, 4),
                "probability_disease": round(float(row[1]), 4),
            }
        )
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Heart Disease inference helper")
    g = parser.add_mutually_exclusive_group(required=False)
    g.add_argument("--sample", action="store_true", help="Predict for the bundled sample patient")
    g.add_argument("--json", type=str, help="JSON string with one patient record")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pipeline = load_pipeline(args.model)

    if args.json:
        try:
            payload = json.loads(args.json)
        except json.JSONDecodeError as exc:
            LOGGER.error("Invalid JSON: %s", exc)
            return 2
        records = [payload] if isinstance(payload, dict) else payload
    else:
        records = [SAMPLE_PATIENT]

    results = predict(pipeline, records)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
