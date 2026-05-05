"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import ALL_FEATURES, build_preprocessor, load_cleaned  # noqa: E402


@pytest.fixture(scope="session")
def cleaned_dataframe() -> pd.DataFrame:
    """Real cleaned dataset committed to the repo."""
    return load_cleaned()


@pytest.fixture(scope="session")
def trained_pipeline(cleaned_dataframe: pd.DataFrame) -> Pipeline:
    """Tiny model trained on the real cleaned data so tests don't need
    the artifact produced by ``src/train.py``.
    """
    X = cleaned_dataframe[ALL_FEATURES]
    y = cleaned_dataframe["target"]
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


@pytest.fixture(scope="session")
def sample_record() -> dict:
    return {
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


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    """Small deterministic frame for shape tests."""
    rng = np.random.default_rng(42)
    n = 50
    return pd.DataFrame(
        {
            "age": rng.integers(30, 80, size=n),
            "sex": rng.integers(0, 2, size=n),
            "cp": rng.integers(0, 5, size=n),
            "trestbps": rng.integers(90, 200, size=n),
            "chol": rng.integers(120, 400, size=n),
            "fbs": rng.integers(0, 2, size=n),
            "restecg": rng.integers(0, 3, size=n),
            "thalach": rng.integers(70, 200, size=n),
            "exang": rng.integers(0, 2, size=n),
            "oldpeak": rng.uniform(0.0, 5.0, size=n),
            "slope": rng.integers(0, 4, size=n),
            "ca": rng.integers(0, 5, size=n),
            "thal": rng.integers(0, 8, size=n),
            "target": rng.integers(0, 2, size=n),
        }
    )
