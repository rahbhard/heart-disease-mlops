"""Preprocessing pipeline for the Heart Disease classifier.

Provides a single ``build_preprocessor()`` factory that returns a
``ColumnTransformer`` suitable for chaining inside an sklearn ``Pipeline``.

Numeric features are scaled with ``StandardScaler``.
Categorical features are one-hot encoded.

This module is intentionally framework-light so it can be re-used from:
  - the training script (``src/train.py``)
  - the inference helper (``src/predict.py``)
  - the FastAPI service (``api/app.py``)
  - the unit tests (``tests/``)
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: list[str] = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
]

CATEGORICAL_FEATURES: list[str] = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET: str = "target"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "heart_cleaned.csv"


def build_preprocessor() -> ColumnTransformer:
    """Return the standard preprocessing transformer.

    The same instance shape is used at train time AND at inference time.
    Persisting this transformer alongside the model ensures that any new input
    is transformed identically to the training data.
    """
    numeric = StandardScaler()
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def load_cleaned(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Load the cleaned dataset produced by ``data/download_data.py``."""
    path = Path(csv_path) if csv_path else CLEANED_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {path}. "
            "Run `python data/download_data.py` first."
        )
    return pd.read_csv(path)


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into ``(X, y)`` using the predefined feature list."""
    missing = [c for c in ALL_FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataframe missing required columns: {missing}")
    return df[ALL_FEATURES].copy(), df[TARGET].copy()
