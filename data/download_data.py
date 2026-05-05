"""Download the UCI Heart Disease (Cleveland) dataset and produce a cleaned CSV.

Source: https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/

This script is idempotent: if the raw file already exists locally it is reused,
otherwise it is fetched from the UCI archive over HTTPS.

Outputs:
    data/raw/processed.cleveland.data   - original UCI file (303 rows, no header)
    data/raw/heart_raw.csv              - same data with column names attached
    data/processed/heart_cleaned.csv    - cleaned, model-ready dataset

Run:
    python data/download_data.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

LOGGER = logging.getLogger("download_data")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_FILE = RAW_DIR / "processed.cleveland.data"
RAW_CSV = RAW_DIR / "heart_raw.csv"
CLEANED_CSV = PROCESSED_DIR / "heart_cleaned.csv"

ALLOWED_HOSTS = {"archive.ics.uci.edu"}
REQUEST_TIMEOUT_SECONDS = 30


def _safe_get(url: str) -> bytes:
    """Fetch a URL after validating its host against an allow-list (SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Refusing non-HTTPS URL: {url}")
    if parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(
            f"Host {parsed.hostname!r} not in allow-list {ALLOWED_HOSTS}"
        )
    response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS, allow_redirects=False)
    response.raise_for_status()
    return response.content


def download_raw() -> Path:
    """Download the UCI raw file if missing. Returns its local path."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_FILE.exists():
        LOGGER.info("Raw file already present at %s, skipping download", RAW_FILE)
        return RAW_FILE
    LOGGER.info("Downloading UCI Heart Disease dataset from %s", UCI_URL)
    payload = _safe_get(UCI_URL)
    RAW_FILE.write_bytes(payload)
    LOGGER.info("Wrote %s (%d bytes)", RAW_FILE, len(payload))
    return RAW_FILE


def load_raw_dataframe(raw_path: Path) -> pd.DataFrame:
    """Load the raw UCI file into a pandas DataFrame with proper column names."""
    df = pd.read_csv(raw_path, header=None, names=COLUMNS, na_values="?")
    LOGGER.info(
        "Loaded raw dataframe: shape=%s, missing=%d", df.shape, df.isna().sum().sum()
    )
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply minimal, deterministic cleaning.

    Steps:
      1. Drop rows with any missing values (only ~6 rows).
      2. Cast object columns to numeric (na_values handled `?`).
      3. Binarize the multiclass target ``num`` (0..4) into ``target`` (0/1).
      4. Drop the original ``num`` column.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)
    cleaned = cleaned.dropna()
    LOGGER.info("Dropped %d rows with missing values", initial_rows - len(cleaned))

    cleaned = cleaned.astype(
        {
            "age": "int64",
            "sex": "int64",
            "cp": "int64",
            "trestbps": "int64",
            "chol": "int64",
            "fbs": "int64",
            "restecg": "int64",
            "thalach": "int64",
            "exang": "int64",
            "slope": "int64",
            "ca": "int64",
            "thal": "int64",
        }
    )

    cleaned["target"] = (cleaned["num"] > 0).astype("int64")
    cleaned = cleaned.drop(columns=["num"])

    LOGGER.info(
        "Cleaned dataframe: shape=%s, target distribution=\n%s",
        cleaned.shape,
        cleaned["target"].value_counts().to_string(),
    )
    return cleaned


def main() -> int:
    raw_path = download_raw()
    df = load_raw_dataframe(raw_path)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_CSV, index=False)
    LOGGER.info("Wrote raw-with-headers CSV: %s", RAW_CSV)

    cleaned = clean(df)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEANED_CSV, index=False)
    LOGGER.info("Wrote cleaned CSV: %s", CLEANED_CSV)
    return 0


if __name__ == "__main__":
    sys.exit(main())
