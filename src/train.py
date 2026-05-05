"""Train Heart Disease classifiers and log everything to MLflow.

Trains two model families (Logistic Regression and Random Forest), runs a
small ``GridSearchCV`` for each, picks the best model by held-out ROC-AUC,
saves a single ``Pipeline`` (preprocessor + classifier) to ``models/`` as a
joblib pickle, and logs all params, metrics, and plots to MLflow.

CLI:
    python src/train.py                       # full grid
    python src/train.py --smoke               # tiny grid, used by CI

Outputs:
    mlruns/                                   # MLflow tracking store (local)
    models/heart_pipeline.pkl                 # full Pipeline ready for serving
    models/metadata.json                      # feature lists + best-model info
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (  # noqa: E402
    ALL_FEATURES,
    build_preprocessor,
    load_cleaned,
    split_features_target,
)

LOGGER = logging.getLogger("train")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "heart_pipeline.pkl"
METADATA_PATH = MODELS_DIR / "metadata.json"
MLFLOW_TRACKING_URI = f"file://{(PROJECT_ROOT / 'mlruns').as_posix()}"
EXPERIMENT_NAME = "heart-disease-classifier"

RANDOM_STATE = 42


def _build_grids(smoke: bool) -> Dict[str, Dict[str, Any]]:
    """Define the candidate models and their hyper-parameter grids."""
    if smoke:
        return {
            "logistic_regression": {
                "estimator": LogisticRegression(
                    max_iter=2000, random_state=RANDOM_STATE
                ),
                "param_grid": {
                    "classifier__C": [1.0],
                    "classifier__penalty": ["l2"],
                },
            },
            "random_forest": {
                "estimator": RandomForestClassifier(
                    random_state=RANDOM_STATE, n_jobs=-1
                ),
                "param_grid": {
                    "classifier__n_estimators": [50],
                    "classifier__max_depth": [None],
                },
            },
        }
    return {
        "logistic_regression": {
            "estimator": LogisticRegression(
                max_iter=2000, random_state=RANDOM_STATE, solver="liblinear"
            ),
            "param_grid": {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__penalty": ["l1", "l2"],
            },
        },
        "random_forest": {
            "estimator": RandomForestClassifier(
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 300],
                "classifier__max_depth": [None, 5, 10],
                "classifier__min_samples_split": [2, 5],
            },
        },
    }


def _evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    """Compute the metrics required by the rubric."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def _log_plots(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    artifact_dir: Path,
    model_name: str,
) -> None:
    """Save confusion matrix and ROC curve as artifacts under ``artifact_dir``."""
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(pipeline, X_test, y_test, ax=ax_cm)
    ax_cm.set_title(f"{model_name} - confusion matrix")
    cm_path = artifact_dir / f"{model_name}_confusion_matrix.png"
    fig_cm.tight_layout()
    fig_cm.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig_cm)

    fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(pipeline, X_test, y_test, ax=ax_roc)
    ax_roc.set_title(f"{model_name} - ROC curve")
    roc_path = artifact_dir / f"{model_name}_roc_curve.png"
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig_roc)

    mlflow.log_artifact(str(cm_path))
    mlflow.log_artifact(str(roc_path))


def train_one(
    name: str,
    estimator: Any,
    param_grid: Dict[str, Any],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> Dict[str, Any]:
    """Train one model family inside its own MLflow run."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )

    with mlflow.start_run(run_name=name, nested=False) as run:
        mlflow.log_param("model_family", name)
        mlflow.log_param("cv_folds", cv.n_splits)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))
        for param, values in param_grid.items():
            mlflow.log_param(f"grid__{param}", values)

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )
        t0 = time.time()
        search.fit(X_train, y_train)
        fit_seconds = time.time() - t0

        best = search.best_estimator_
        for param, value in search.best_params_.items():
            mlflow.log_param(f"best__{param}", value)
        mlflow.log_metric("cv_best_roc_auc", float(search.best_score_))
        mlflow.log_metric("fit_seconds", float(fit_seconds))

        y_pred = best.predict(X_test)
        y_proba = best.predict_proba(X_test)[:, 1]
        metrics = _evaluate(y_test.values, y_pred, y_proba)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir)
            _log_plots(best, X_test, y_test, artifact_dir, name)

        mlflow.sklearn.log_model(best, artifact_path="model")

        LOGGER.info(
            "%s | best CV ROC-AUC=%.4f | test ROC-AUC=%.4f | accuracy=%.4f",
            name,
            search.best_score_,
            metrics["roc_auc"],
            metrics["accuracy"],
        )

        return {
            "name": name,
            "run_id": run.info.run_id,
            "estimator": best,
            "best_params": search.best_params_,
            "cv_roc_auc": float(search.best_score_),
            "test_metrics": metrics,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Heart Disease classifiers")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use a tiny hyper-parameter grid (used by CI)",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Hold-out fraction"
    )
    parser.add_argument("--cv-folds", type=int, default=5, help="StratifiedKFold splits")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    LOGGER.info("MLflow tracking URI: %s", MLFLOW_TRACKING_URI)

    df = load_cleaned()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    LOGGER.info(
        "Loaded data: train=%d, test=%d, features=%d",
        len(X_train),
        len(X_test),
        len(ALL_FEATURES),
    )

    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=RANDOM_STATE)
    grids = _build_grids(args.smoke)

    results = []
    for name, spec in grids.items():
        results.append(
            train_one(
                name=name,
                estimator=spec["estimator"],
                param_grid=spec["param_grid"],
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                cv=cv,
            )
        )

    summary = pd.DataFrame(
        [
            {
                "model": r["name"],
                **{k: v for k, v in r["test_metrics"].items()},
                "cv_roc_auc": r["cv_roc_auc"],
            }
            for r in results
        ]
    )
    print("\n" + "=" * 70)
    print("Cross-validation + held-out test results")
    print("=" * 70)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 70)

    best = max(results, key=lambda r: r["test_metrics"]["roc_auc"])
    LOGGER.info(
        "Best model: %s (test ROC-AUC=%.4f)",
        best["name"],
        best["test_metrics"]["roc_auc"],
    )

    joblib.dump(best["estimator"], PIPELINE_PATH)
    LOGGER.info("Saved best pipeline to %s", PIPELINE_PATH)

    metadata = {
        "best_model": best["name"],
        "best_params": best["best_params"],
        "test_metrics": best["test_metrics"],
        "cv_roc_auc": best["cv_roc_auc"],
        "feature_order": ALL_FEATURES,
        "mlflow_run_id": best["run_id"],
        "trained_at": pd.Timestamp.utcnow().isoformat(),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    LOGGER.info("Saved metadata to %s", METADATA_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
