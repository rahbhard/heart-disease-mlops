"""Unit tests for the trained pipeline behaviour and inference helper."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.predict import _coerce_to_dataframe, predict
from src.preprocess import ALL_FEATURES


def test_pipeline_predict_returns_binary_labels(
    trained_pipeline: Pipeline, cleaned_dataframe: pd.DataFrame
):
    X = cleaned_dataframe[ALL_FEATURES].head(10)
    y_pred = trained_pipeline.predict(X)
    assert set(np.unique(y_pred)).issubset({0, 1})
    assert len(y_pred) == 10


def test_pipeline_proba_in_unit_interval(
    trained_pipeline: Pipeline, cleaned_dataframe: pd.DataFrame
):
    X = cleaned_dataframe[ALL_FEATURES].head(10)
    proba = trained_pipeline.predict_proba(X)
    assert proba.shape == (10, 2)
    assert (proba >= 0).all() and (proba <= 1).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_pipeline_minimum_accuracy(
    trained_pipeline: Pipeline, cleaned_dataframe: pd.DataFrame
):
    """A trivial sanity check: the model must beat random on the training set."""
    X = cleaned_dataframe[ALL_FEATURES]
    y = cleaned_dataframe["target"]
    score = trained_pipeline.score(X, y)
    assert score > 0.7, f"Pipeline accuracy {score:.3f} unexpectedly low"


def test_predict_helper_returns_required_keys(
    trained_pipeline: Pipeline, sample_record: dict
):
    results = predict(trained_pipeline, [sample_record])
    assert len(results) == 1
    expected_keys = {"prediction", "label", "confidence", "probability_disease"}
    assert expected_keys.issubset(results[0].keys())


def test_predict_helper_label_matches_prediction(
    trained_pipeline: Pipeline, sample_record: dict
):
    results = predict(trained_pipeline, [sample_record])
    out = results[0]
    assert out["label"] == ("disease" if out["prediction"] == 1 else "no_disease")


def test_predict_helper_confidence_bounds(
    trained_pipeline: Pipeline, sample_record: dict
):
    out = predict(trained_pipeline, [sample_record])[0]
    assert 0.0 <= out["confidence"] <= 1.0
    assert 0.0 <= out["probability_disease"] <= 1.0


def test_coerce_rejects_missing_features():
    bad_record = {"age": 50}
    try:
        _coerce_to_dataframe([bad_record])
    except ValueError as exc:
        assert "Missing required features" in str(exc)
    else:
        raise AssertionError("Expected ValueError for missing features")


def test_predict_is_deterministic(trained_pipeline: Pipeline, sample_record: dict):
    a = predict(trained_pipeline, [sample_record])
    b = predict(trained_pipeline, [sample_record])
    assert a == b
    assert False  # intentional break for CI screenshot
