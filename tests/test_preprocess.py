"""Unit tests for the preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_preprocessor,
    load_cleaned,
    split_features_target,
)


def test_feature_lists_are_disjoint_and_complete():
    assert set(NUMERIC_FEATURES).isdisjoint(set(CATEGORICAL_FEATURES))
    assert set(ALL_FEATURES) == set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES)
    assert TARGET not in ALL_FEATURES


def test_load_cleaned_returns_expected_columns(cleaned_dataframe: pd.DataFrame):
    assert TARGET in cleaned_dataframe.columns
    for col in ALL_FEATURES:
        assert col in cleaned_dataframe.columns


def test_load_cleaned_has_no_missing_values(cleaned_dataframe: pd.DataFrame):
    assert cleaned_dataframe.isna().sum().sum() == 0


def test_load_cleaned_target_is_binary(cleaned_dataframe: pd.DataFrame):
    assert set(cleaned_dataframe[TARGET].unique()) <= {0, 1}


def test_split_features_target_shapes(cleaned_dataframe: pd.DataFrame):
    X, y = split_features_target(cleaned_dataframe)
    assert X.shape[0] == y.shape[0]
    assert X.shape[1] == len(ALL_FEATURES)
    assert list(X.columns) == ALL_FEATURES


def test_split_features_target_rejects_missing_columns():
    df = pd.DataFrame({"age": [1], "sex": [0]})
    with pytest.raises(ValueError):
        split_features_target(df)


def test_preprocessor_output_shape_and_no_nan(synthetic_frame: pd.DataFrame):
    preprocessor = build_preprocessor()
    X = synthetic_frame[ALL_FEATURES]
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] >= len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
    assert not np.isnan(transformed).any()


def test_preprocessor_numeric_columns_are_scaled(synthetic_frame: pd.DataFrame):
    preprocessor = build_preprocessor()
    X = synthetic_frame[ALL_FEATURES]
    transformed = preprocessor.fit_transform(X)
    numeric_block = transformed[:, : len(NUMERIC_FEATURES)]
    means = numeric_block.mean(axis=0)
    stds = numeric_block.std(axis=0)
    assert np.allclose(means, 0.0, atol=1e-6)
    assert np.allclose(stds, 1.0, atol=1e-1)


def test_preprocessor_handles_unseen_categorical_values(synthetic_frame: pd.DataFrame):
    """OneHotEncoder is configured with handle_unknown='ignore'."""
    preprocessor = build_preprocessor()
    train = synthetic_frame[ALL_FEATURES].iloc[:30]
    test = synthetic_frame[ALL_FEATURES].iloc[30:].copy()
    test.loc[test.index[0], "thal"] = 99
    preprocessor.fit(train)
    out = preprocessor.transform(test)
    assert out.shape[0] == len(test)
    assert not np.isnan(out).any()
