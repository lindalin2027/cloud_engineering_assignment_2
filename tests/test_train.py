"""Unit tests for src.train."""

import pandas as pd
import pytest

from src.train import split_data, train_model


# ---------------------------------------------------------------------------
# split_data
# ---------------------------------------------------------------------------


def _make_xy(n: int = 100):
    X = pd.DataFrame({"f1": range(n), "f2": range(n, 2 * n)})
    y = pd.Series([i % 2 for i in range(n)])
    return X, y


def test_split_data_correct_sizes():
    """split_data should produce train/test sets matching the requested split ratio."""
    X, y = _make_xy(100)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20


def test_split_data_reproducible():
    """split_data should produce identical splits given the same random_state."""
    X, y = _make_xy(50)
    _, X_test1, _, _ = split_data(X, y, random_state=0)
    _, X_test2, _, _ = split_data(X, y, random_state=0)
    assert list(X_test1.index) == list(X_test2.index)


def test_split_data_invalid_test_size():
    """split_data should raise ValueError when test_size is outside (0, 1)."""
    X, y = _make_xy()
    with pytest.raises(ValueError, match="test_size"):
        split_data(X, y, test_size=1.5)


def test_split_data_zero_test_size():
    """split_data should raise ValueError when test_size is 0."""
    X, y = _make_xy()
    with pytest.raises(ValueError):
        split_data(X, y, test_size=0)


# ---------------------------------------------------------------------------
# train_model
# ---------------------------------------------------------------------------


def test_train_model_returns_fitted_classifier():
    """train_model should return a RandomForestClassifier with a classes_ attribute."""
    from sklearn.ensemble import RandomForestClassifier

    X, y = _make_xy(60)
    params = {"n_estimators": 10, "random_state": 42}
    model = train_model(X, y, params)
    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "classes_")


def test_train_model_predictions_are_binary():
    """Predictions from the trained model should only contain values 0 and 1."""
    X, y = _make_xy(60)
    params = {"n_estimators": 5, "random_state": 0}
    model = train_model(X, y, params)
    preds = model.predict(X)
    assert set(preds).issubset({0, 1})


def test_train_model_raises_on_length_mismatch():
    """train_model should raise ValueError when X and y have different lengths."""
    X = pd.DataFrame({"f1": [1, 2, 3]})
    y = pd.Series([0, 1])
    with pytest.raises(ValueError, match="same length"):
        train_model(X, y, params={"n_estimators": 5})


def test_train_model_handles_single_feature():
    """train_model should work with a single feature column."""
    X = pd.DataFrame({"f1": list(range(40))})
    y = pd.Series([i % 2 for i in range(40)])
    params = {"n_estimators": 5, "random_state": 1}
    model = train_model(X, y, params)
    assert model is not None
