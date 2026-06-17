"""Model training module — fits a RandomForest classifier for churn prediction."""

import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split feature matrix and target into train and test sets.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        test_size: Fraction of samples to use for the test split.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).

    Raises:
        ValueError: If test_size is not in (0, 1).
    """
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(
        "Train/test split: %d train, %d test samples", len(X_train), len(X_test)
    )
    return X_train, X_test, y_train, y_test


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Dict[str, Any],
) -> RandomForestClassifier:
    """Fit a RandomForestClassifier on the training data.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        params: Hyperparameters forwarded to RandomForestClassifier
                (e.g. n_estimators, max_depth, random_state).

    Returns:
        Fitted RandomForestClassifier instance.

    Raises:
        ValueError: If X_train and y_train have different lengths.
    """
    if len(X_train) != len(y_train):
        raise ValueError(
            f"X_train and y_train must have the same length, "
            f"got {len(X_train)} and {len(y_train)}"
        )

    model_params = {k: v for k, v in params.items() if k not in ("type", "test_size")}
    logger.info("Training RandomForestClassifier with params: %s", model_params)
    clf = RandomForestClassifier(**model_params)
    clf.fit(X_train, y_train)
    logger.info("Training complete")
    return clf


def save_model(model: RandomForestClassifier, path: Path) -> Path:
    """Persist a trained model to disk using joblib.

    Args:
        model: Fitted model to save.
        path: Destination file path (e.g. artifacts/models/model.joblib).

    Returns:
        Absolute path to the saved model file.

    Raises:
        OSError: If the directory cannot be created or the file cannot be written.
    """
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        logger.info("Model saved to %s", path)
    except OSError as exc:
        logger.error("Failed to save model to %s: %s", path, exc)
        raise
    return path
