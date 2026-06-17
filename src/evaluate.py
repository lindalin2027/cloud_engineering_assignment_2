"""Model evaluation module — computes and persists classification metrics."""

import json
import logging
from pathlib import Path
from typing import Dict

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def compute_metrics(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, float]:
    """Generate evaluation metrics for a fitted classification model.

    Args:
        model: Fitted model with a predict / predict_proba interface.
        X_test: Test feature matrix.
        y_test: True labels for the test set.

    Returns:
        Dictionary containing accuracy, precision, recall, and roc_auc.

    Raises:
        ValueError: If X_test and y_test have different lengths.
    """
    if len(X_test) != len(y_test):
        raise ValueError(
            f"X_test and y_test lengths differ: {len(X_test)} vs {len(y_test)}"
        )

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
    }

    logger.info("Evaluation metrics: %s", metrics)
    report = classification_report(y_test, y_pred)
    logger.debug("Classification report:\n%s", report)

    return metrics


def save_metrics(metrics: Dict[str, float], path: Path) -> Path:
    """Write evaluation metrics to a JSON file.

    Args:
        metrics: Dictionary of metric names to values.
        path: Destination file path (e.g. artifacts/metrics/metrics.json).

    Returns:
        Absolute path to the saved metrics file.

    Raises:
        OSError: If the file cannot be written.
    """
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        logger.info("Metrics saved to %s", path)
    except OSError as exc:
        logger.error("Failed to save metrics to %s: %s", path, exc)
        raise
    return path
