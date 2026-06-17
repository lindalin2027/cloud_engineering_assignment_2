"""Feature engineering module — builds additional features and encodes categoricals."""

import logging
from typing import Tuple

import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# Multi-class categorical columns that require label encoding
CATEGORICAL_COLUMNS = ["Internet Service", "Contract", "Payment Method"]

# Service columns used to build an aggregate "service count" feature
SERVICE_COLUMNS = [
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
]

TARGET_COLUMN = "Churn Value"


def add_charge_per_month(df: pd.DataFrame) -> pd.DataFrame:
    """Add a feature representing average monthly charge over the customer lifetime.

    charge_per_month = Monthly Charges / (Tenure Months + 1)

    Adding 1 to the denominator avoids division by zero for new customers.

    Args:
        df: Preprocessed DataFrame containing 'Monthly Charges' and 'Tenure Months'.

    Returns:
        DataFrame with an additional 'charge_per_month' column.

    Raises:
        KeyError: If required columns are missing.
    """
    required = {"Monthly Charges", "Tenure Months"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns for charge_per_month: {missing}")

    df = df.copy()
    df["charge_per_month"] = df["Monthly Charges"] / (df["Tenure Months"] + 1)
    logger.debug("Added 'charge_per_month' feature")
    return df


def add_tenure_group(df: pd.DataFrame) -> pd.DataFrame:
    """Bin 'Tenure Months' into categorical tenure groups encoded as integers.

    Bins: 0 → short (0–12 months), 1 → medium (13–24), 2 → long (25–48), 3 → loyal (49+).

    Args:
        df: Preprocessed DataFrame containing 'Tenure Months'.

    Returns:
        DataFrame with an additional 'tenure_group' column (integer 0–3).

    Raises:
        KeyError: If 'Tenure Months' column is missing.
    """
    if "Tenure Months" not in df.columns:
        raise KeyError("'Tenure Months' column not found in DataFrame")

    df = df.copy()
    df["tenure_group"] = pd.cut(
        df["Tenure Months"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=[0, 1, 2, 3],
    ).astype(int)
    logger.debug("Added 'tenure_group' feature")
    return df


def add_service_count(df: pd.DataFrame) -> pd.DataFrame:
    """Count how many optional services a customer has subscribed to.

    Service columns are expected to have been binary-encoded (1 = subscribed).

    Args:
        df: Preprocessed DataFrame with binary-encoded service columns.

    Returns:
        DataFrame with an additional 'service_count' column.
    """
    available = [c for c in SERVICE_COLUMNS if c in df.columns]
    df = df.copy()
    df["service_count"] = df[available].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    logger.debug("Added 'service_count' feature using %d service columns", len(available))
    return df


def encode_categoricals(
    df: pd.DataFrame,
    columns: list = CATEGORICAL_COLUMNS,
) -> pd.DataFrame:
    """Label-encode multi-class categorical columns in place.

    Args:
        df: Input DataFrame.
        columns: Column names to encode; any that don't exist are skipped.

    Returns:
        DataFrame with categorical columns replaced by integer codes.
    """
    df = df.copy()
    le = LabelEncoder()
    for col in columns:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))
            logger.debug("Label-encoded column '%s'", col)
    return df


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Run all feature engineering steps and split features from target.

    Args:
        df: Preprocessed DataFrame as returned by :func:`src.preprocess.preprocess`.

    Returns:
        Tuple of (feature DataFrame X, target Series y).

    Raises:
        KeyError: If the target column 'Churn Value' is missing.
    """
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Target column '{TARGET_COLUMN}' not found in DataFrame")

    logger.info("Building features")
    df = add_charge_per_month(df)
    df = add_tenure_group(df)
    df = add_service_count(df)
    df = encode_categoricals(df)

    y = df[TARGET_COLUMN]
    X = df.drop(columns=[TARGET_COLUMN])

    logger.info("Feature matrix shape: %s, target shape: %s", X.shape, y.shape)
    return X, y
