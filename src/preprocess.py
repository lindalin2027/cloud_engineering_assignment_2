"""Preprocessing module — cleans and prepares the raw Telco churn dataset."""

import logging
from typing import List

import pandas as pd

logger = logging.getLogger(__name__)

# Columns that carry no predictive signal (identifiers / geo / leakage)
DROP_COLUMNS: List[str] = [
    "CustomerID",
    "Count",
    "Country",
    "State",
    "City",
    "Zip Code",
    "Lat Long",
    "Latitude",
    "Longitude",
    "Churn Reason",
    "Churn Score",
    "CLTV",
    "Churn Label",
]

# Binary yes/no columns to encode as 0/1.
# "No phone service" and "No internet service" are treated as 0 (service not active).
BINARY_MAP = {
    "No": 0,
    "Yes": 1,
    "Male": 0,
    "Female": 1,
    "No phone service": 0,
    "No internet service": 0,
}


def fix_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the 'Total Charges' column from object to float.

    The source Excel file stores some entries as strings; rows that cannot be
    converted are set to NaN and subsequently dropped.

    Args:
        df: Raw DataFrame as loaded by :func:`src.ingest.load_data`.

    Returns:
        DataFrame with 'Total Charges' cast to float64.

    Raises:
        KeyError: If 'Total Charges' column is missing.
    """
    if "Total Charges" not in df.columns:
        raise KeyError("'Total Charges' column not found in DataFrame")

    df = df.copy()
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    logger.debug(
        "Converted 'Total Charges' to numeric; %d NaN values",
        df["Total Charges"].isna().sum(),
    )
    return df


def drop_irrelevant_columns(
    df: pd.DataFrame, columns: List[str] = DROP_COLUMNS
) -> pd.DataFrame:
    """Remove columns that are not useful for model training.

    Args:
        df: Input DataFrame.
        columns: Column names to drop; any that don't exist are ignored.

    Returns:
        DataFrame with the specified columns removed.
    """
    existing = [c for c in columns if c in df.columns]
    df = df.drop(columns=existing)
    logger.debug("Dropped %d columns: %s", len(existing), existing)
    return df


def encode_binary_columns(
    df: pd.DataFrame, mapping: dict = BINARY_MAP
) -> pd.DataFrame:
    """Replace Yes/No and Male/Female string values with 0 and 1.

    Args:
        df: Input DataFrame.
        mapping: Dictionary of string replacements.

    Returns:
        DataFrame with binary string values replaced by integers.
    """
    df = df.copy()
    df = df.replace(to_replace=mapping)
    logger.debug("Encoded binary columns using mapping: %s", mapping)
    return df


def drop_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that contain any NaN values.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with rows containing NaN values removed.

    Raises:
        ValueError: If the resulting DataFrame is empty.
    """
    before = len(df)
    df = df.dropna()
    dropped = before - len(df)
    if dropped:
        logger.info("Dropped %d rows with missing values", dropped)
    if df.empty:
        raise ValueError("DataFrame is empty after dropping missing values")
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run all preprocessing steps in sequence.

    Args:
        df: Raw DataFrame as returned by :func:`src.ingest.load_data`.

    Returns:
        Cleaned DataFrame ready for feature engineering.
    """
    logger.info("Starting preprocessing pipeline")
    df = fix_total_charges(df)
    df = encode_binary_columns(df)
    df = drop_irrelevant_columns(df)
    df = drop_missing(df)
    logger.info("Preprocessing complete; output shape: %s", df.shape)
    return df
