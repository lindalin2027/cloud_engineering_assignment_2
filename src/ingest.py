"""Data ingestion module — reads the raw Telco churn Excel file."""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_data(path: Path) -> pd.DataFrame:
    """Load the raw Telco customer churn dataset from an Excel file.

    Args:
        path: Filesystem path to the .xlsx file.

    Returns:
        DataFrame containing the raw dataset.

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        ValueError: If the loaded file is empty.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    logger.info("Loading data from %s", path)
    df = pd.read_excel(path)

    if df.empty:
        raise ValueError(f"Loaded dataset is empty: {path}")

    logger.info("Loaded dataset with shape %s", df.shape)
    return df
