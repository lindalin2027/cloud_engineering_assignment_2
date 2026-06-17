"""Unit tests for src.ingest."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.ingest import load_data


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_load_data_returns_dataframe(tmp_path):
    """load_data should return a non-empty DataFrame for a valid Excel file."""
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    xl_path = tmp_path / "sample.xlsx"
    df.to_excel(xl_path, index=False)

    result = load_data(xl_path)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert list(result.columns) == ["A", "B"]


def test_load_data_preserves_all_rows(tmp_path):
    """load_data should load all rows without dropping any."""
    df = pd.DataFrame({"x": range(100)})
    xl_path = tmp_path / "big.xlsx"
    df.to_excel(xl_path, index=False)

    result = load_data(xl_path)

    assert len(result) == 100


# ---------------------------------------------------------------------------
# Unhappy path
# ---------------------------------------------------------------------------


def test_load_data_raises_for_missing_file():
    """load_data should raise FileNotFoundError when the file does not exist."""
    with pytest.raises(FileNotFoundError):
        load_data(Path("/nonexistent/path/data.xlsx"))


def test_load_data_raises_for_empty_file(tmp_path):
    """load_data should raise ValueError when the Excel file contains no rows."""
    df = pd.DataFrame({"A": pd.Series([], dtype="object")})
    xl_path = tmp_path / "empty.xlsx"
    df.to_excel(xl_path, index=False)

    with pytest.raises(ValueError, match="empty"):
        load_data(xl_path)
