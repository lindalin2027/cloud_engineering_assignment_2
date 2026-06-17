"""Unit tests for src.preprocess."""

import pandas as pd
import pytest

from src.preprocess import (
    drop_irrelevant_columns,
    drop_missing,
    encode_binary_columns,
    fix_total_charges,
    preprocess,
)


# ---------------------------------------------------------------------------
# fix_total_charges
# ---------------------------------------------------------------------------


def test_fix_total_charges_converts_strings():
    """fix_total_charges should convert numeric strings to float."""
    df = pd.DataFrame({"Total Charges": ["18.80", "3046.05", ""]})
    result = fix_total_charges(df)
    assert result["Total Charges"].dtype == float
    assert pd.isna(result.loc[2, "Total Charges"])


def test_fix_total_charges_raises_on_missing_column():
    """fix_total_charges should raise KeyError when column is absent."""
    df = pd.DataFrame({"Monthly Charges": [20.0]})
    with pytest.raises(KeyError):
        fix_total_charges(df)


# ---------------------------------------------------------------------------
# encode_binary_columns
# ---------------------------------------------------------------------------


def test_encode_binary_columns_replaces_yes_no():
    """encode_binary_columns should replace Yes/No with 1/0."""
    df = pd.DataFrame({"Partner": ["Yes", "No", "Yes"]})
    result = encode_binary_columns(df)
    assert list(result["Partner"]) == [1, 0, 1]


def test_encode_binary_columns_leaves_other_values_unchanged():
    """encode_binary_columns should not alter non-binary string values."""
    df = pd.DataFrame({"Contract": ["Month-to-month", "Two year"]})
    result = encode_binary_columns(df)
    assert list(result["Contract"]) == ["Month-to-month", "Two year"]


# ---------------------------------------------------------------------------
# drop_irrelevant_columns
# ---------------------------------------------------------------------------


def test_drop_irrelevant_columns_removes_present():
    """drop_irrelevant_columns should remove columns that exist in the list."""
    df = pd.DataFrame({"CustomerID": ["A"], "Feature": [1]})
    result = drop_irrelevant_columns(df, columns=["CustomerID"])
    assert "CustomerID" not in result.columns
    assert "Feature" in result.columns


def test_drop_irrelevant_columns_ignores_absent():
    """drop_irrelevant_columns should not raise if a listed column is missing."""
    df = pd.DataFrame({"Feature": [1, 2]})
    result = drop_irrelevant_columns(df, columns=["NonExistent"])
    assert list(result.columns) == ["Feature"]


# ---------------------------------------------------------------------------
# drop_missing
# ---------------------------------------------------------------------------


def test_drop_missing_removes_nan_rows():
    """drop_missing should remove rows containing NaN values."""
    df = pd.DataFrame({"A": [1.0, None, 3.0], "B": [4.0, 5.0, None]})
    result = drop_missing(df)
    assert len(result) == 1
    assert result.iloc[0]["A"] == 1.0


def test_drop_missing_raises_when_all_rows_nan():
    """drop_missing should raise ValueError when every row is removed."""
    df = pd.DataFrame({"A": [None, None]})
    with pytest.raises(ValueError, match="empty"):
        drop_missing(df)


# ---------------------------------------------------------------------------
# preprocess (integration)
# ---------------------------------------------------------------------------


def _make_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CustomerID": ["001"],
            "Count": [1],
            "Country": ["US"],
            "State": ["CA"],
            "City": ["LA"],
            "Zip Code": [90001],
            "Lat Long": ["34.0, -118.0"],
            "Latitude": [34.0],
            "Longitude": [-118.0],
            "Gender": ["Male"],
            "Senior Citizen": ["No"],
            "Partner": ["Yes"],
            "Dependents": ["No"],
            "Tenure Months": [24],
            "Phone Service": ["Yes"],
            "Multiple Lines": ["No"],
            "Internet Service": ["Fiber optic"],
            "Online Security": ["No"],
            "Online Backup": ["Yes"],
            "Device Protection": ["No"],
            "Tech Support": ["No"],
            "Streaming TV": ["No"],
            "Streaming Movies": ["No"],
            "Contract": ["Month-to-month"],
            "Paperless Billing": ["Yes"],
            "Payment Method": ["Electronic check"],
            "Monthly Charges": [70.7],
            "Total Charges": ["1697.0"],
            "Churn Label": ["No"],
            "Churn Value": [0],
            "Churn Score": [30],
            "CLTV": [4000],
            "Churn Reason": [None],
        }
    )


def test_preprocess_happy_path():
    """preprocess should return a cleaned DataFrame without identifier columns."""
    df = _make_raw_df()
    result = preprocess(df)
    assert "CustomerID" not in result.columns
    assert "Total Charges" in result.columns
    assert result["Total Charges"].dtype == float


def test_preprocess_raises_on_empty_input():
    """preprocess should raise when all rows are removed during cleaning."""
    df = pd.DataFrame(
        {
            "Total Charges": [None],
            "Gender": ["Male"],
            "Senior Citizen": ["No"],
            "Partner": ["No"],
            "Churn Value": [0],
        }
    )
    with pytest.raises(ValueError):
        preprocess(df)
