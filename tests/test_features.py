"""Unit tests for src.features."""

import pandas as pd
import pytest

from src.features import (
    add_charge_per_month,
    add_service_count,
    add_tenure_group,
    build_features,
    encode_categoricals,
)


# ---------------------------------------------------------------------------
# add_charge_per_month
# ---------------------------------------------------------------------------


def test_add_charge_per_month_happy():
    """charge_per_month should equal Monthly Charges / (Tenure Months + 1)."""
    df = pd.DataFrame({"Monthly Charges": [70.0], "Tenure Months": [6]})
    result = add_charge_per_month(df)
    expected = 70.0 / 7
    assert abs(result.loc[0, "charge_per_month"] - expected) < 1e-6


def test_add_charge_per_month_zero_tenure():
    """charge_per_month should handle zero tenure without division-by-zero."""
    df = pd.DataFrame({"Monthly Charges": [50.0], "Tenure Months": [0]})
    result = add_charge_per_month(df)
    assert result.loc[0, "charge_per_month"] == 50.0


def test_add_charge_per_month_missing_column():
    """add_charge_per_month should raise KeyError when a required column is absent."""
    df = pd.DataFrame({"Monthly Charges": [50.0]})
    with pytest.raises(KeyError):
        add_charge_per_month(df)


# ---------------------------------------------------------------------------
# add_tenure_group
# ---------------------------------------------------------------------------


def test_add_tenure_group_short():
    """Customers with tenure ≤ 12 months should be assigned group 0 (short)."""
    df = pd.DataFrame({"Tenure Months": [1, 12]})
    result = add_tenure_group(df)
    assert all(result["tenure_group"] == 0)


def test_add_tenure_group_long():
    """Customers with tenure 25–48 months should be assigned group 2 (long)."""
    df = pd.DataFrame({"Tenure Months": [25, 48]})
    result = add_tenure_group(df)
    assert all(result["tenure_group"] == 2)


def test_add_tenure_group_missing_column():
    """add_tenure_group should raise KeyError when 'Tenure Months' is absent."""
    df = pd.DataFrame({"Other": [10]})
    with pytest.raises(KeyError):
        add_tenure_group(df)


# ---------------------------------------------------------------------------
# add_service_count
# ---------------------------------------------------------------------------


def test_add_service_count_sums_binary_flags():
    """service_count should equal the number of services with value 1."""
    df = pd.DataFrame(
        {
            "Online Security": [1, 0],
            "Online Backup": [1, 1],
            "Device Protection": [0, 0],
            "Tech Support": [1, 0],
            "Streaming TV": [0, 1],
            "Streaming Movies": [1, 0],
        }
    )
    result = add_service_count(df)
    assert result.loc[0, "service_count"] == 4
    assert result.loc[1, "service_count"] == 2


def test_add_service_count_no_service_columns():
    """add_service_count should return 0 when no service columns are present."""
    df = pd.DataFrame({"Unrelated": [1, 2]})
    result = add_service_count(df)
    assert all(result["service_count"] == 0)


# ---------------------------------------------------------------------------
# encode_categoricals
# ---------------------------------------------------------------------------


def test_encode_categoricals_produces_integers():
    """encode_categoricals should convert string categories to integer codes."""
    df = pd.DataFrame({"Contract": ["Month-to-month", "Two year", "One year"]})
    result = encode_categoricals(df, columns=["Contract"])
    assert result["Contract"].dtype in (int, "int64", "int32")


def test_encode_categoricals_skips_absent_columns():
    """encode_categoricals should not raise when a column is not in the DataFrame."""
    df = pd.DataFrame({"Feature": [1, 2]})
    result = encode_categoricals(df, columns=["NonExistent"])
    assert "NonExistent" not in result.columns


# ---------------------------------------------------------------------------
# build_features (integration)
# ---------------------------------------------------------------------------


def _make_preprocessed_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Tenure Months": [24, 5, 60],
            "Monthly Charges": [70.0, 20.0, 100.0],
            "Total Charges": [1680.0, 100.0, 6000.0],
            "Gender": [0, 1, 0],
            "Senior Citizen": [0, 0, 1],
            "Partner": [1, 0, 1],
            "Dependents": [0, 0, 1],
            "Phone Service": [1, 1, 1],
            "Multiple Lines": [0, 0, 1],
            "Internet Service": ["Fiber optic", "DSL", "No"],
            "Online Security": [0, 1, 0],
            "Online Backup": [1, 0, 1],
            "Device Protection": [0, 0, 1],
            "Tech Support": [0, 1, 0],
            "Streaming TV": [1, 0, 0],
            "Streaming Movies": [0, 0, 1],
            "Contract": ["Month-to-month", "One year", "Two year"],
            "Paperless Billing": [1, 0, 1],
            "Payment Method": ["Electronic check", "Mailed check", "Bank transfer (automatic)"],
            "Churn Value": [1, 0, 0],
        }
    )


def test_build_features_separates_target():
    """build_features should return X without Churn Value and y as Churn Value."""
    df = _make_preprocessed_df()
    X, y = build_features(df)
    assert "Churn Value" not in X.columns
    assert list(y) == [1, 0, 0]


def test_build_features_adds_engineered_columns():
    """build_features should add charge_per_month, tenure_group, service_count."""
    df = _make_preprocessed_df()
    X, _ = build_features(df)
    for col in ("charge_per_month", "tenure_group", "service_count"):
        assert col in X.columns, f"Expected column '{col}' in feature matrix"


def test_build_features_raises_without_target():
    """build_features should raise KeyError when Churn Value column is missing."""
    df = _make_preprocessed_df().drop(columns=["Churn Value"])
    with pytest.raises(KeyError):
        build_features(df)
