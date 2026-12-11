import pandas as pd
import pytest

from src.config import INPUT_COLUMNS
from src.data import split_features_target, validate_input


def test_raw_shape(raw):
    assert raw.shape == (7043, 21)
    assert raw["customerID"].is_unique


def test_blank_total_charges_are_new_customers(raw, cleaned):
    blank = raw["TotalCharges"].astype(str).str.strip() == ""
    assert blank.sum() == 11
    assert (raw.loc[blank, "tenure"] == 0).all()
    assert (cleaned.loc[blank, "TotalCharges"] == 0).all()
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert len(cleaned) == len(raw), "no customer may be dropped"


def test_target_is_binary(cleaned):
    assert set(cleaned["Churn"].unique()) == {0, 1}
    assert cleaned["Churn"].mean() == pytest.approx(0.2654, abs=1e-3)


def test_split_features_target_drops_id_and_target(cleaned):
    X, y = split_features_target(cleaned)
    assert "Churn" not in X and "customerID" not in X
    assert set(INPUT_COLUMNS) == set(X.columns)
    assert len(y) == len(X)


def test_validate_input_reports_missing_columns(raw):
    with pytest.raises(ValueError, match="Contract"):
        validate_input(raw.drop(columns=["Contract"]))
    with pytest.raises(ValueError, match="no rows"):
        validate_input(raw.iloc[0:0])
    assert validate_input(raw) is raw  # extra columns (customerID, Churn) are allowed


def test_validate_input_accepts_only_required_columns(raw):
    validate_input(pd.DataFrame(raw[INPUT_COLUMNS].head(3)))
