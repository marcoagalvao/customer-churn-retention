"""Loading, cleaning and validation of the IBM Telco Customer Churn data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DATA_RAW, ID_COL, INPUT_COLUMNS, TARGET


def load_raw(path: str | Path = DATA_RAW) -> pd.DataFrame:
    """Read the raw Kaggle CSV exactly as published."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a typed copy of the raw data.

    ``TotalCharges`` is stored as text and is blank for 11 customers. All of them
    have ``tenure == 0``: they signed up but have not been billed yet, so their
    total charges are 0, not missing. Any other unparsable value is left as NaN
    and handled by the imputer inside the model pipeline.
    """
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(
        out["TotalCharges"].astype(str).str.strip().replace("", None), errors="coerce"
    )
    new_customers = out["TotalCharges"].isna() & (out["tenure"] == 0)
    out.loc[new_customers, "TotalCharges"] = 0.0
    if TARGET in out.columns and out[TARGET].dtype == object:
        out[TARGET] = out[TARGET].map({"Yes": 1, "No": 0}).astype(int)
    return out


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned frame into model inputs and the binary target."""
    X = df.drop(columns=[c for c in (TARGET, ID_COL) if c in df.columns])
    return X, df[TARGET].astype(int)


def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    """Check that a scoring frame has every required input column.

    Extra columns (for example ``customerID`` or ``Churn``) are allowed and ignored.
    """
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("The input has no rows.")
    return df
