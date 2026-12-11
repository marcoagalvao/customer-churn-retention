"""Scoring, retention ranking and per-customer explanations for the app and the API."""

from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_ASSUMPTIONS,
    ID_COL,
    INPUT_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    SHAP_BACKGROUND_PATH,
    RetentionAssumptions,
)
from src.data import validate_input
from src.economics import expected_value_of_action, revenue_at_risk, risk_segment
from src.explain import ChurnExplainer, describe_contributions


@lru_cache(maxsize=1)
def load_model():
    """Calibrated end-to-end pipeline: raw customer rows in, churn probability out."""
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    """Metrics and schema written by ``src.train``. Nothing in the UI is hard-coded."""
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_explainer() -> ChurnExplainer:
    background = pd.read_csv(SHAP_BACKGROUND_PATH)
    return ChurnExplainer(load_model(), background)


def optimal_threshold() -> float:
    return float(load_metadata()["business"]["optimal_threshold"])


def predict_proba(df: pd.DataFrame) -> np.ndarray:
    """Calibrated churn probability for each row of raw customer data."""
    validate_input(df)
    return load_model().predict_proba(df[INPUT_COLUMNS])[:, 1]


def score_customers(
    df: pd.DataFrame, assumptions: RetentionAssumptions = DEFAULT_ASSUMPTIONS
) -> pd.DataFrame:
    """Score a batch and rank it by the expected value of a retention action.

    Returns the input columns plus probability, risk segment, recommended action,
    revenue at risk, expected value of the offer and whether to contact (EV > 0),
    sorted from the most to the least valuable customer to contact.
    """
    proba = predict_proba(df)
    out = df.copy()
    out["churn_probability"] = proba
    segments = [risk_segment(p) for p in proba]
    out["risk_segment"] = [s["name"] for s in segments]
    out["recommended_action"] = [s["action"] for s in segments]
    monthly = pd.to_numeric(out["MonthlyCharges"], errors="coerce").to_numpy()
    out["revenue_at_risk"] = revenue_at_risk(monthly, assumptions)
    out["expected_value"] = expected_value_of_action(proba, monthly, assumptions)
    out["contact"] = out["expected_value"] > 0
    out = out.sort_values("expected_value", ascending=False).reset_index(drop=True)
    out.insert(0, "priority_rank", np.arange(1, len(out) + 1))
    return out


def explain_customer(df_row: pd.DataFrame, top_k: int = 5) -> dict:
    """Plain-language SHAP explanation for a single customer row."""
    validate_input(df_row)
    row = df_row[INPUT_COLUMNS].iloc[[0]]
    shap_values, base_value, features = load_explainer().explain(row)
    contributions = describe_contributions(shap_values.iloc[0], features.iloc[0], top_k=top_k)
    return {
        "base_value": base_value,
        "contributions": contributions,
        "all_contributions": shap_values.iloc[0].sort_values(key=abs, ascending=False).to_dict(),
    }


def score_one(customer: dict, assumptions: RetentionAssumptions = DEFAULT_ASSUMPTIONS) -> dict:
    """Score one customer given as a dict of raw fields."""
    row = pd.DataFrame([customer])
    scored = score_customers(row, assumptions).iloc[0]
    explanation = explain_customer(row)
    result = {
        "churn_probability": float(scored["churn_probability"]),
        "risk_segment": scored["risk_segment"],
        "recommended_action": scored["recommended_action"],
        "revenue_at_risk": float(scored["revenue_at_risk"]),
        "expected_value": float(scored["expected_value"]),
        "contact": bool(scored["contact"]),
        "top_factors": explanation["contributions"],
    }
    if ID_COL in customer:
        result[ID_COL] = customer[ID_COL]
    return result
