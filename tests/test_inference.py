import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.config import HOLDOUT_PATH, METADATA_PATH, OOF_PATH, SAMPLE_BATCH, RetentionAssumptions
from src.economics import optimal_threshold, profit_curve
from src.explain import transform, unwrap
from src.inference import (
    explain_customer,
    load_explainer,
    load_model,
    predict_proba,
    score_customers,
    score_one,
)


def test_model_scores_raw_csv_rows(raw):
    proba = predict_proba(raw.head(50))  # includes customerID and Churn columns
    assert proba.shape == (50,)
    assert np.all((proba > 0) & (proba < 1))


def test_blank_total_charges_string_is_scored(raw):
    row = raw[raw["TotalCharges"].astype(str).str.strip() == ""].head(1)
    assert np.isfinite(predict_proba(row)).all()


def test_probability_is_order_sensitive_to_contract(customer):
    month = predict_proba(pd.DataFrame([customer]))[0]
    two_year = predict_proba(pd.DataFrame([{**customer, "Contract": "Two year"}]))[0]
    assert two_year < month


def test_score_customers_ranks_by_expected_value():
    batch = pd.read_csv(SAMPLE_BATCH)
    ranked = score_customers(batch)
    assert len(ranked) == len(batch)
    assert ranked["expected_value"].is_monotonic_decreasing
    assert (ranked["contact"] == (ranked["expected_value"] > 0)).all()
    assert ranked["priority_rank"].tolist() == list(range(1, len(batch) + 1))
    assert set(ranked["risk_segment"]) <= {"High", "Medium", "Low"}


def test_assumptions_change_expected_value_not_probability(customer):
    cheap = score_one(customer, RetentionAssumptions(offer_cost=10))
    pricey = score_one(customer, RetentionAssumptions(offer_cost=100))
    assert cheap["churn_probability"] == pricey["churn_probability"]
    assert cheap["expected_value"] - pricey["expected_value"] == pytest.approx(90)


def test_shap_contributions_are_additive(customer):
    row = pd.DataFrame([customer])
    shap_values, base, _ = load_explainer().explain(row)
    pipeline = unwrap(load_model())
    margin = pipeline.named_steps["model"].predict(transform(pipeline, row), output_margin=True)[0]
    assert base + shap_values.iloc[0].sum() == pytest.approx(float(margin), abs=1e-3)


def test_explanation_is_plain_language(customer):
    exp = explain_customer(pd.DataFrame([customer]), top_k=3)
    assert len(exp["contributions"]) == 3
    first = exp["contributions"][0]
    assert first["direction"] in {"up", "down"}
    assert "churn risk" in first["text"]
    assert "__" not in first["text"]  # no encoded column names leak to users


def test_metadata_metrics_are_reproducible_from_saved_predictions():
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    hold = pd.read_csv(HOLDOUT_PATH)
    reported = meta["final_model"]["holdout"]
    assert roc_auc_score(hold["churn"], hold["churn_probability"]) == pytest.approx(
        reported["roc_auc"]
    )
    assert average_precision_score(hold["churn"], hold["churn_probability"]) == pytest.approx(
        reported["pr_auc"]
    )
    assert brier_score_loss(hold["churn"], hold["churn_probability"]) == pytest.approx(
        reported["brier"]
    )

    oof = pd.read_csv(OOF_PATH)
    a = RetentionAssumptions(**meta["business"]["assumptions"])
    curve = profit_curve(oof["churn"], oof["churn_probability"], oof["MonthlyCharges"], a)
    assert optimal_threshold(curve)["threshold"] == meta["business"]["optimal_threshold"]


def test_saved_model_matches_saved_holdout_predictions(cleaned):
    hold = pd.read_csv(HOLDOUT_PATH).head(100)
    rows = cleaned.set_index("customerID").loc[hold["customerID"]].reset_index()
    np.testing.assert_allclose(predict_proba(rows), hold["churn_probability"], rtol=1e-6)


def test_holdout_and_train_do_not_overlap():
    hold = set(pd.read_csv(HOLDOUT_PATH)["customerID"])
    train = set(pd.read_csv(OOF_PATH)["customerID"])
    assert hold.isdisjoint(train)
    assert len(hold) + len(train) == 7043
