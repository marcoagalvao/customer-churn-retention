import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info():
    info = client.get("/model-info").json()
    assert 0 < info["optimal_threshold"] < 1
    assert info["holdout"]["roc_auc"] > 0.8


def test_predict(customer):
    r = client.post("/predict", json=customer)
    assert r.status_code == 200
    body = r.json()
    assert 0 < body["churn_probability"] < 1
    assert body["risk_segment"] in {"High", "Medium", "Low"}
    assert body["customerID"] == "TEST-0001"
    assert len(body["top_factors"]) == 5


def test_predict_accepts_assumptions_as_query_params(customer):
    base = client.post("/predict", json=customer).json()
    cheap = client.post("/predict?offer_cost=10", json=customer).json()
    assert cheap["expected_value"] - base["expected_value"] == pytest.approx(40)


def test_predict_rejects_invalid_category(customer):
    assert client.post("/predict", json={**customer, "Contract": "Weekly"}).status_code == 422


def test_predict_batch_ranks_by_expected_value(customer):
    loyal = {**customer, "customerID": "TEST-0002", "Contract": "Two year", "tenure": 60}
    loyal.pop("TotalCharges")  # optional: estimated as tenure x monthly charges
    r = client.post("/predict-batch", json={"customers": [loyal, customer]})
    assert r.status_code == 200
    body = r.json()
    assert body["customers_scored"] == 2
    values = [c["expected_value"] for c in body["ranking"]]
    assert values == sorted(values, reverse=True)
    assert body["ranking"][0]["customerID"] == "TEST-0001"
