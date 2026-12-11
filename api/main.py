"""REST API for churn scoring and retention ranking.

Run from the repository root:

    uvicorn api.main:app --reload

Interactive docs at http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.config import DEFAULT_ASSUMPTIONS, INPUT_COLUMNS, RetentionAssumptions
from src.inference import load_metadata, score_customers, score_one

YesNo = Literal["Yes", "No"]
InternetDependent = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """One customer, with the same raw fields as the IBM Telco dataset."""

    customerID: str | None = Field(default=None, examples=["7590-VHVEG"])
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetDependent
    OnlineBackup: InternetDependent
    DeviceProtection: InternetDependent
    TechSupport: InternetDependent
    StreamingTV: InternetDependent
    StreamingMovies: InternetDependent
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(gt=0, le=1000)
    TotalCharges: float | None = Field(default=None, ge=0)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "customerID": "DEMO-0001",
                    "gender": "Female",
                    "SeniorCitizen": 1,
                    "Partner": "No",
                    "Dependents": "No",
                    "tenure": 4,
                    "PhoneService": "Yes",
                    "MultipleLines": "Yes",
                    "InternetService": "Fiber optic",
                    "OnlineSecurity": "No",
                    "OnlineBackup": "No",
                    "DeviceProtection": "No",
                    "TechSupport": "No",
                    "StreamingTV": "No",
                    "StreamingMovies": "No",
                    "Contract": "Month-to-month",
                    "PaperlessBilling": "Yes",
                    "PaymentMethod": "Electronic check",
                    "MonthlyCharges": 95.0,
                    "TotalCharges": 380.0,
                }
            ]
        }
    }


class Assumptions(BaseModel):
    offer_cost: float = Field(default=DEFAULT_ASSUMPTIONS.offer_cost, ge=0)
    success_rate: float = Field(default=DEFAULT_ASSUMPTIONS.success_rate, ge=0, le=1)
    horizon_months: int = Field(default=DEFAULT_ASSUMPTIONS.horizon_months, ge=1, le=120)

    def to_domain(self) -> RetentionAssumptions:
        return RetentionAssumptions(self.offer_cost, self.success_rate, self.horizon_months)


class Factor(BaseModel):
    feature: str
    label: str
    value: str
    shap: float
    direction: Literal["up", "down"]
    text: str


class Prediction(BaseModel):
    customerID: str | None = None
    churn_probability: float
    risk_segment: str
    recommended_action: str
    revenue_at_risk: float
    expected_value: float
    contact: bool
    top_factors: list[Factor] = []


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=10_000)
    assumptions: Assumptions = Assumptions()


class BatchResponse(BaseModel):
    assumptions: Assumptions
    customers_scored: int
    customers_to_contact: int
    expected_campaign_value: float
    ranking: list[Prediction]


app = FastAPI(
    title="Customer Churn Retention API",
    version="1.0.0",
    description=(
        "Calibrated churn probability, risk segment, recommended action and the expected value "
        "of a retention offer for telecom customers."
    ),
)


def _row(customer: Customer) -> dict:
    data = customer.model_dump()
    if data["TotalCharges"] is None:
        data["TotalCharges"] = round(data["tenure"] * data["MonthlyCharges"], 2)
    return data


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict:
    meta = load_metadata()
    return {
        "model": meta["selected_model"],
        "trained_at": meta["trained_at"],
        "holdout": meta["final_model"]["holdout"],
        "optimal_threshold": meta["business"]["optimal_threshold"],
        "default_assumptions": meta["business"]["assumptions"],
        "input_columns": INPUT_COLUMNS,
    }


@app.post("/predict", response_model=Prediction)
def predict(
    customer: Customer,
    offer_cost: float = Query(DEFAULT_ASSUMPTIONS.offer_cost, ge=0),
    success_rate: float = Query(DEFAULT_ASSUMPTIONS.success_rate, ge=0, le=1),
    horizon_months: int = Query(DEFAULT_ASSUMPTIONS.horizon_months, ge=1, le=120),
) -> Prediction:
    """Score one customer and explain the score with its top SHAP factors.

    Retention assumptions are optional query parameters.
    """
    a = RetentionAssumptions(offer_cost, success_rate, horizon_months)
    try:
        result = score_one(_row(customer), a)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    return Prediction(**result)


@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest) -> BatchResponse:
    """Score many customers and rank them by the expected value of a retention offer."""
    a = request.assumptions.to_domain()
    frame = pd.DataFrame([_row(c) for c in request.customers])
    try:
        ranked = score_customers(frame, a)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    ranking = [
        Prediction(
            customerID=r.customerID,
            churn_probability=r.churn_probability,
            risk_segment=r.risk_segment,
            recommended_action=r.recommended_action,
            revenue_at_risk=r.revenue_at_risk,
            expected_value=r.expected_value,
            contact=bool(r.contact),
        )
        for r in ranked.itertuples(index=False)
    ]
    contact = ranked[ranked["contact"]]
    return BatchResponse(
        assumptions=request.assumptions,
        customers_scored=len(ranked),
        customers_to_contact=len(contact),
        expected_campaign_value=float(contact["expected_value"].sum()),
        ranking=ranking,
    )
