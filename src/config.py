"""Project-wide paths, constants and default business assumptions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SAMPLE_BATCH = ROOT / "data" / "sample" / "sample_batch.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "churn_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
HOLDOUT_PATH = MODELS_DIR / "holdout_predictions.csv"
OOF_PATH = MODELS_DIR / "train_oof_predictions.csv"
SHAP_BACKGROUND_PATH = MODELS_DIR / "shap_background.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

ID_COL = "customerID"
TARGET = "Churn"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "AddonServices"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
ADDON_SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
# Columns a raw input row must provide (AddonServices is derived inside the pipeline).
INPUT_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

FEATURE_LABELS = {
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Has partner",
    "Dependents": "Has dependents",
    "tenure": "Tenure",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Contract",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "AddonServices": "Add-on services",
}


@dataclass(frozen=True)
class RetentionAssumptions:
    """Business assumptions behind the expected value of a retention offer.

    A contacted customer costs ``offer_cost`` (incentive plus contact cost).
    If the customer would have churned, the offer keeps them with probability
    ``success_rate``, saving ``MonthlyCharges * horizon_months`` of revenue.
    """

    offer_cost: float = 50.0
    success_rate: float = 0.30
    horizon_months: int = 12

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_ASSUMPTIONS = RetentionAssumptions()

# Risk segments on the calibrated churn probability, with the playbook for each.
RISK_SEGMENTS = [
    {
        "name": "High",
        "min_probability": 0.50,
        "action": "Priority retention call with a contract-upgrade offer (12/24-month plan discount).",
    },
    {
        "name": "Medium",
        "min_probability": 0.25,
        "action": "Low-cost nudge: email or SMS with an auto-pay or bundle discount; monitor usage.",
    },
    {
        "name": "Low",
        "min_probability": 0.0,
        "action": "No retention spend. Keep standard engagement and satisfaction surveys.",
    },
]
