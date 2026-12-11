import pandas as pd
import pytest

from src.data import clean, load_raw


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return load_raw()


@pytest.fixture(scope="session")
def cleaned(raw) -> pd.DataFrame:
    return clean(raw)


@pytest.fixture()
def customer() -> dict:
    return {
        "customerID": "TEST-0001",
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
