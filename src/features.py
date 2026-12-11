"""Feature engineering and the leak-free preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ADDON_SERVICES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


class TelcoFeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless cleaning and feature engineering applied to raw rows.

    Living inside the pipeline means the app, the API and training all apply the
    same transformation to the same raw columns.
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401 - sklearn API
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["TotalCharges"] = pd.to_numeric(
            out["TotalCharges"].astype(str).str.strip().replace("", None), errors="coerce"
        )
        out.loc[out["TotalCharges"].isna() & (out["tenure"] == 0), "TotalCharges"] = 0.0
        for col in ("tenure", "MonthlyCharges"):
            out[col] = pd.to_numeric(out[col], errors="coerce")
        out["SeniorCitizen"] = (
            out["SeniorCitizen"]
            .map({1: "Yes", 0: "No", "1": "Yes", "0": "No"})
            .fillna(out["SeniorCitizen"])
        ).astype(str)
        out["AddonServices"] = (out[ADDON_SERVICES] == "Yes").sum(axis=1).astype(float)
        return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(NUMERIC_FEATURES + CATEGORICAL_FEATURES, dtype=object)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Impute, scale and one-hot encode. Fitted only on training folds."""
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=True,
    )


def build_pipeline(estimator, sampler=None, scale_numeric: bool = True):
    """Assemble features + preprocessing (+ optional resampler) + estimator.

    When a sampler such as SMOTE is given, an imbalanced-learn pipeline is used so
    resampling happens only on the training folds, never on validation data.
    """
    steps = [
        ("features", TelcoFeatureBuilder()),
        ("prep", build_preprocessor(scale_numeric=scale_numeric)),
    ]
    if sampler is not None:
        from imblearn.pipeline import Pipeline as ImbPipeline

        return ImbPipeline([*steps, ("sampler", sampler), ("model", estimator)])
    return Pipeline([*steps, ("model", estimator)])


def original_feature(transformed_name: str) -> str:
    """Map a transformed column such as ``cat__Contract_Two year`` back to ``Contract``."""
    name = transformed_name.split("__", 1)[-1]
    for feature in sorted(NUMERIC_FEATURES + CATEGORICAL_FEATURES, key=len, reverse=True):
        if name == feature or name.startswith(feature + "_"):
            return feature
    return name
