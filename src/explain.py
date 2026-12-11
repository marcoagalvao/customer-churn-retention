"""SHAP explanations grouped back to the original (pre one-hot) features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from src.config import FEATURE_LABELS
from src.features import original_feature


def unwrap(model):
    """Return the fitted feature/preprocessing/estimator pipeline.

    The production model is a ``CalibratedClassifierCV`` (``ensemble=False``) around
    the pipeline: a single pipeline fitted on all training data plus a monotonic
    sigmoid calibrator. SHAP explains that pipeline's risk score; calibration only
    rescales it and never changes the ranking or the sign of a contribution.
    """
    if hasattr(model, "calibrated_classifiers_"):
        return model.calibrated_classifiers_[0].estimator
    return model


def transform(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Apply the pipeline's feature and preprocessing steps (no resampling)."""
    Xf = pipeline.named_steps["features"].transform(X)
    prep = pipeline.named_steps["prep"]
    return pd.DataFrame(prep.transform(Xf), columns=prep.get_feature_names_out(), index=X.index)


class ChurnExplainer:
    """Per-feature SHAP contributions to the churn risk score (log-odds for XGBoost/LR)."""

    def __init__(self, model, background: pd.DataFrame):
        self.pipeline = unwrap(model)
        estimator = self.pipeline.named_steps["model"]
        name = type(estimator).__name__
        if name in {"XGBClassifier", "RandomForestClassifier", "LGBMClassifier"}:
            self._explainer = shap.TreeExplainer(estimator)
        elif hasattr(estimator, "coef_"):
            self._explainer = shap.LinearExplainer(estimator, transform(self.pipeline, background))
        else:
            raise TypeError(f"No SHAP explainer configured for {name}")
        self.estimator_name = name

    def explain(self, X: pd.DataFrame) -> tuple[pd.DataFrame, float, pd.DataFrame]:
        """Return (grouped SHAP values, base value, engineered feature values)."""
        Xt = transform(self.pipeline, X)
        explanation = self._explainer(Xt)
        values = np.asarray(explanation.values)
        base = np.asarray(explanation.base_values)
        if values.ndim == 3:  # (n, features, classes): keep the churn class
            values, base = values[:, :, 1], base[:, 1] if base.ndim == 2 else base
        raw = pd.DataFrame(values, columns=Xt.columns, index=X.index)
        grouped = raw.T.groupby(original_feature).sum().T
        features = self.pipeline.named_steps["features"].transform(X)
        return grouped, float(np.ravel(base)[0]), features


def format_value(feature: str, value) -> str:
    """Human-readable feature value."""
    if feature == "tenure":
        return f"{int(value)} month" + ("" if int(value) == 1 else "s")
    if feature in {"MonthlyCharges", "TotalCharges"}:
        return f"${float(value):,.2f}"
    if feature == "AddonServices":
        return f"{int(value)} of 6"
    return str(value)


def describe_contributions(
    shap_row: pd.Series, feature_row: pd.Series, top_k: int = 5
) -> list[dict]:
    """Turn one customer's SHAP values into plain-language statements."""
    total = float(shap_row.abs().sum()) or 1.0
    ordered = shap_row.reindex(shap_row.abs().sort_values(ascending=False).index)
    items = []
    for feature, value in ordered.head(top_k).items():
        share = abs(value) / total
        strength = "strongly" if share >= 0.20 else "moderately" if share >= 0.10 else "slightly"
        direction = "raises" if value > 0 else "lowers"
        label = FEATURE_LABELS.get(feature, feature)
        shown = format_value(feature, feature_row[feature])
        items.append(
            {
                "feature": feature,
                "label": label,
                "value": shown,
                "shap": float(value),
                "share": share,
                "direction": "up" if value > 0 else "down",
                "text": f"{label}: {shown} ({strength} {direction} churn risk)",
            }
        )
    return items
