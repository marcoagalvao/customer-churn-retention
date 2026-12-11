import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.config import CATEGORICAL_FEATURES, INPUT_COLUMNS, NUMERIC_FEATURES
from src.data import split_features_target
from src.features import TelcoFeatureBuilder, build_pipeline, original_feature


def test_feature_builder_cleans_raw_rows(raw):
    rows = raw[INPUT_COLUMNS].copy()
    out = TelcoFeatureBuilder().fit_transform(rows)
    assert list(out.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert out["TotalCharges"].dtype.kind == "f"
    assert out["TotalCharges"].isna().sum() == 0  # blanks with tenure 0 become 0
    assert set(out["SeniorCitizen"]) == {"Yes", "No"}
    assert out["AddonServices"].between(0, 6).all()


def test_addon_count():
    row = pd.DataFrame([dict.fromkeys(INPUT_COLUMNS, "No")])
    row["tenure"], row["MonthlyCharges"], row["TotalCharges"], row["SeniorCitizen"] = 1, 50, 50, 0
    row["OnlineSecurity"] = row["TechSupport"] = "Yes"
    assert TelcoFeatureBuilder().transform(row)["AddonServices"].iloc[0] == 2


def _split(cleaned):
    X, y = split_features_target(cleaned)
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)


def test_pipeline_fits_and_predicts_on_raw_columns(cleaned):
    X_tr, X_te, y_tr, _ = _split(cleaned)
    pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    assert proba.shape == (len(X_te),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_preprocessing_is_fitted_on_training_data_only(cleaned):
    X_tr, X_te, y_tr, _ = _split(cleaned)
    pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(X_tr, y_tr)
    scaler = pipe.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
    train_mean = TelcoFeatureBuilder().transform(X_tr)[NUMERIC_FEATURES].mean().to_numpy()
    np.testing.assert_allclose(scaler.mean_, train_mean)


def test_unseen_category_does_not_break_scoring(cleaned):
    X_tr, X_te, y_tr, _ = _split(cleaned)
    pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(X_tr, y_tr)
    odd = X_te.head(2).copy()
    odd["PaymentMethod"] = "Crypto"
    assert pipe.predict_proba(odd).shape == (2, 2)


def test_smote_lives_inside_an_imblearn_pipeline(cleaned):
    X_tr, X_te, y_tr, _ = _split(cleaned)
    pipe = build_pipeline(LogisticRegression(max_iter=2000), sampler=SMOTE(random_state=0))
    assert isinstance(pipe, ImbPipeline)
    pipe.fit(X_tr, y_tr)
    # Resampling only happens during fit; scoring returns one row per input row.
    assert pipe.predict_proba(X_te).shape[0] == len(X_te)


def test_original_feature_mapping():
    assert original_feature("cat__Contract_Two year") == "Contract"
    assert original_feature("cat__StreamingTV_Yes") == "StreamingTV"
    assert original_feature("num__tenure") == "tenure"
    assert original_feature("cat__PaymentMethod_Credit card (automatic)") == "PaymentMethod"
