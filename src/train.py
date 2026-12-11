"""Train, compare, calibrate and export the churn model plus all report metadata.

Run from the repository root:

    python -m src.train

Outputs (in ``models/``):
    churn_pipeline.joblib        calibrated end-to-end pipeline (raw rows in, probability out)
    model_metadata.json          every metric shown in the README, the app and the model card
    holdout_predictions.csv      holdout probabilities for the business tab
    train_oof_predictions.csv    out-of-fold training probabilities used to pick the threshold
    shap_background.csv          raw training rows used as SHAP background
"""

from __future__ import annotations

import json
import platform
import time
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    DATA_RAW,
    DEFAULT_ASSUMPTIONS,
    FEATURE_LABELS,
    HOLDOUT_PATH,
    ID_COL,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    OOF_PATH,
    RANDOM_STATE,
    RISK_SEGMENTS,
    SAMPLE_BATCH,
    SHAP_BACKGROUND_PATH,
    TARGET,
    TEST_SIZE,
)
from src.data import clean, load_raw, split_features_target
from src.economics import gains_table, optimal_threshold, profit_curve, risk_segment
from src.explain import ChurnExplainer
from src.features import build_pipeline

SELECTION_METRIC = "pr_auc"


def candidate_models(y_train: pd.Series) -> dict:
    """Models compared under identical CV folds. Imbalance is handled inside each pipeline."""
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    return {
        "Baseline (class prior)": build_pipeline(DummyClassifier(strategy="prior")),
        "Logistic Regression (class_weight)": build_pipeline(
            LogisticRegression(class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE)
        ),
        "Logistic Regression + SMOTE": build_pipeline(
            LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
            sampler=SMOTE(random_state=RANDOM_STATE),
        ),
        "Random Forest (class_weight)": build_pipeline(
            RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            scale_numeric=False,
        ),
        "XGBoost (scale_pos_weight)": build_pipeline(
            XGBClassifier(
                n_estimators=400,
                learning_rate=0.03,
                max_depth=3,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                n_jobs=4,
                random_state=RANDOM_STATE,
            ),
            scale_numeric=False,
        ),
    }


def score(y_true, proba) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6))),
    }


def cross_validate(model, X, y, cv) -> tuple[dict, np.ndarray]:
    """Fold-wise metrics (mean and std) plus out-of-fold probabilities."""
    oof = np.zeros(len(y))
    folds = []
    for train_idx, valid_idx in cv.split(X, y):
        fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = fitted.predict_proba(X.iloc[valid_idx])[:, 1]
        oof[valid_idx] = proba
        folds.append(score(y.iloc[valid_idx], proba))
    summary = {}
    for key in folds[0]:
        values = [f[key] for f in folds]
        summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return summary, oof


def classification_at(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "flagged_share": float(pred.mean()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def calibration_table(y_true, proba, n_bins: int = 10) -> dict:
    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=n_bins, strategy="quantile")
    return {"mean_predicted": mean_pred.tolist(), "observed_rate": frac_pos.tolist()}


def feature_schema(df: pd.DataFrame) -> dict:
    schema = {"categorical": {}, "numeric": {}}
    for col in CATEGORICAL_FEATURES:
        values = df[col].map({1: "Yes", 0: "No"}) if col == "SeniorCitizen" else df[col]
        schema["categorical"][col] = sorted(values.astype(str).unique().tolist())
    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        schema["numeric"][col] = {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
        }
    return schema


def main() -> None:
    started = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw(DATA_RAW)
    blank_total = int((raw["TotalCharges"].astype(str).str.strip() == "").sum())
    blank_total_tenure0 = int(
        ((raw["TotalCharges"].astype(str).str.strip() == "") & (raw["tenure"] == 0)).sum()
    )
    df = clean(raw)
    X_all, y_all = split_features_target(df)
    ids = df[ID_COL]

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X_all, y_all, ids, test_size=TEST_SIZE, stratify=y_all, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    print(f"Train {len(X_train)} | holdout {len(X_test)} | churn rate {y_all.mean():.3f}")

    # 1. Model comparison: stratified CV on the training set, then holdout.
    candidates = candidate_models(y_train)
    comparison = {}
    for name, model in candidates.items():
        t0 = time.time()
        cv_summary, _ = cross_validate(model, X_train, y_train, cv)
        fitted = clone(model).fit(X_train, y_train)
        holdout = score(y_test, fitted.predict_proba(X_test)[:, 1])
        comparison[name] = {"cv": cv_summary, "holdout": holdout}
        print(
            f"{name:<38} CV ROC-AUC {cv_summary['roc_auc']['mean']:.4f} "
            f"PR-AUC {cv_summary['pr_auc']['mean']:.4f} Brier {cv_summary['brier']['mean']:.4f} "
            f"({time.time() - t0:.1f}s)"
        )

    eligible = {k: v for k, v in comparison.items() if not k.startswith("Baseline")}
    best_name = max(eligible, key=lambda k: eligible[k]["cv"][SELECTION_METRIC]["mean"])
    print(f"Selected by CV {SELECTION_METRIC}: {best_name}")

    # 2. Calibration. Class weighting inflates probabilities; the profit decision
    #    needs probabilities that mean what they say, so wrap the pipeline in a
    #    sigmoid calibrator fitted with internal CV (ensemble=False -> one pipeline).
    calibrated = CalibratedClassifierCV(
        candidates[best_name],
        method="sigmoid",
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        ensemble=False,
    )
    cal_cv, oof_cal = cross_validate(calibrated, X_train, y_train, cv)
    print(
        f"Calibrated CV Brier {cal_cv['brier']['mean']:.4f} "
        f"(uncalibrated {comparison[best_name]['cv']['brier']['mean']:.4f})"
    )

    final_model = clone(calibrated).fit(X_train, y_train)
    uncal_holdout_proba = (
        clone(candidates[best_name]).fit(X_train, y_train).predict_proba(X_test)[:, 1]
    )
    proba_test = final_model.predict_proba(X_test)[:, 1]
    final_holdout = score(y_test, proba_test)
    print(f"Holdout calibrated: {final_holdout}")

    # 3. Business decision: pick the profit-maximising threshold on out-of-fold
    #    training predictions, then report it on the untouched holdout.
    a = DEFAULT_ASSUMPTIONS
    train_curve = profit_curve(y_train, oof_cal, X_train["MonthlyCharges"], a)
    chosen = optimal_threshold(train_curve)
    t_star = chosen["threshold"]
    test_curve = profit_curve(y_test, proba_test, X_test["MonthlyCharges"], a)

    def at(t):
        row = test_curve.loc[np.isclose(test_curve["threshold"], t)].iloc[0]
        return {k: (float(v) if k != "contacted" else int(v)) for k, v in row.items()}

    holdout_best = optimal_threshold(test_curve)
    business = {
        "assumptions": a.to_dict(),
        "threshold_selection": "max expected profit on out-of-fold training predictions",
        "optimal_threshold": t_star,
        "train_oof_at_optimal": chosen,
        "holdout_at_optimal": at(t_star),
        "holdout_at_0_5": at(0.5),
        "holdout_contact_all": at(0.0),
        "holdout_oracle_optimum": holdout_best,
        "holdout_customers": int(len(y_test)),
        "holdout_churners": int(y_test.sum()),
        "holdout_revenue_at_risk": float(
            (X_test["MonthlyCharges"][y_test == 1] * a.horizon_months).sum()
        ),
    }
    print(
        f"Optimal threshold {t_star:.2f}: holdout profit ${business['holdout_at_optimal']['profit']:,.0f} "
        f"vs 0.5 ${business['holdout_at_0_5']['profit']:,.0f} "
        f"vs contact-all ${business['holdout_contact_all']['profit']:,.0f}"
    )

    gains = gains_table(y_test, proba_test, n_bins=10)
    segments = []
    seg_names = np.array([risk_segment(p)["name"] for p in proba_test])
    for seg in RISK_SEGMENTS:
        mask = seg_names == seg["name"]
        segments.append(
            {
                "name": seg["name"],
                "min_probability": seg["min_probability"],
                "action": seg["action"],
                "customers": int(mask.sum()),
                "share": float(mask.mean()),
                "observed_churn_rate": float(y_test[mask].mean()) if mask.any() else None,
                "mean_predicted": float(proba_test[mask].mean()) if mask.any() else None,
                "churners_share": float(y_test[mask].sum() / y_test.sum()),
            }
        )

    # 4. Explainability: global SHAP on the holdout.
    background = X_train.sample(200, random_state=RANDOM_STATE)
    explainer = ChurnExplainer(final_model, background)
    shap_test, base_value, feats_test = explainer.explain(X_test)
    mean_abs = shap_test.abs().mean().sort_values(ascending=False)
    shap_global = []
    for feature, importance in mean_abs.items():
        # Direction: the feature value whose customers get the highest mean SHAP.
        values = feats_test[feature]
        if feature in CATEGORICAL_FEATURES:
            by_level = shap_test[feature].groupby(values.astype(str)).mean().sort_values()
            riskiest = f"{by_level.index[-1]}"
            safest = f"{by_level.index[0]}"
        else:
            corr = np.corrcoef(values.astype(float), shap_test[feature])[0, 1]
            riskiest = "higher values" if corr > 0 else "lower values"
            safest = "lower values" if corr > 0 else "higher values"
        shap_global.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS.get(feature, feature),
                "mean_abs_shap": float(importance),
                "raises_risk": riskiest,
                "lowers_risk": safest,
            }
        )

    # 5. Persist artifacts.
    joblib.dump(final_model, MODEL_PATH, compress=3)
    SAMPLE_BATCH.parent.mkdir(parents=True, exist_ok=True)
    raw.set_index(ID_COL).loc[id_test.sample(25, random_state=RANDOM_STATE)].drop(
        columns=[TARGET]
    ).reset_index().to_csv(SAMPLE_BATCH, index=False)
    background.to_csv(SHAP_BACKGROUND_PATH, index=False)
    pd.DataFrame(
        {
            ID_COL: id_test.values,
            "churn": y_test.values,
            "churn_probability": proba_test,
            "uncalibrated_probability": uncal_holdout_proba,
            "MonthlyCharges": X_test["MonthlyCharges"].values,
        }
    ).to_csv(HOLDOUT_PATH, index=False)
    pd.DataFrame(
        {
            ID_COL: id_train.values,
            "churn": y_train.values,
            "churn_probability": oof_cal,
            "MonthlyCharges": X_train["MonthlyCharges"].values,
        }
    ).to_csv(OOF_PATH, index=False)

    metadata = {
        "project": "Customer Churn Retention",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "training_seconds": round(time.time() - started, 1),
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "data": {
            "source": "IBM Telco Customer Churn (Kaggle: blastchar/telco-customer-churn)",
            "rows": int(len(df)),
            "columns": int(raw.shape[1]),
            "churn_rate": float(y_all.mean()),
            "blank_total_charges": blank_total,
            "blank_total_charges_with_tenure_0": blank_total_tenure0,
        },
        "split": {
            "strategy": f"stratified {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} train/holdout",
            "cv": f"StratifiedKFold(n_splits={CV_FOLDS}, shuffle=True) on train only",
            "random_state": RANDOM_STATE,
            "train_rows": int(len(X_train)),
            "holdout_rows": int(len(X_test)),
            "train_churn_rate": float(y_train.mean()),
            "holdout_churn_rate": float(y_test.mean()),
        },
        "selection_metric": SELECTION_METRIC,
        "model_comparison": comparison,
        "selected_model": best_name,
        "calibration": {
            "method": "sigmoid (Platt) via CalibratedClassifierCV, cv=5, ensemble=False",
            "cv_brier_uncalibrated": comparison[best_name]["cv"]["brier"]["mean"],
            "cv_brier_calibrated": cal_cv["brier"]["mean"],
            "holdout_brier_uncalibrated": comparison[best_name]["holdout"]["brier"],
            "holdout_brier_calibrated": final_holdout["brier"],
            "curve_uncalibrated": calibration_table(y_test, uncal_holdout_proba),
            "curve_calibrated": calibration_table(y_test, proba_test),
        },
        "final_model": {
            "cv": cal_cv,
            "holdout": final_holdout,
            "holdout_at_optimal_threshold": classification_at(y_test, proba_test, t_star),
            "holdout_at_0_5": classification_at(y_test, proba_test, 0.5),
        },
        "business": business,
        "gains": gains.to_dict(orient="records"),
        "risk_segments": segments,
        "shap": {
            "explainer": explainer.estimator_name,
            "base_value": base_value,
            "global": shap_global,
        },
        "feature_schema": feature_schema(df),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {MODEL_PATH.name} and {METADATA_PATH.name} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
