<div align="center">

# Customer Churn Retention

### Who will leave, what it costs, who is worth saving, and why

[![CI](https://github.com/marcoagalvao/customer-churn-retention/actions/workflows/ci.yml/badge.svg)](https://github.com/marcoagalvao/customer-churn-retention/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-257de0?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit app](https://img.shields.io/badge/Streamlit-Open%20the%20app-257de0?style=flat-square&logo=streamlit&logoColor=white)](https://customer-churn-retention-marcoagalvao.streamlit.app/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-157A5C?style=flat-square&logo=fastapi&logoColor=white)](#rest-api-fastapi)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-f47230?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-calibrated-f47230?style=flat-square)](https://xgboost.ai/)

**[Open the live app →](https://customer-churn-retention-marcoagalvao.streamlit.app/)** &nbsp;·&nbsp;
**[EDA notebook →](notebooks/01_eda.ipynb)** &nbsp;·&nbsp;
**[Model evaluation notebook →](notebooks/02_model_evaluation.ipynb)**

<br>

![Customer Retention Studio: single-customer scoring with SHAP explanation](docs/assets/01_score_customer.png)

</div>

---

## 30-second summary

| | |
| --- | --- |
| **Business problem** | A telecom operator loses **26.5%** of its customers, and they take **30.5%** of monthly revenue with them. A retention team has a limited budget: whom should it call, with what offer, and is it worth it? |
| **Data** | [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 19 raw features (contract, tenure, services, billing, demographics). |
| **Model** | One scikit-learn pipeline (feature building → `ColumnTransformer` → **XGBoost**) with sigmoid **calibration**, chosen over a baseline, logistic regression (class weights and SMOTE) and random forest with stratified 5-fold CV. |
| **Main metric (holdout)** | **ROC-AUC 0.847 · PR-AUC 0.665 · Brier 0.136** (calibration cut the Brier score from 0.162). |
| **Business impact** | Under explicit assumptions ($50 offer, 30% success, 12-month horizon), the **profit-optimal threshold of 0.16** yields an expected **$51,546** on 1,409 holdout customers: **+19% vs the default 0.5 threshold** ($43,278) and **+87% vs contacting everyone** ($27,524). Contacting the top 20% by risk captures **51% of churners** (lift 2.6x). |
| **Product** | Streamlit app (single and batch scoring ranked by **expected value of the retention offer**, live profit curve, model card), FastAPI service, 39 pytest tests, Ruff, GitHub Actions, Dockerfile. |

Every number in this README, in the app and in the model card is produced by `python -m src.train` and stored in [`models/model_metadata.json`](models/model_metadata.json). A test re-computes the headline metrics from the saved predictions.

---

## Architecture

```mermaid
flowchart LR
    A["Raw CSV<br/>IBM Telco, 7,043 customers"] --> B["Stratified split<br/>80% train / 20% holdout"]
    B --> C["Pipeline<br/>TelcoFeatureBuilder → ColumnTransformer<br/>(impute · scale · one-hot) → model"]
    C --> D["Stratified 5-fold CV<br/>baseline · LogReg · LogReg+SMOTE<br/>Random Forest · XGBoost"]
    D --> E["Best by CV PR-AUC<br/>+ sigmoid calibration"]
    E --> F["Out-of-fold profit curve<br/>→ optimal threshold"]
    E --> G["SHAP TreeExplainer<br/>grouped by original feature"]
    E & F & G --> H["models/<br/>churn_pipeline.joblib<br/>model_metadata.json"]
    H --> I["src/inference.py<br/>score · rank by EV · explain"]
    I --> J["Streamlit app"]
    I --> K["FastAPI<br/>/predict · /predict-batch"]
```

**Why it does not leak.** Cleaning, imputation, scaling, encoding and SMOTE all live *inside* the pipeline, so they are fitted on each training fold only. The holdout is touched once, after the model, the calibration and the threshold are fixed. The threshold is chosen on out-of-fold *training* predictions. The same fitted pipeline object is loaded by the app and the API, so production applies exactly the training preprocessing to raw rows (the old version re-implemented `get_dummies` in the app).

---

## Results

### Model comparison

Same stratified folds for every model; imbalance handled inside each pipeline (`class_weight`, `scale_pos_weight` or SMOTE). Holdout = 1,409 customers never used for any decision.

| Model | CV ROC-AUC | CV PR-AUC | CV Brier | Holdout ROC-AUC | Holdout PR-AUC | Holdout Brier |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (class prior) | 0.500 ± 0.000 | 0.265 ± 0.000 | 0.195 | 0.500 | 0.265 | 0.195 |
| Logistic Regression (class_weight) | 0.846 ± 0.012 | 0.660 ± 0.020 | 0.165 | 0.842 | 0.633 | 0.169 |
| Logistic Regression + SMOTE | 0.845 ± 0.013 | 0.659 ± 0.021 | 0.163 | 0.839 | 0.626 | 0.169 |
| Random Forest (class_weight) | 0.845 ± 0.010 | 0.655 ± 0.023 | 0.150 | 0.841 | 0.650 | 0.152 |
| XGBoost (scale_pos_weight) | 0.848 ± 0.011 | **0.668 ± 0.020** | 0.160 | 0.847 | 0.665 | 0.162 |
| **XGBoost + sigmoid calibration (final)** | **0.848 ± 0.011** | **0.668 ± 0.020** | **0.135** | **0.847** | **0.665** | **0.136** |

- The models are close (differences within about one standard deviation): most of the signal is in contract, tenure and services. **What you do with the probabilities matters more than the algorithm.**
- SMOTE adds nothing over class weighting here.
- Class weighting inflates probabilities; calibration fixes it without changing the ranking (ROC-AUC unchanged), which matters because the decision multiplies probabilities by money.

![Calibration](docs/assets/calibration.png)

### The retention decision: profit curve

**Assumptions** (in `src/config.py`, adjustable live in the app):

| Assumption | Default | |
| --- | --- | --- |
| Offer cost | $50 per contacted customer | paid for every customer contacted, churner or not |
| Offer success rate | 30% | share of would-be churners the offer keeps |
| Revenue horizon | 12 months | revenue saved = `MonthlyCharges × 12` |

Expected value of contacting a customer: `EV = p(churn) × 0.30 × MonthlyCharges × 12 − $50`.

| Policy (holdout, 1,409 customers) | Contacted | Precision | Recall | Expected profit |
| --- | :---: | :---: | :---: | :---: |
| Contact nobody | 0 | – | 0% | $0 |
| Contact everyone | 1,409 (100%) | 26.5% | 100% | $27,524 |
| Default threshold 0.50 | 331 (23.5%) | 65.3% | 57.8% | $43,278 |
| **Profit-optimal threshold 0.16** | **690 (49.0%)** | **46.5%** | **85.8%** | **$51,546** |

The threshold was picked on out-of-fold training predictions; the holdout's own optimum (0.12) would only add $818, so the choice generalises. That is about **$36.6 of expected profit per customer in the base**, against **$326,579** of 12-month revenue held by the 374 holdout churners. The curve is flat near the top, so the result is robust to the exact threshold, but it moves with the assumptions (the evaluation notebook has a sensitivity grid: the optimum ranges from 0.05 to 0.58).

![Profit curve](docs/assets/profit_curve.png)

### Cumulative gains and lift

> **Contacting the 20% highest-risk customers captures 51% of the customers who would leave** (lift 2.6x). The top 10% alone captures 29% (lift 2.9x).

![Gains and lift](docs/assets/gains_lift.png)

### Risk segments and playbook (holdout)

| Segment | Rule | Customers | Predicted | Observed churn | Share of all churners | Recommended action |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| **High** | p ≥ 0.50 | 23.5% | 64.2% | 65.3% | 57.8% | Priority retention call with a contract-upgrade offer |
| **Medium** | 0.25 ≤ p < 0.50 | 18.2% | 38.4% | 33.2% | 22.7% | Low-cost nudge: email/SMS with auto-pay or bundle discount |
| **Low** | p < 0.25 | 58.3% | 8.0% | 8.9% | 19.5% | No retention spend |

In the app and the API, the **contact decision** is per customer (`EV > 0`), so a high-risk customer on a cheap plan may not be worth the offer while a medium-risk, high-bill customer is.

### What drives churn (SHAP)

![Global SHAP](docs/assets/shap_global.png)

1. **Contract**: month-to-month raises risk the most (42.7% churn vs 2.8% on two-year contracts in the raw data).
2. **Tenure**: the first months are the most fragile (52.9% churn in months 0-6).
3. **Online security / tech support**: customers without them churn more.
4. **Internet service**: fiber optic raises risk, despite being the premium product.
5. **Monthly charges and payment method**: higher bills and electronic checks raise risk.

The app explains every individual score the same way, in plain language: *"Contract: Month-to-month (moderately raises churn risk)"*. SHAP values of one-hot columns are summed back to the original feature, and a test checks that they add up exactly to the model's log-odds.

---

## The app

| Tab | What it does |
| --- | --- |
| **Score a customer** | Calibrated probability, risk segment, recommended action, revenue at risk, expected value of the offer and a SHAP explanation. Three one-click profiles. |
| **Batch scoring** | Upload a CSV with the raw Telco columns; customers are ranked by the expected value of the retention action; download the ranked list. |
| **Retention economics** | Sliders for offer cost, success rate and horizon; the optimal threshold is re-optimised live on out-of-fold predictions and evaluated on the holdout; gains chart and segment playbook. |
| **Model card** | Intended use, data, validation, decision rule, limitations, model comparison, calibration and global SHAP, all read from `model_metadata.json`. |

| | |
| --- | --- |
| ![Batch scoring](docs/assets/02_batch_scoring.png) | ![Retention economics](docs/assets/03_retention_economics.png) |
| ![Model card](docs/assets/04_model_card.png) | |

---

## Repository structure

```text
customer-churn-retention/
├── .github/workflows/ci.yml     # Ruff + pytest, then retrain from scratch and test again
├── .streamlit/config.toml       # App theme
├── api/main.py                  # FastAPI: /health, /model-info, /predict, /predict-batch
├── app/
│   ├── streamlit_app.py         # Customer Retention Studio (4 tabs)
│   ├── charts.py                # Plotly figures
│   └── ui.py                    # CSS and HTML components
├── data/
│   ├── raw/                     # Original Kaggle CSV, unmodified
│   └── sample/sample_batch.csv  # 25 holdout customers for the batch demo
├── docs/assets/                 # Figures (from notebook 02) and app screenshots
├── models/
│   ├── churn_pipeline.joblib    # Calibrated end-to-end pipeline
│   ├── model_metadata.json      # Every reported metric, threshold, gains, segments, SHAP
│   ├── holdout_predictions.csv  # Holdout scores (business tab, tests)
│   ├── train_oof_predictions.csv# Out-of-fold scores used to choose the threshold
│   └── shap_background.csv
├── notebooks/
│   ├── 01_eda.ipynb             # Narrative EDA, executed
│   └── 02_model_evaluation.ipynb# Comparison, calibration, profit, lift, SHAP, limitations
├── scripts/capture_screenshots.py
├── src/
│   ├── config.py                # Paths, features, assumptions, segments
│   ├── data.py                  # Load, clean (TotalCharges), validate
│   ├── features.py              # TelcoFeatureBuilder + ColumnTransformer pipeline
│   ├── economics.py             # Expected value, profit curve, gains, segments
│   ├── explain.py               # SHAP grouped by original feature, plain-language text
│   ├── train.py                 # CV comparison, calibration, threshold, metadata export
│   └── inference.py             # Scoring, EV ranking, explanations
├── tests/                       # data, pipeline, economics, inference, API, app
├── Dockerfile
├── pyproject.toml               # Ruff + pytest config
├── requirements.txt             # Runtime (app + API)
└── requirements-dev.txt         # Training, notebooks, tests, lint
```

---

## How to run

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1   ·   Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
```

**App**

```bash
streamlit run app/streamlit_app.py
```

### REST API (FastAPI)

```bash
uvicorn api.main:app --reload     # docs at http://127.0.0.1:8000/docs
```

```bash
curl -X POST "http://127.0.0.1:8000/predict?offer_cost=50&success_rate=0.3&horizon_months=12" \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":1,"Partner":"No","Dependents":"No","tenure":4,
       "PhoneService":"Yes","MultipleLines":"Yes","InternetService":"Fiber optic",
       "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
       "StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month",
       "PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":95.0}'
```

Returns the calibrated probability, segment, recommended action, revenue at risk, expected value, contact decision and the top 5 SHAP factors. `POST /predict-batch` takes `{"customers": [...], "assumptions": {...}}` and returns the list ranked by expected value.

**Retrain, test, lint, Docker**

```bash
python -m src.train                 # ~1 min: writes models/ (deterministic, random_state=42)
pytest                              # 39 tests
ruff check . && ruff format --check .

docker build -t churn-retention .
docker run -p 8501:8501 churn-retention
```

---

## Limitations

- **Public, fictional data.** The IBM Telco dataset is a sample built by IBM for demos. The patterns are plausible, but it is not data from a real operator, and the results should not be read as industry benchmarks.
- **Single snapshot.** There are no dates, so there is no out-of-time validation and no "when will they leave" (survival) model.
- **The economics are assumptions.** Offer cost, success rate and horizon are illustrative. The success rate in particular should be measured with an A/B test before trusting the dollar figures; the app makes the dependency visible.
- **Risk, not uplift.** The model predicts who will churn, not who will change their mind because of the offer. Campaign data would allow an uplift model that targets the persuadable customers.
- `TotalCharges` in the app form is estimated as tenure × monthly charges.

## Data source and license

- **Dataset:** *Telco Customer Churn*, uploaded to Kaggle by BlastChar (<https://www.kaggle.com/datasets/blastchar/telco-customer-churn>), described there as IBM Sample Data Sets.
- **License as listed on Kaggle:** "Data files © Original Authors". The raw CSV is kept unmodified in `data/raw/` for reproducibility, with credit to IBM as the original author, for non-commercial, educational use.

---

<div align="center">

Built by **Marco Galvão** · [marcogalvao.com.br](https://marcogalvao.com.br) · Data Science portfolio project

</div>
