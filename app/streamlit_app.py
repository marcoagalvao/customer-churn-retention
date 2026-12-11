"""Customer Retention Studio: churn risk, profit-optimal targeting and SHAP explanations.

Run from the repository root:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import charts, ui  # noqa: E402
from src.config import (  # noqa: E402
    ADDON_SERVICES,
    DEFAULT_ASSUMPTIONS,
    FEATURE_LABELS,
    HOLDOUT_PATH,
    ID_COL,
    INPUT_COLUMNS,
    OOF_PATH,
    SAMPLE_BATCH,
    RetentionAssumptions,
)
from src.economics import gains_table, optimal_threshold, profit_curve  # noqa: E402
from src.inference import (  # noqa: E402
    explain_customer,
    load_metadata,
    score_customers,
)

st.set_page_config(page_title="Customer Retention Studio", page_icon="📉", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

META = load_metadata()

ADDON_LABELS = {
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
}

PRESETS = {
    "New fiber customer · e-check": {
        "gender": "Female", "senior": True, "partner": False, "dependents": False, "tenure": 4,
        "monthly": 95.0, "phone": True, "multiple_lines": True, "internet": "Fiber optic",
        "addons": [], "contract": "Month-to-month", "paperless": True,
        "payment": "Electronic check",
    },
    "Mid-tenure DSL family": {
        "gender": "Male", "senior": False, "partner": True, "dependents": True, "tenure": 12,
        "monthly": 70.0, "phone": True, "multiple_lines": False, "internet": "DSL",
        "addons": ["OnlineSecurity", "TechSupport"], "contract": "Month-to-month",
        "paperless": True, "payment": "Electronic check",
    },
    "Loyal two-year customer": {
        "gender": "Female", "senior": False, "partner": True, "dependents": False, "tenure": 60,
        "monthly": 85.0, "phone": True, "multiple_lines": True, "internet": "Fiber optic",
        "addons": ["OnlineSecurity", "OnlineBackup", "TechSupport", "StreamingTV"],
        "contract": "Two year", "paperless": False, "payment": "Credit card (automatic)",
    },
}  # fmt: skip


def apply_preset(name: str) -> None:
    for key, value in PRESETS[name].items():
        st.session_state[f"f_{key}"] = value


if "f_tenure" not in st.session_state:
    apply_preset("Mid-tenure DSL family")


@st.cache_data
def load_predictions(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Retention assumptions")
    st.caption(
        "Used by every tab: expected value per customer, batch ranking and the profit curve."
    )
    offer_cost = st.slider(
        "Offer cost per contacted customer ($)", 5, 200, int(DEFAULT_ASSUMPTIONS.offer_cost), 5,
        help="Incentive plus contact cost. Paid for every customer contacted, churner or not.",
    )  # fmt: skip
    success_rate = st.slider(
        "Offer success rate (%)", 5, 80, int(DEFAULT_ASSUMPTIONS.success_rate * 100), 5,
        help="Share of customers who would have churned and stay because of the offer.",
    ) / 100  # fmt: skip
    horizon = st.slider(
        "Revenue horizon (months)", 3, 36, DEFAULT_ASSUMPTIONS.horizon_months, 1,
        help="Revenue saved by keeping a churner = MonthlyCharges × horizon.",
    )  # fmt: skip
    assumptions = RetentionAssumptions(offer_cost, success_rate, horizon)
    st.caption(
        f"Defaults: ${DEFAULT_ASSUMPTIONS.offer_cost:.0f} offer, "
        f"{DEFAULT_ASSUMPTIONS.success_rate:.0%} success, {DEFAULT_ASSUMPTIONS.horizon_months} months. "
        "Illustrative values, not measured ones."
    )
    st.divider()
    st.markdown(
        "[GitHub repository](https://github.com/marcoagalvao/customer-churn-retention) · "
        "Built by [Marco Galvão](https://marcogalvao.com.br)"
    )

# ---------------------------------------------------------------- header
fm = META["final_model"]["holdout"]
biz = META["business"]
st.markdown(
    '<div class="eyebrow">Customer retention · IBM Telco churn data</div>', unsafe_allow_html=True
)
st.title("Customer Retention Studio")
st.markdown(
    '<div class="lede">Who is about to leave, how much revenue is at stake, who is worth an offer and '
    "why each customer is at risk. A calibrated XGBoost pipeline turns customer data into a "
    "profit-ranked retention list.</div>",
    unsafe_allow_html=True,
)
st.markdown(
    ui.pills(
        [
            f"Holdout ROC-AUC {fm['roc_auc']:.3f}",
            f"PR-AUC {fm['pr_auc']:.3f}",
            f"Brier {fm['brier']:.3f}",
            f"Profit-optimal threshold {biz['optimal_threshold']:.2f}",
            f"Trained on {META['split']['train_rows']:,} customers",
        ]
    ),
    unsafe_allow_html=True,
)

tab_one, tab_batch, tab_biz, tab_card = st.tabs(
    ["Score a customer", "Batch scoring", "Retention economics", "Model card"]
)

# ---------------------------------------------------------------- tab 1: single customer
with tab_one:
    st.caption("Start from a profile or edit any field. Results update instantly.")
    preset_cols = st.columns(len(PRESETS))
    for col, name in zip(preset_cols, PRESETS, strict=True):
        col.button(name, on_click=apply_preset, args=(name,), width="stretch")

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("##### Account")
            c1, c2 = st.columns(2)
            tenure = c1.slider("Tenure (months)", 0, 72, key="f_tenure")
            monthly = c2.number_input("Monthly charges ($)", 18.0, 120.0, step=1.0, key="f_monthly")
            contract = c1.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"], key="f_contract"
            )
            payment = c2.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                key="f_payment",
            )
            paperless = st.checkbox("Paperless billing", key="f_paperless")
            total = round(tenure * monthly, 2)
            st.caption(f"Total charges estimated as tenure × monthly charges = ${total:,.2f}")

            st.markdown("##### Services")
            c1, c2 = st.columns(2)
            phone = c1.toggle("Phone service", key="f_phone")
            multiple_lines = c2.toggle("Multiple lines", key="f_multiple_lines", disabled=not phone)
            internet = st.selectbox(
                "Internet service", ["Fiber optic", "DSL", "No"], key="f_internet"
            )
            addons = st.multiselect(
                "Add-on services",
                ADDON_SERVICES,
                format_func=ADDON_LABELS.get,
                key="f_addons",
                disabled=internet == "No",
            )

            st.markdown("##### Customer")
            c1, c2, c3, c4 = st.columns([1.25, 0.9, 0.95, 1.35], vertical_alignment="bottom")
            gender = c1.selectbox("Gender", ["Female", "Male"], key="f_gender")
            senior = c2.checkbox("Senior", key="f_senior")
            partner = c3.checkbox("Partner", key="f_partner")
            dependents = c4.checkbox("Dependents", key="f_dependents")

    no_internet = internet == "No"
    customer = {
        "gender": gender,
        "SeniorCitizen": int(senior),
        "Partner": "Yes" if partner else "No",
        "Dependents": "Yes" if dependents else "No",
        "tenure": tenure,
        "PhoneService": "Yes" if phone else "No",
        "MultipleLines": ("Yes" if multiple_lines else "No") if phone else "No phone service",
        "InternetService": internet,
        **{
            s: "No internet service" if no_internet else ("Yes" if s in addons else "No")
            for s in ADDON_SERVICES
        },
        "Contract": contract,
        "PaperlessBilling": "Yes" if paperless else "No",
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly),
        "TotalCharges": total,
    }
    row = pd.DataFrame([customer])[INPUT_COLUMNS]
    scored = score_customers(row, assumptions).iloc[0]
    explanation = explain_customer(row, top_k=5)
    p = float(scored["churn_probability"])

    with right:
        k1, k2 = st.columns(2)
        k1.markdown(
            ui.kpi("Churn probability", f"{p:.0%}", f"base rate {META['data']['churn_rate']:.1%}"),
            unsafe_allow_html=True,
        )
        ev = float(scored["expected_value"])
        k2.markdown(
            ui.kpi(
                "Expected value of an offer",
                money(ev),
                f"revenue at risk {money(scored['revenue_at_risk'])} over {horizon} months",
            ),
            unsafe_allow_html=True,
        )
        decision = (
            "Contact: the offer is expected to pay for itself."
            if scored["contact"]
            else "Do not spend on an offer: the expected saving is below its cost."
        )
        st.markdown(
            f"{ui.badge(scored['risk_segment'])}&nbsp; <b>{decision}</b>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="action" style="margin-top:0.6rem"><b>Recommended action.</b> '
            f"{scored['recommended_action']}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("##### Why this customer is at risk")
        st.markdown(ui.factor_list(explanation["contributions"]), unsafe_allow_html=True)
        st.plotly_chart(
            charts.shap_bar(explanation["all_contributions"], top_k=8, labels=FEATURE_LABELS),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.markdown(
            '<div class="note">SHAP values explain the model\'s risk score (log-odds) for this '
            "customer relative to the average customer. Orange bars push risk up, blue bars pull it "
            "down. The probability shown is calibrated.</div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------- tab 2: batch
with tab_batch:
    st.markdown(
        "Upload a CSV with the original Telco columns (`customerID` optional). Customers are ranked by "
        "the **expected value of a retention offer**: `p(churn) × success rate × monthly charges × "
        "horizon − offer cost`."
    )
    c1, c2 = st.columns([2, 1])
    uploaded = c1.file_uploader("Customer CSV", type="csv")
    use_sample = c2.toggle("Use the sample file (25 holdout customers)", value=uploaded is None)
    c2.download_button(
        "Download sample / template",
        SAMPLE_BATCH.read_bytes(),
        file_name="sample_batch.csv",
        mime="text/csv",
    )

    batch = None
    if uploaded is not None and not use_sample:
        batch = pd.read_csv(uploaded)
    elif use_sample:
        batch = pd.read_csv(SAMPLE_BATCH)

    if batch is not None:
        try:
            ranked = score_customers(batch, assumptions)
        except ValueError as err:
            st.error(f"Could not score this file. {err}")
            ranked = None
        if ranked is not None:
            to_contact = ranked[ranked["contact"]]
            k = st.columns(4)
            k[0].markdown(ui.kpi("Customers scored", f"{len(ranked):,}"), unsafe_allow_html=True)
            k[1].markdown(
                ui.kpi(
                    "Worth contacting",
                    f"{len(to_contact):,}",
                    f"{len(to_contact) / len(ranked):.0%} of the file",
                ),
                unsafe_allow_html=True,
            )
            k[2].markdown(
                ui.kpi(
                    "Expected campaign value",
                    money(to_contact["expected_value"].sum()),
                    "contacting only EV > 0",
                ),
                unsafe_allow_html=True,
            )
            expected_loss = (ranked["churn_probability"] * ranked["revenue_at_risk"]).sum()
            k[3].markdown(
                ui.kpi(
                    "Expected revenue at risk",
                    money(expected_loss),
                    f"Σ p(churn) × monthly × {horizon} months",
                ),
                unsafe_allow_html=True,
            )

            c1, c2 = st.columns(2)
            c1.plotly_chart(
                charts.segment_bars(ranked), width="stretch", config={"displayModeBar": False}
            )
            c2.plotly_chart(
                charts.probability_histogram(ranked, biz["optimal_threshold"]),
                width="stretch",
                config={"displayModeBar": False},
            )

            cols = [
                c
                for c in [
                    "priority_rank",
                    ID_COL,
                    "churn_probability",
                    "risk_segment",
                    "expected_value",
                    "revenue_at_risk",
                    "contact",
                    "recommended_action",
                    "Contract",
                    "tenure",
                    "MonthlyCharges",
                ]
                if c in ranked.columns
            ]
            st.markdown("##### Retention list, ranked by expected value")
            st.dataframe(
                ranked[cols],
                hide_index=True,
                width="stretch",
                column_config={
                    "priority_rank": st.column_config.NumberColumn("Rank", width="small"),
                    "churn_probability": st.column_config.ProgressColumn(
                        "Churn probability", format="percent", min_value=0, max_value=1
                    ),
                    "risk_segment": "Segment",
                    "expected_value": st.column_config.NumberColumn(
                        "Expected value", format="$%.0f"
                    ),
                    "revenue_at_risk": st.column_config.NumberColumn(
                        "Revenue at risk", format="$%.0f"
                    ),
                    "contact": "Contact?",
                    "recommended_action": st.column_config.TextColumn(
                        "Recommended action", width="large"
                    ),
                    "MonthlyCharges": st.column_config.NumberColumn("Monthly", format="$%.2f"),
                },
            )
            st.download_button(
                "Download ranked list (CSV)",
                ranked.to_csv(index=False).encode("utf-8"),
                file_name="retention_ranking.csv",
                mime="text/csv",
                type="primary",
            )

# ---------------------------------------------------------------- tab 3: economics
with tab_biz:
    holdout = load_predictions(str(HOLDOUT_PATH))
    oof = load_predictions(str(OOF_PATH))
    train_curve = profit_curve(
        oof["churn"], oof["churn_probability"], oof["MonthlyCharges"], assumptions
    )
    t_star = optimal_threshold(train_curve)["threshold"]
    curve = profit_curve(
        holdout["churn"], holdout["churn_probability"], holdout["MonthlyCharges"], assumptions
    )

    def at(t: float) -> pd.Series:
        return curve.loc[np.isclose(curve["threshold"], t)].iloc[0]

    best, half, everyone = at(t_star), at(0.5), at(0.0)
    st.markdown(
        f"Expected profit of a retention campaign on the **{len(holdout):,} holdout customers** the "
        "model never saw. The threshold is optimised on out-of-fold *training* predictions and then "
        "applied to the holdout, exactly as it would be in production. Move the sliders in the sidebar "
        "to change the assumptions."
    )
    k = st.columns(4)
    k[0].markdown(
        ui.kpi(
            "Profit-optimal threshold",
            f"{t_star:.2f}",
            f"contact {best['contacted_share']:.0%} of customers",
        ),
        unsafe_allow_html=True,
    )
    k[1].markdown(
        ui.kpi(
            "Expected profit at optimum",
            money(best["profit"]),
            f"recall {best['recall']:.0%} · precision {best['precision']:.0%}",
        ),
        unsafe_allow_html=True,
    )
    uplift = best["profit"] - half["profit"]
    k[2].markdown(
        ui.kpi("Versus threshold 0.50", money(half["profit"]), f"optimum adds {money(uplift)}"),
        unsafe_allow_html=True,
    )
    k[3].markdown(
        ui.kpi(
            "Versus contacting everyone",
            money(everyone["profit"]),
            f"optimum adds {money(best['profit'] - everyone['profit'])}",
        ),
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        charts.profit_curve(curve, t_star), width="stretch", config={"displayModeBar": False}
    )

    gains = gains_table(holdout["churn"], holdout["churn_probability"], n_bins=10)
    g20 = gains.iloc[1]
    c1, c2 = st.columns([1.3, 1])
    c1.plotly_chart(charts.gains_chart(gains), width="stretch", config={"displayModeBar": False})
    with c2:
        st.markdown("##### Capacity view")
        st.markdown(
            f"Contacting the **{g20['population_share']:.0%} highest-risk customers captures "
            f"{g20['cumulative_gain']:.0%} of the customers who would leave**, "
            f"{g20['lift']:.1f}x better than random targeting."
        )
        st.markdown("##### Risk segments (holdout)")
        seg = pd.DataFrame(META["risk_segments"])
        st.dataframe(
            seg[["name", "min_probability", "share", "observed_churn_rate", "action"]],
            hide_index=True,
            width="stretch",
            column_config={
                "name": "Segment",
                "min_probability": st.column_config.NumberColumn("p ≥", format="%.2f"),
                "share": st.column_config.NumberColumn("Customers", format="percent"),
                "observed_churn_rate": st.column_config.NumberColumn(
                    "Churn rate", format="percent"
                ),
                "action": st.column_config.TextColumn("Playbook", width="large"),
            },
        )

# ---------------------------------------------------------------- tab 4: model card
with tab_card:
    data, split, cal = META["data"], META["split"], META["calibration"]
    st.markdown("#### Model card")
    st.caption(
        f"Every number on this page is read from `models/model_metadata.json`, written by "
        f"`python -m src.train` on {META['trained_at']}."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
**Intended use.** Rank existing telecom customers by churn risk and by the expected value of a
retention offer, and explain each score. Decision support for a retention team, not an
automated decision about individuals.

**Model.** `{META["selected_model"]}` inside a scikit-learn pipeline (feature building →
`ColumnTransformer` → estimator), wrapped in calibration: {cal["method"]}.
Selected by mean CV {META["selection_metric"].replace("_", "-").upper()}.

**Data.** {data["source"]}: {data["rows"]:,} customers, churn rate {data["churn_rate"]:.1%}.
{data["blank_total_charges"]} blank `TotalCharges` values, all with tenure 0, set to 0.
"""
        )
    with c2:
        st.markdown(
            f"""
**Validation.** {split["strategy"]} ({split["train_rows"]:,} / {split["holdout_rows"]:,}),
{split["cv"]}. Preprocessing and resampling are fitted inside each fold. The holdout was
used once, for the numbers below.

**Decision rule.** Contact customers with calibrated probability ≥
{biz["optimal_threshold"]:.2f}, the threshold that maximises expected profit on out-of-fold
training predictions under the default assumptions.

**Limitations.** Public, fictional IBM sample; single snapshot with no time dimension;
economic assumptions are illustrative; the model predicts risk, not the uplift of an offer.
"""
        )

    rows = []
    for name, r in META["model_comparison"].items():
        rows.append(
            {
                "Model": name,
                "CV ROC-AUC": r["cv"]["roc_auc"]["mean"],
                "CV PR-AUC": r["cv"]["pr_auc"]["mean"],
                "CV Brier": r["cv"]["brier"]["mean"],
                "Holdout ROC-AUC": r["holdout"]["roc_auc"],
                "Holdout PR-AUC": r["holdout"]["pr_auc"],
                "Holdout Brier": r["holdout"]["brier"],
            }
        )
    final = META["final_model"]
    rows.append(
        {
            "Model": "Final: " + META["selected_model"] + " + calibration",
            "CV ROC-AUC": final["cv"]["roc_auc"]["mean"],
            "CV PR-AUC": final["cv"]["pr_auc"]["mean"],
            "CV Brier": final["cv"]["brier"]["mean"],
            "Holdout ROC-AUC": final["holdout"]["roc_auc"],
            "Holdout PR-AUC": final["holdout"]["pr_auc"],
            "Holdout Brier": final["holdout"]["brier"],
        }
    )
    st.markdown("##### Model comparison")
    st.dataframe(pd.DataFrame(rows).style.format(precision=3), hide_index=True, width="stretch")

    thr = final["holdout_at_optimal_threshold"]
    k = st.columns(4)
    k[0].markdown(
        ui.kpi("Holdout ROC-AUC", f"{final['holdout']['roc_auc']:.3f}"), unsafe_allow_html=True
    )
    k[1].markdown(
        ui.kpi("Holdout PR-AUC", f"{final['holdout']['pr_auc']:.3f}"), unsafe_allow_html=True
    )
    k[2].markdown(
        ui.kpi(
            f"Recall @ {thr['threshold']:.2f}",
            f"{thr['recall']:.1%}",
            f"precision {thr['precision']:.1%}",
        ),
        unsafe_allow_html=True,
    )
    k[3].markdown(
        ui.kpi(
            "Holdout Brier score",
            f"{final['holdout']['brier']:.3f}",
            f"log loss {final['holdout']['log_loss']:.3f}",
        ),
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    c1.plotly_chart(
        charts.calibration_chart(cal), width="stretch", config={"displayModeBar": False}
    )
    c2.plotly_chart(
        charts.shap_global(META["shap"]["global"]),
        width="stretch",
        config={"displayModeBar": False},
    )
    v = META["versions"]
    st.caption(
        f"Python {v['python']} · scikit-learn {v['scikit-learn']} · XGBoost {v['xgboost']} · "
        f"training time {META['training_seconds']}s"
    )
