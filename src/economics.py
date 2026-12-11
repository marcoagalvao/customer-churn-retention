"""Retention economics: expected value, profit curves, gains and risk segments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_ASSUMPTIONS, RISK_SEGMENTS, RetentionAssumptions


def revenue_at_risk(monthly_charges, assumptions: RetentionAssumptions = DEFAULT_ASSUMPTIONS):
    """Revenue lost if the customer churns: monthly charges over the horizon."""
    return np.asarray(monthly_charges, dtype=float) * assumptions.horizon_months


def expected_value_of_action(
    churn_probability, monthly_charges, assumptions: RetentionAssumptions = DEFAULT_ASSUMPTIONS
):
    """Expected profit of sending the retention offer to each customer.

    EV = p(churn) * success_rate * revenue_at_risk - offer_cost
    """
    p = np.asarray(churn_probability, dtype=float)
    return p * assumptions.success_rate * revenue_at_risk(monthly_charges, assumptions) - (
        assumptions.offer_cost
    )


def campaign_profit(y_true, contacted, monthly_charges, assumptions: RetentionAssumptions):
    """Expected profit of a campaign evaluated against observed churn labels.

    Each contacted churner is saved with probability ``success_rate``; every
    contacted customer, churner or not, costs ``offer_cost``.
    """
    y = np.asarray(y_true, dtype=float)
    mask = np.asarray(contacted, dtype=bool)
    saved = (
        y[mask] * assumptions.success_rate * revenue_at_risk(monthly_charges, assumptions)[mask]
    ).sum()
    return float(saved - assumptions.offer_cost * mask.sum())


def profit_curve(
    y_true,
    churn_probability,
    monthly_charges,
    assumptions: RetentionAssumptions = DEFAULT_ASSUMPTIONS,
    thresholds=None,
) -> pd.DataFrame:
    """Expected campaign profit when contacting every customer with p >= threshold."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(churn_probability, dtype=float)
    m = np.asarray(monthly_charges, dtype=float)
    if thresholds is None:
        thresholds = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    rows = []
    n_pos = max(int(y.sum()), 1)
    for t in thresholds:
        contacted = p >= t
        n = int(contacted.sum())
        tp = int((contacted & (y == 1)).sum())
        rows.append(
            {
                "threshold": float(t),
                "contacted": n,
                "contacted_share": n / len(y),
                "precision": tp / n if n else 0.0,
                "recall": tp / n_pos,
                "profit": campaign_profit(y, contacted, m, assumptions),
            }
        )
    return pd.DataFrame(rows)


def optimal_threshold(curve: pd.DataFrame) -> dict:
    """Row of the profit curve with the highest profit (lowest threshold on ties)."""
    best = curve.loc[curve["profit"].idxmax()]
    return {k: (float(v) if k != "contacted" else int(v)) for k, v in best.items()}


def gains_table(y_true, churn_probability, n_bins: int = 10) -> pd.DataFrame:
    """Cumulative gains and lift when customers are ranked by predicted risk."""
    y = np.asarray(y_true, dtype=int)
    order = np.argsort(-np.asarray(churn_probability, dtype=float), kind="stable")
    y_sorted = y[order]
    n, total_pos = len(y), max(int(y.sum()), 1)
    rows = []
    for k in range(1, n_bins + 1):
        cut = int(round(n * k / n_bins))
        captured = int(y_sorted[:cut].sum())
        share = cut / n
        gain = captured / total_pos
        rows.append(
            {
                "population_share": share,
                "customers": cut,
                "churners_captured": captured,
                "cumulative_gain": gain,
                "lift": gain / share,
            }
        )
    return pd.DataFrame(rows)


def risk_segment(churn_probability: float) -> dict:
    """Return the risk segment (name and recommended action) for a probability."""
    for segment in RISK_SEGMENTS:
        if churn_probability >= segment["min_probability"]:
            return segment
    return RISK_SEGMENTS[-1]
