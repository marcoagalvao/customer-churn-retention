import numpy as np
import pytest

from src.config import RetentionAssumptions
from src.economics import (
    campaign_profit,
    expected_value_of_action,
    gains_table,
    optimal_threshold,
    profit_curve,
    risk_segment,
)

A = RetentionAssumptions(offer_cost=50, success_rate=0.3, horizon_months=12)


def test_expected_value_formula():
    ev = expected_value_of_action([0.5, 0.1], [100, 100], A)
    np.testing.assert_allclose(ev, [0.5 * 0.3 * 1200 - 50, 0.1 * 0.3 * 1200 - 50])


def test_campaign_profit_counts_cost_for_every_contacted_customer():
    y = np.array([1, 0, 1, 0])
    contacted = np.array([True, True, False, False])
    monthly = np.array([100.0, 100.0, 100.0, 100.0])
    assert campaign_profit(y, contacted, monthly, A) == pytest.approx(0.3 * 1200 - 2 * 50)


def test_profit_curve_edges_and_optimum():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.3, 0.2, 0.1])
    m = np.full(5, 100.0)
    curve = profit_curve(y, p, m, A)
    assert curve.iloc[0]["contacted"] == 5  # threshold 0 contacts everyone
    assert curve.iloc[-1]["contacted"] == 0  # threshold 1.0 contacts nobody here
    best = optimal_threshold(curve)
    assert best["profit"] == pytest.approx(2 * 0.3 * 1200 - 2 * 50)
    assert 0.3 < best["threshold"] <= 0.8


def test_gains_table_perfect_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0, 10)
    gains = gains_table(y, p, n_bins=5)
    assert gains.iloc[0]["cumulative_gain"] == 1.0
    assert gains.iloc[0]["lift"] == pytest.approx(5.0)
    assert gains.iloc[-1]["cumulative_gain"] == 1.0


@pytest.mark.parametrize(
    ("p", "name"), [(0.9, "High"), (0.5, "High"), (0.3, "Medium"), (0.1, "Low")]
)
def test_risk_segment(p, name):
    assert risk_segment(p)["name"] == name
