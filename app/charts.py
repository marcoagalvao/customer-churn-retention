"""Plotly figures for the Streamlit app. Every number plotted comes from the caller."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SEGMENT_COLORS = {"High": "#d03b3b", "Medium": "#e0a100", "Low": "#2f9e44"}


def _layout(fig: go.Figure, title: str | None = None, height: int = 360) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 15, "color": INK}} if title else None,
        height=height,
        margin={"l": 10, "r": 10, "t": 50 if title else 10, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, system-ui, sans-serif", "color": INK, "size": 13},
        hoverlabel={"bgcolor": "white", "font_size": 13},
        legend={"orientation": "h", "y": -0.2, "x": 0},
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#bdbdbd")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#bdbdbd")
    return fig


def shap_bar(contributions: dict, top_k: int = 8, labels: dict | None = None) -> go.Figure:
    """Signed per-feature contributions: orange raises churn risk, blue lowers it."""
    labels = labels or {}
    items = list(contributions.items())[:top_k][::-1]
    names = [labels.get(k, k) for k, _ in items]
    values = [v for _, v in items]
    colors = [ORANGE if v > 0 else BLUE for v in values]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker={"color": colors, "cornerradius": 4},
            hovertemplate="%{y}: %{x:+.2f} log-odds<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#9e9e9e", line_width=1)
    fig.update_xaxes(title="← lowers risk   ·   SHAP contribution (log-odds)   ·   raises risk →")
    return _layout(fig, height=40 + 34 * len(items))


def profit_curve(curve: pd.DataFrame, chosen: float, reference: float = 0.5) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=curve["threshold"],
            y=curve["profit"],
            mode="lines",
            line={"color": BLUE, "width": 2.5},
            name="Expected profit (holdout)",
            customdata=np.stack([curve["contacted"], curve["recall"], curve["precision"]], axis=1),
            hovertemplate=(
                "Threshold %{x:.2f}<br>Profit $%{y:,.0f}<br>Contacted %{customdata[0]:,}"
                "<br>Recall %{customdata[1]:.0%} · Precision %{customdata[2]:.0%}<extra></extra>"
            ),
        )
    )
    for t, color, label, pos in (
        (chosen, ORANGE, "optimal", "bottom right"),
        (reference, MUTED, "0.50", "top right"),
    ):
        row = curve.loc[np.isclose(curve["threshold"], t)].iloc[0]
        fig.add_trace(
            go.Scatter(
                x=[t],
                y=[row["profit"]],
                mode="markers+text",
                marker={"color": color, "size": 12, "line": {"color": "white", "width": 2}},
                text=[f"{label}: ${row['profit']:,.0f}"],
                textposition=pos,
                textfont={"color": INK},
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_hline(y=0, line_color="#bdbdbd", line_width=1)
    fig.update_xaxes(
        title="Contact every customer with churn probability ≥ threshold", range=[0, 1]
    )
    fig.update_yaxes(title="Expected profit ($)", tickprefix="$", tickformat=",.0f")
    return _layout(fig, "Expected campaign profit by threshold", height=400)


def gains_chart(gains: pd.DataFrame) -> go.Figure:
    x = np.r_[0, gains["population_share"]]
    y = np.r_[0, gains["cumulative_gain"]]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"color": MUTED, "dash": "dash", "width": 1.5},
            name="Random targeting",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            line={"color": BLUE, "width": 2.5},
            marker={"size": 8},
            name="Model ranking",
            hovertemplate="Top %{x:.0%} contacted → %{y:.0%} of churners<extra></extra>",
        )
    )
    fig.update_xaxes(title="Share of customers contacted (highest risk first)", tickformat=".0%")
    fig.update_yaxes(title="Share of churners captured", tickformat=".0%")
    return _layout(fig, "Cumulative gains on the holdout", height=380)


def segment_bars(scored: pd.DataFrame) -> go.Figure:
    order = ["High", "Medium", "Low"]
    counts = scored["risk_segment"].value_counts().reindex(order, fill_value=0)
    fig = go.Figure(
        go.Bar(
            x=counts.index,
            y=counts.values,
            marker={"color": [SEGMENT_COLORS[s] for s in order], "cornerradius": 4},
            text=counts.values,
            textposition="outside",
            hovertemplate="%{x} risk: %{y} customers<extra></extra>",
        )
    )
    fig.update_yaxes(title="Customers")
    return _layout(fig, "Customers by risk segment", height=320)


def probability_histogram(scored: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure(
        go.Histogram(
            x=scored["churn_probability"],
            xbins={"start": 0, "end": 1, "size": 0.05},
            marker={"color": BLUE, "line": {"color": "white", "width": 2}},
            hovertemplate="p %{x}<br>%{y} customers<extra></extra>",
        )
    )
    fig.add_vline(x=threshold, line_color=ORANGE, line_dash="dash")
    fig.update_xaxes(title="Churn probability", range=[0, 1], tickformat=".0%")
    fig.update_yaxes(title="Customers")
    return _layout(fig, "Distribution of churn probability", height=320)


def calibration_chart(cal: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"color": MUTED, "dash": "dash", "width": 1.5},
            name="Perfect",
            hoverinfo="skip",
        )
    )
    for key, color, name in (
        (
            "curve_uncalibrated",
            ORANGE,
            f"Class-weighted (Brier {cal['holdout_brier_uncalibrated']:.3f})",
        ),
        ("curve_calibrated", BLUE, f"Calibrated (Brier {cal['holdout_brier_calibrated']:.3f})"),
    ):
        fig.add_trace(
            go.Scatter(
                x=cal[key]["mean_predicted"],
                y=cal[key]["observed_rate"],
                mode="lines+markers",
                line={"color": color, "width": 2.5},
                marker={"size": 8},
                name=name,
                hovertemplate="Predicted %{x:.0%} → observed %{y:.0%}<extra></extra>",
            )
        )
    fig.update_xaxes(title="Predicted probability (decile mean)", range=[0, 1], tickformat=".0%")
    fig.update_yaxes(title="Observed churn rate", range=[0, 1], tickformat=".0%")
    return _layout(fig, "Calibration on the holdout", height=400)


def shap_global(items: list[dict], top_k: int = 10) -> go.Figure:
    data = items[:top_k][::-1]
    fig = go.Figure(
        go.Bar(
            x=[d["mean_abs_shap"] for d in data],
            y=[d["label"] for d in data],
            orientation="h",
            marker={"color": BLUE, "cornerradius": 4},
            customdata=[d["raises_risk"] for d in data],
            hovertemplate="%{y}<br>mean |SHAP| %{x:.3f}<br>risk rises with: %{customdata}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Mean |SHAP| on the holdout (log-odds)")
    return _layout(fig, "Global churn drivers", height=420)
