"""Small design system for the Streamlit app: CSS and HTML snippets."""

from __future__ import annotations

from html import escape

SEGMENT_STYLE = {
    "High": ("#fdecec", "#b42318"),
    "Medium": ("#fff4d6", "#8a5a00"),
    "Low": ("#e8f5ec", "#1e7a37"),
}

CSS = """
<style>
.block-container {padding-top: 3.2rem; max-width: 1240px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.eyebrow {font-size: 0.78rem; font-weight: 600; color: #257de0; text-transform: uppercase;
  letter-spacing: 0.06em; margin-bottom: 0.2rem;}
.lede {color: #4b5563; font-size: 1.02rem; max-width: 820px; margin-bottom: 0.6rem;}
.card {background: #ffffff; border: 1px solid #e5e7eb; border-radius: 12px; padding: 1.1rem 1.25rem;
  margin-bottom: 0.9rem;}
.kpi-label {font-size: 0.8rem; color: #6b7280; margin-bottom: 0.15rem;}
.kpi-value {font-size: 1.9rem; font-weight: 700; color: #111827; line-height: 1.15;
  font-variant-numeric: tabular-nums;}
.kpi-sub {font-size: 0.8rem; color: #6b7280;}
.badge {display: inline-block; padding: 0.18rem 0.6rem; border-radius: 999px; font-size: 0.8rem;
  font-weight: 600;}
.pill-row {display: flex; gap: 0.4rem; flex-wrap: wrap; margin: 0.2rem 0 0.8rem 0;}
.pill {background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 0.25rem 0.6rem;
  font-size: 0.8rem; color: #374151; font-variant-numeric: tabular-nums;}
.action {border-left: 4px solid #257de0; background: #f3f8fe; padding: 0.7rem 0.9rem; border-radius: 6px;
  color: #1f2937; font-size: 0.93rem;}
.factor {padding: 0.32rem 0; border-bottom: 1px solid #f1f1f1; font-size: 0.92rem; color: #1f2937;}
.factor:last-child {border-bottom: none;}
.up {color: #c2410c; font-weight: 700;}
.down {color: #1d4ed8; font-weight: 700;}
.note {font-size: 0.82rem; color: #6b7280;}
</style>
"""


def kpi(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="card"><div class="kpi-label">{escape(label)}</div>'
        f'<div class="kpi-value">{escape(value)}</div>'
        f'<div class="kpi-sub">{escape(sub)}</div></div>'
    )


def badge(segment: str) -> str:
    bg, fg = SEGMENT_STYLE.get(segment, ("#eef2f7", "#374151"))
    return f'<span class="badge" style="background:{bg};color:{fg}">{escape(segment)} risk</span>'


def pills(items: list[str]) -> str:
    return (
        '<div class="pill-row">'
        + "".join(f'<span class="pill">{escape(i)}</span>' for i in items)
        + "</div>"
    )


def factor_list(contributions: list[dict]) -> str:
    rows = []
    for c in contributions:
        arrow = (
            '<span class="up">▲</span>' if c["direction"] == "up" else '<span class="down">▼</span>'
        )
        rows.append(f'<div class="factor">{arrow} {escape(c["text"])}</div>')
    return "".join(rows)
