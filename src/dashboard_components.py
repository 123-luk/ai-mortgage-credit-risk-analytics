"""Reusable presentation helpers for the Phase 9 dashboard."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
import streamlit as st


SAFETY_BANNER = "Research and model-analysis tool only. No lending decision is generated."


def apply_dashboard_style() -> None:
    st.markdown(
        """
        <style>
        .block-container {max-width: 1180px; padding-top: 1.4rem; padding-bottom: 2rem;}
        [data-testid="stMetric"] {background: #f7f9fc; border: 1px solid #e5eaf2;
            border-radius: 10px; padding: .8rem 1rem;}
        [data-testid="stMetricLabel"] {color: #44546a;}
        .risk-kicker {letter-spacing: .08em; text-transform: uppercase; color: #55708f;
            font-size: .78rem; font-weight: 700;}
        .risk-note {background: #f7f9fc; border-left: 4px solid #55708f; padding: .75rem 1rem;
            border-radius: 4px; color: #26364a;}
        .risk-footer {margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #e5eaf2;
            color: #66758a; font-size: .82rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def safety_banner() -> None:
    st.warning(SAFETY_BANNER, icon=":material/warning:")


def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="risk-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


def metric_row(items: Iterable[tuple[str, str, str | None]]) -> None:
    items = list(items)
    columns = st.columns(len(items))
    for column, (label, value, delta) in zip(columns, items):
        column.metric(label, value, delta)


def note(text: str) -> None:
    st.markdown(f'<div class="risk-note">{text}</div>', unsafe_allow_html=True)


def table(frame: pd.DataFrame, *, height: int | None = None) -> None:
    frame = frame.copy()
    for column in frame.select_dtypes(include="object"):
        observed_types = {type(value) for value in frame[column].dropna()}
        if len(observed_types) > 1:
            frame[column] = frame[column].map(lambda value: "" if pd.isna(value) else str(value))
    options = {"width": "stretch", "hide_index": True}
    if height is not None:
        options["height"] = height
    st.dataframe(frame, **options)


def footer() -> None:
    st.markdown(
        """
        <div class="risk-footer">
        Research use only · Not a lending or production decision system · Model-based associations are
        not causal effects · Historical performance does not guarantee future performance.
        </div>
        """,
        unsafe_allow_html=True,
    )


def fmt_pct(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}%}"


def fmt_money(value: float) -> str:
    absolute = abs(float(value))
    if absolute >= 1_000_000_000:
        return f"${value / 1_000_000_000:.3f}B"
    if absolute >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    return f"${value:,.0f}"
