"""Reusable Enterprise UI Components for NEXORA — AI Fraud Intelligence Center."""
from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.theme import (
    ACCENT_TEAL,
    CRITICAL_RED,
    PRIMARY_BLUE,
    SUCCESS_GREEN,
    TEXT_SECONDARY,
    WARNING_AMBER,
    lucide_icon,
)


def fmt_currency(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    if abs(val) >= 1_000_000_000:
        return f"${val / 1_000_000_000:,.2f}B"
    if abs(val) >= 1_000_000:
        return f"${val / 1_000_000:,.2f}M"
    return f"${val:,.2f}"


def fmt_pct(val: float | None, decimals: int = 2) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{val * 100:.{decimals}f}%"


def badge_html(text: str, variant: str = "info") -> str:
    safe = html.escape(str(text))
    return f'<span class="badge badge-{variant}">{safe}</span>'


def severity_badge(level: str) -> str:
    lvl = str(level).upper()
    if lvl == "OK":
        lvl = "NORMAL"
    if lvl == "CRITICAL":
        return badge_html("CRITICAL", "critical")
    if lvl == "SUSPECT":
        return badge_html("SUSPECT", "suspect")
    if lvl == "ANOMALY":
        return badge_html("ANOMALY", "critical")
    if lvl in {"NORMAL", "ONLINE", "STABLE"}:
        return badge_html(lvl, "ok")
    if lvl == "STANDBY":
        return badge_html(lvl, "suspect")
    if lvl in {"OFFLINE", "DRIFT"}:
        return badge_html(lvl, "critical")
    return badge_html(lvl, "muted")


def delta_pill_html(delta_info: dict[str, Any] | None, inverse_good: bool = False) -> str:
    """Render a real temporal variation pill (`▲ +12.4% vs prev`) only when real data exists."""
    if not delta_info or not delta_info.get("label"):
        return ""
    direction = delta_info.get("direction", "flat")
    label = html.escape(str(delta_info["label"]))
    if direction == "up":
        arrow = "▲"
        cls = "delta-down" if inverse_good else "delta-up"
    elif direction == "down":
        arrow = "▼"
        cls = "delta-up" if inverse_good else "delta-down"
    else:
        arrow = "•"
        cls = "delta-flat"
    return f'<span class="delta-pill {cls}">{arrow} {label}</span>'


def render_intelligence_header(
    page_title: str,
    subtitle: str,
    is_live: bool,
    last_updated: str,
    icon: str = "shield",
) -> None:
    """Render the top Enterprise Intelligence Center header with pulsing LIVE indicator."""
    live_cls = "" if is_live else "standby"
    live_text = "LIVE STREAM" if is_live else "STANDBY"
    icon_svg = lucide_icon(icon, size=22, color=PRIMARY_BLUE)
    clock_svg = lucide_icon("clock", size=13, color=TEXT_SECONDARY)

    st.markdown(
        f"""
        <div class="adia-header">
            <div>
                <div class="adia-header-title">
                    {icon_svg}
                    <span>{html.escape(page_title)}</span>
                </div>
                <div class="adia-header-sub">{html.escape(subtitle)}</div>
            </div>
            <div class="adia-header-meta">
                <span class="live-pill {live_cls}">
                    <span class="live-dot {live_cls}"></span>
                    {live_text}
                </span>
                <span class="ts-pill">{clock_svg} Updated: {html.escape(last_updated)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    icon: str = "activity",
    accent: str = PRIMARY_BLUE,
    delta_html: str = "",
) -> None:
    """Render a sleek dark enterprise KPI card with optional real temporal delta badge."""
    icon_svg = lucide_icon(icon, size=16, color=accent)
    parts = [p for p in (delta_html, subtitle) if p]
    sub_html = f'<div class="kpi-sub">{" ".join(parts)}</div>' if parts else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="--kpi-accent: {accent};">
            <div class="kpi-top">
                <span class="kpi-label">{html.escape(label)}</span>
                <div class="kpi-icon-box">{icon_svg}</div>
            </div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str = "", icon: str = "layers") -> None:
    """Render a structured section divider with Lucide icon."""
    icon_svg = lucide_icon(icon, size=17, color=ACCENT_TEAL)
    sub_html = f'<span class="section-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f"""
        <div class="section-header">
            <div class="section-title">{icon_svg}<span>{html.escape(title)}</span></div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_service_card(
    name: str,
    status: str,
    endpoint: str,
    detail: str,
    latency_ms: float | None = None,
    icon: str = "server",
) -> None:
    """Render an infrastructure health card."""
    color = (
        SUCCESS_GREEN
        if status == "ONLINE"
        else (WARNING_AMBER if status == "STANDBY" else CRITICAL_RED)
    )
    icon_svg = lucide_icon(icon, size=16, color=color)
    lat_str = f" · {latency_ms:.1f} ms" if latency_ms is not None else ""
    st.markdown(
        f"""
        <div class="service-card">
            <div class="service-card-top">
                <div class="service-name">{icon_svg}<span>{html.escape(name)}</span></div>
                {severity_badge(status)}
            </div>
            <div class="service-detail">{html.escape(endpoint)}{lat_str}</div>
            <div style="font-size:0.76rem;color:#94A3B8;margin-top:4px;">{html.escape(detail)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_alert_row(row: dict[str, Any], source_tag: str = "") -> None:
    """Render a single SOC feed card for CRITICAL, SUSPECT, or NORMAL scored events."""
    raw_level = str(row.get("alert_level", "SUSPECT")).upper()
    level = "NORMAL" if raw_level == "OK" else raw_level
    row_cls = "suspect" if level == "SUSPECT" else ("normal" if level == "NORMAL" else "")
    tx_id = html.escape(str(row.get("transaction_id", "N/A")))
    tx_type = html.escape(str(row.get("type", "UNKNOWN")))
    amount = fmt_currency(row.get("amount"))
    score = float(row.get("fraud_score", 0.0))
    ts = html.escape(str(row.get("event_time") or row.get("event_ts") or "N/A"))
    orig = html.escape(str(row.get("account_orig", "")))
    dest = html.escape(str(row.get("account_dest", "")))
    model_v = html.escape(str(row.get("model_version", "unknown")))
    score_color = CRITICAL_RED if score >= 0.85 else (WARNING_AMBER if score >= 0.50 else ACCENT_TEAL)
    src_badge = f"&nbsp;{badge_html(source_tag, 'info')}" if source_tag else ""

    st.markdown(
        f"""
        <div class="alert-row {row_cls}">
            <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
                {severity_badge(level)}{src_badge}
                <div>
                    <div class="alert-mono" style="font-weight:600;">{tx_id} &nbsp;·&nbsp; {tx_type}</div>
                    <div style="font-size:0.74rem;color:#94A3B8;">
                        {orig} &rarr; {dest} &nbsp;|&nbsp; Model: <code>{model_v}</code>
                    </div>
                </div>
            </div>
            <div style="display:flex;align-items:center;gap:20px;flex-wrap:wrap;">
                <div style="text-align:right;">
                    <div style="font-size:0.70rem;color:#64748B;text-transform:uppercase;">Amount</div>
                    <div class="alert-mono" style="font-weight:600;">{amount}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.70rem;color:#64748B;text-transform:uppercase;">Fraud Score</div>
                    <div class="alert-mono" style="font-weight:700;color:{score_color};">{score:.4f}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.70rem;color:#64748B;text-transform:uppercase;">Event Time</div>
                    <div style="font-size:0.76rem;color:#94A3B8;font-family:'JetBrains Mono',monospace;">{ts}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, body_html: str, icon: str = "info") -> None:
    """Render an honest, well-designed empty or unavailable diagnostic state."""
    icon_svg = lucide_icon(icon, size=19, color=PRIMARY_BLUE)
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="empty-state-title">{icon_svg}<span>{html.escape(title)}</span></div>
            <div class="empty-state-body">{body_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_navigation(
    nav_items: list[dict[str, str]],
    active_page: str,
) -> tuple[str, bool, int, str]:
    """Render the vertical enterprise sidebar with Lucide icons and live controls."""
    shield_svg = lucide_icon("shield", size=20, color="#FFFFFF", stroke_width=2.1)
    st.sidebar.markdown(
        f"""
        <div class="adia-brand">
            <div class="adia-brand-badge">{shield_svg}</div>
            <div>
                <div class="adia-brand-title">NEXORA</div>
                <div class="adia-brand-sub">AI Fraud Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected = active_page
    last_group = None
    for item in nav_items:
        grp = item.get("group")
        if grp and grp != last_group:
            st.sidebar.markdown(f'<div class="nav-section-label">{html.escape(grp)}</div>', unsafe_allow_html=True)
            last_group = grp

        is_active = item["id"] == active_page
        icon_color = "#60A5FA" if is_active else "#64748B"
        col_ic, col_btn = st.sidebar.columns([0.16, 0.84], vertical_alignment="center")
        with col_ic:
            st.markdown(
                f'<div style="display:flex;justify-content:center;padding-bottom:2px;">'
                f'{lucide_icon(item["icon"], size=16, color=icon_color)}</div>',
                unsafe_allow_html=True,
            )
        with col_btn:
            if st.button(
                item["label"],
                key=f"nav_{item['id']}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                selected = item["id"]

    st.sidebar.markdown('<div class="nav-section-label">Live Telemetry</div>', unsafe_allow_html=True)
    auto_refresh = st.sidebar.toggle("Auto-refresh stream", value=False, key="cfg_autorefresh")
    refresh_sec = st.sidebar.slider(
        "Refresh interval (sec)",
        min_value=2,
        max_value=15,
        value=4,
        key="cfg_refresh_sec",
    )

    with st.sidebar.expander("Advanced Source Options", expanded=False):
        path_suffix = st.text_input("Delta table suffix", value="", key="cfg_suffix")

    if st.sidebar.button("Refresh All Data", key="btn_force_refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    return selected, auto_refresh, refresh_sec, path_suffix
