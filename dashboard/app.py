"""NEXORA — AI Fraud Intelligence Center — Streamlit Entrypoint.

Launch locally (Windows PowerShell):
  streamlit run dashboard/app.py

Or via Docker Compose:
  http://localhost:8502
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is on sys.path when launched via `streamlit run dashboard/app.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from dashboard.components import render_sidebar_navigation
from dashboard.pages_view import (
    render_anomaly_detection_page,
    render_fraud_alerts_page,
    render_fraud_analytics_page,
    render_model_drift_page,
    render_overview_page,
    render_shap_explainability_page,
    render_system_health_page,
    render_transaction_monitoring_page,
)
from dashboard.theme import inject_enterprise_css

st.set_page_config(
    page_title="NEXORA — AI Fraud Intelligence Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_enterprise_css()

NAV_ITEMS = [
    {"id": "overview", "label": "Overview", "icon": "layout-dashboard", "group": "Operations"},
    {"id": "transactions", "label": "Transaction Monitoring", "icon": "credit-card", "group": "Operations"},
    {"id": "alerts", "label": "Fraud Alerts", "icon": "alert-triangle", "group": "Operations"},
    {"id": "analytics", "label": "Fraud Analytics", "icon": "bar-chart-3", "group": "Intelligence"},
    {"id": "anomaly", "label": "Anomaly Detection", "icon": "radar", "group": "Intelligence"},
    {"id": "drift", "label": "Model & Drift Monitoring", "icon": "activity", "group": "AI Governance"},
    {"id": "shap", "label": "SHAP Explainability", "icon": "cpu", "group": "AI Governance"},
    {"id": "health", "label": "System Health", "icon": "server", "group": "Platform"},
]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "overview"

selected_page, auto_refresh, refresh_sec, path_suffix = render_sidebar_navigation(
    NAV_ITEMS, st.session_state["active_page"]
)
if selected_page != st.session_state["active_page"]:
    st.session_state["active_page"] = selected_page
    st.rerun()


def _dispatch_page(page_id: str, suffix: str) -> None:
    if page_id == "overview":
        render_overview_page(suffix=suffix)
    elif page_id == "transactions":
        render_transaction_monitoring_page(suffix=suffix)
    elif page_id == "alerts":
        render_fraud_alerts_page(suffix=suffix)
    elif page_id == "analytics":
        render_fraud_analytics_page(suffix=suffix)
    elif page_id == "anomaly":
        render_anomaly_detection_page()
    elif page_id == "drift":
        render_model_drift_page(suffix=suffix)
    elif page_id == "shap":
        render_shap_explainability_page(suffix=suffix)
    elif page_id == "health":
        render_system_health_page(suffix=suffix)


@st.fragment(run_every=refresh_sec if auto_refresh else None)
def _render_active_view() -> None:
    _dispatch_page(st.session_state["active_page"], path_suffix)


_render_active_view()
