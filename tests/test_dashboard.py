"""Unit & AppTest verification for all 8 pages of the Enterprise Streamlit Dashboard."""
from __future__ import annotations

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.charts import (
    plot_activity_over_time,
    plot_anomaly_by_type,
    plot_anomaly_score_distribution,
    plot_confusion_matrix,
    plot_feature_drift_psi,
    plot_fraud_by_type,
    plot_fraud_evolution_over_time,
    plot_normal_vs_anomaly_donut,
    plot_pending_vs_labeled_windows,
    plot_performance_over_time,
    plot_score_distribution,
    plot_severity_distribution,
    plot_shap_global_importance,
    plot_shap_local_waterfall,
    plot_shap_summary_distribution,
    plot_shap_type_effect,
    plot_suspicious_amounts_by_type,
    plot_type_drift_comparison,
    plot_val_vs_test_benchmark,
)
from dashboard.components import delta_pill_html, fmt_currency, fmt_pct, severity_badge
from dashboard.data_loader import build_adaptive_time_series, compute_kpi_deltas
from dashboard.theme import lucide_icon


def test_charts_handle_empty_inputs_gracefully():
    empty = pd.DataFrame()
    assert plot_activity_over_time(empty) is not None
    assert plot_severity_distribution(empty) is not None
    assert plot_fraud_by_type(empty) is not None
    assert plot_score_distribution(empty) is not None
    assert plot_suspicious_amounts_by_type(empty) is not None
    assert plot_fraud_evolution_over_time(empty) is not None
    assert plot_feature_drift_psi({}) is not None
    assert plot_type_drift_comparison({}) is not None
    assert plot_anomaly_by_type([]) is not None
    assert plot_anomaly_score_distribution(empty) is not None
    assert plot_normal_vs_anomaly_donut(0, 0) is not None
    assert plot_confusion_matrix({}) is not None
    assert plot_performance_over_time(empty) is not None
    assert plot_shap_global_importance(empty) is not None
    assert plot_shap_summary_distribution({}) is not None
    assert plot_shap_local_waterfall({}, "TX001") is not None
    assert plot_shap_type_effect(empty) is not None
    assert plot_pending_vs_labeled_windows(empty) is not None
    assert plot_val_vs_test_benchmark({}) is not None


def test_charts_render_with_valid_data():
    hourly = pd.DataFrame(
        {
            "window_start": pd.to_datetime(["2026-01-16T17:00:00Z", "2026-01-16T18:00:00Z"]),
            "total_transactions": [100, 150],
            "suspicious_transactions": [2, 5],
            "critical_alerts": [1, 2],
            "fraud_rate": [0.02, 0.033],
        }
    )
    assert len(plot_activity_over_time(hourly).data) == 2
    assert len(plot_fraud_evolution_over_time(hourly).data) == 2

    by_sev = pd.DataFrame(
        {"alert_level": ["OK", "SUSPECT", "CRITICAL"], "transaction_count": [95, 3, 2]}
    )
    assert len(plot_severity_distribution(by_sev).data) == 1

    scored = pd.DataFrame({"fraud_score": [0.05, 0.55, 0.91], "alert_level": ["OK", "SUSPECT", "CRITICAL"]})
    assert len(plot_score_distribution(scored).data) >= 1

    assert len(plot_normal_vs_anomaly_donut(1000, 15).data) == 1
    assert len(plot_confusion_matrix({"tn": 980, "fp": 5, "fn": 2, "tp": 13}).data) == 1

    perf_evo = pd.DataFrame(
        {
            "window_start": pd.to_datetime(["2026-01-16T17:00:00Z", "2026-01-16T18:00:00Z"]),
            "precision": [0.85, 0.88],
            "recall": [0.80, 0.82],
            "f1": [0.82, 0.85],
        }
    )
    assert len(plot_performance_over_time(perf_evo).data) == 3

    shap_global = pd.DataFrame({"feature": ["amount", "orig_emptied"], "mean_abs_shap": [0.42, 0.31]})
    assert len(plot_shap_global_importance(shap_global).data) == 1
    assert len(plot_shap_local_waterfall({"amount": 0.45, "oldbalance_dest": -0.12}, "TX1").data) == 1


def test_theme_and_components_helpers():
    svg = lucide_icon("shield")
    assert svg.startswith("<svg")
    assert fmt_currency(1_500_000) == "$1.50M"
    assert fmt_pct(0.1234, 2) == "12.34%"
    assert "badge-critical" in severity_badge("CRITICAL")
    assert "badge-suspect" in severity_badge("SUSPECT")
    assert "NORMAL" in severity_badge("OK")
    assert "delta-up" in delta_pill_html({"direction": "up", "label": "+12.5% vs prev"})
    assert "delta-down" in delta_pill_html({"direction": "up", "label": "+5.0% vs prev"}, inverse_good=True)


def test_adaptive_time_series_and_kpi_deltas():
    # Single-hour scored transactions spanning 10 minutes should auto-select 1-Minute Windows (not 1 bar!)
    ts = pd.date_range("2026-01-16T17:00:00Z", periods=20, freq="30s")
    scored = pd.DataFrame(
        {
            "transaction_id": [f"TX{i:08d}" for i in range(20)],
            "event_ts": ts,
            "type": ["TRANSFER"] * 20,
            "amount": [1000.0 + i * 500.0 for i in range(20)],
            "fraud_score": [0.9 if i % 5 == 0 else 0.1 for i in range(20)],
            "alert_level": ["CRITICAL" if i % 5 == 0 else "OK" for i in range(20)],
        }
    )
    single_hour = pd.DataFrame(
        [{"window_start": pd.Timestamp("2026-01-16T17:00:00Z"), "total_transactions": 20, "suspicious_transactions": 4}]
    )
    series, label = build_adaptive_time_series(scored, single_hour)
    assert label == "1-Minute Windows"
    assert len(series) >= 5

    deltas = compute_kpi_deltas(series)
    assert "total_transactions" in deltas
    assert "fraud_alerts" in deltas
    assert "fraud_rate" in deltas
    assert "total_amount" in deltas

    # Risk Level Distribution maps OK -> NORMAL and displays NORMAL, SUSPECT, CRITICAL
    by_sev = pd.DataFrame({"alert_level": ["OK", "CRITICAL"], "transaction_count": [16, 4]})
    fig = plot_severity_distribution(by_sev)
    assert list(fig.data[0].labels) == ["NORMAL", "SUSPECT", "CRITICAL"]


def test_all_8_streamlit_pages_render_without_exceptions():
    """Execute dashboard/app.py via Streamlit AppTest and verify all 8 pages render cleanly."""
    at = AppTest.from_file("dashboard/app.py", default_timeout=20)
    at.run()
    assert not at.exception, f"Overview page raised: {at.exception}"

    page_ids = [
        "transactions",
        "alerts",
        "analytics",
        "anomaly",
        "drift",
        "shap",
        "health",
        "overview",
    ]
    for pid in page_ids:
        at.session_state["active_page"] = pid
        at.run()
        assert not at.exception, f"Page '{pid}' raised exception: {at.exception}"
