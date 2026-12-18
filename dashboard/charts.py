"""Enterprise Dark-Themed Plotly Charts for NEXORA — AI Fraud Intelligence Center."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.theme import (
    ACCENT_TEAL,
    BG_CARD,
    CRITICAL_RED,
    PRIMARY_BLUE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WARNING_AMBER,
)

PLOTLY_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

RISK_COLORS = {
    "NORMAL": ACCENT_TEAL,
    "OK": ACCENT_TEAL,
    "SUSPECT": WARNING_AMBER,
    "CRITICAL": CRITICAL_RED,
}
SEVERITY_COLORS = RISK_COLORS

GRID_COLOR = "rgba(148, 163, 184, 0.10)"
SPIKE_COLOR = "rgba(148, 163, 184, 0.35)"


def _normalize_risk_label(val: Any) -> str:
    s = str(val).strip().upper()
    return "NORMAL" if s == "OK" else s


def _apply_dark_theme(fig: go.Figure, title: str = "", height: int = 345) -> go.Figure:
    """Apply consistent dark fintech/SOC styling, smooth transitions & crosshair spikes."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=TEXT_PRIMARY, family="Inter, sans-serif"),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_SECONDARY, family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=16, r=16, t=48, b=20),
        transition=dict(duration=450, easing="cubic-in-out"),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="rgba(59, 130, 246, 0.45)",
            font=dict(color=TEXT_PRIMARY, size=12, family="Inter, sans-serif"),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT_SECONDARY, size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        xaxis=dict(
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            linecolor=GRID_COLOR,
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikethickness=1,
            spikedash="dot",
            spikecolor=SPIKE_COLOR,
        ),
        yaxis=dict(
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            linecolor=GRID_COLOR,
        ),
    )
    return fig


def _empty_fig(message: str, height: int = 310) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color=TEXT_MUTED),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _apply_dark_theme(fig, title="", height=height)


# =============================================================================
# OVERVIEW & ANALYTICS CHARTS
# =============================================================================
def plot_activity_over_time(
    series_df: pd.DataFrame,
    granularity_label: str = "Event Windows",
) -> go.Figure:
    """Real multi-point time-series spline area chart: transaction volume + alert velocity."""
    if series_df is None or series_df.empty:
        return _empty_fig("No windowed transaction activity available yet")

    df = series_df.sort_values("window_start").reset_index(drop=True)
    fig = go.Figure()

    # Smooth area spline for total transactions (clean multi-point time series, never a chunky single bar)
    fig.add_trace(
        go.Scatter(
            x=df["window_start"],
            y=df["total_transactions"],
            name="Total Transactions",
            mode="lines+markers",
            line=dict(color=PRIMARY_BLUE, width=2.5, shape="spline", smoothing=0.55),
            marker=dict(size=6, color=PRIMARY_BLUE, line=dict(color=BG_CARD, width=1.5)),
            fill="tozeroy",
            fillcolor="rgba(59, 130, 246, 0.14)",
            hovertemplate="<b>%{x}</b><br>Transactions: <b>%{y:,}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["window_start"],
            y=df["suspicious_transactions"],
            name="Fraud Alerts",
            mode="lines+markers",
            yaxis="y2",
            line=dict(color=CRITICAL_RED, width=2.4, shape="spline", smoothing=0.55),
            marker=dict(size=6.5, color=CRITICAL_RED, symbol="diamond", line=dict(color=BG_CARD, width=1.2)),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.09)",
            hovertemplate="<b>%{x}</b><br>Fraud Alerts: <b>%{y:,}</b><extra></extra>",
        )
    )

    _apply_dark_theme(
        fig,
        title=f"Transaction Activity & Alert Velocity ({granularity_label})",
        height=355,
    )
    fig.update_layout(
        hovermode="x unified",
        yaxis=dict(title="Transactions", gridcolor=GRID_COLOR, rangemode="tozero"),
        yaxis2=dict(
            title="Fraud Alerts",
            overlaying="y",
            side="right",
            showgrid=False,
            rangemode="tozero",
            tickfont=dict(color="#FCA5A5"),
            title_font=dict(color="#FCA5A5"),
        ),
    )
    return fig


def plot_severity_distribution(by_severity_df: pd.DataFrame) -> go.Figure:
    """Enterprise Risk Level Distribution donut strictly displaying NORMAL, SUSPECT & CRITICAL."""
    if by_severity_df is None or by_severity_df.empty:
        return _empty_fig("No risk level distribution available yet")

    df = by_severity_df.copy()
    df["risk_category"] = df["alert_level"].apply(_normalize_risk_label)
    agg_dict: dict[str, str] = {"transaction_count": "sum"}
    if "total_amount" in df.columns:
        agg_dict["total_amount"] = "sum"
    grouped = df.groupby("risk_category", as_index=False).agg(agg_dict)

    # Guarantee canonical ordering NORMAL -> SUSPECT -> CRITICAL (include 0-count categories in legend clarity)
    ordered_rows = []
    for cat in ("NORMAL", "SUSPECT", "CRITICAL"):
        match = grouped[grouped["risk_category"] == cat]
        if not match.empty:
            cnt = int(match["transaction_count"].iloc[0])
            amt = float(match["total_amount"].iloc[0]) if "total_amount" in match.columns else 0.0
        else:
            cnt = 0
            amt = 0.0
        ordered_rows.append({"risk_category": cat, "transaction_count": cnt, "total_amount": amt})

    plot_df = pd.DataFrame(ordered_rows)
    total = int(plot_df["transaction_count"].sum())
    if total == 0:
        return _empty_fig("No scored transactions available yet")

    fig = go.Figure(
        data=[
            go.Pie(
                labels=plot_df["risk_category"],
                values=plot_df["transaction_count"],
                hole=0.65,
                sort=False,
                marker=dict(
                    colors=[RISK_COLORS[c] for c in plot_df["risk_category"]],
                    line=dict(color=BG_CARD, width=2.5),
                ),
                textinfo="label+percent",
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY, size=11),
                customdata=plot_df["total_amount"],
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Transactions: <b>%{value:,}</b> (%{percent})<br>"
                    "Volume: $%{customdata:,.2f}<extra></extra>"
                ),
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#94A3B8'>Total Scored</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=16, color=TEXT_PRIMARY),
    )
    return _apply_dark_theme(fig, title="Risk Level Distribution (NORMAL · SUSPECT · CRITICAL)", height=355)


def plot_fraud_by_type(by_type_df: pd.DataFrame) -> go.Figure:
    """Bar chart of suspicious transactions & rate by transaction type."""
    if by_type_df is None or by_type_df.empty:
        return _empty_fig("No transaction type breakdown available yet")

    df = by_type_df.sort_values("suspicious_transactions", ascending=False)
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["type"],
                y=df["suspicious_transactions"],
                text=[f"{int(v):,}" for v in df["suspicious_transactions"]],
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY, size=11),
                marker=dict(
                    color=df["fraud_rate"],
                    colorscale=[[0, PRIMARY_BLUE], [0.5, WARNING_AMBER], [1, CRITICAL_RED]],
                    showscale=True,
                    colorbar=dict(title="Rate", tickformat=".1%", tickfont=dict(color=TEXT_SECONDARY)),
                ),
                customdata=df[["total_transactions", "fraud_rate"]].to_numpy(),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Suspicious: %{y:,}<br>"
                    "Total Tx: %{customdata[0]:,}<br>"
                    "Rate: %{customdata[1]:.2%}<extra></extra>"
                ),
            )
        ]
    )
    return _apply_dark_theme(fig, title="Suspicious Transactions by Type", height=345)


def plot_score_distribution(scored_df: pd.DataFrame) -> go.Figure:
    """Histogram of fraud scores with NORMAL / SUSPECT / CRITICAL coloring and thresholds."""
    if scored_df is None or scored_df.empty or "fraud_score" not in scored_df.columns:
        return _empty_fig("No fraud score distribution available yet")

    df = scored_df.copy()
    color_col = None
    if "alert_level" in df.columns:
        df["risk_level"] = df["alert_level"].apply(_normalize_risk_label)
        color_col = "risk_level"

    fig = px.histogram(
        df,
        x="fraud_score",
        nbins=40,
        color=color_col,
        category_orders={"risk_level": ["NORMAL", "SUSPECT", "CRITICAL"]} if color_col else None,
        color_discrete_map=RISK_COLORS,
        labels={"fraud_score": "Fraud Probability Score", "count": "Transactions", "risk_level": "Risk"},
    )
    fig.add_vline(
        x=0.50,
        line_dash="dash",
        line_color=WARNING_AMBER,
        annotation_text="SUSPECT (0.50)",
        annotation_font_color=WARNING_AMBER,
    )
    fig.add_vline(
        x=0.85,
        line_dash="dash",
        line_color=CRITICAL_RED,
        annotation_text="CRITICAL (0.85)",
        annotation_font_color=CRITICAL_RED,
    )
    return _apply_dark_theme(fig, title="Fraud Score Distribution & Decision Thresholds", height=345)


def plot_suspicious_amounts_by_type(by_type_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of total suspicious financial exposure by transaction type."""
    if by_type_df is None or by_type_df.empty:
        return _empty_fig("No suspicious amount data available yet")

    df = by_type_df.sort_values("suspicious_amount", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["suspicious_amount"],
                y=df["type"],
                orientation="h",
                marker=dict(color=ACCENT_TEAL, opacity=0.88),
                text=[f"${v:,.0f}" for v in df["suspicious_amount"]],
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY, size=11),
                hovertemplate="<b>%{y}</b><br>Suspicious Exposure: $%{x:,.2f}<extra></extra>",
            )
        ]
    )
    _apply_dark_theme(fig, title="Suspicious Financial Exposure by Type ($)", height=345)
    fig.update_layout(showlegend=False)
    return fig


def plot_fraud_evolution_over_time(
    series_df: pd.DataFrame,
    granularity_label: str = "Event Windows",
) -> go.Figure:
    """Multi-point temporal evolution of fraud rate (%) and critical alerts."""
    if series_df is None or series_df.empty:
        return _empty_fig("No temporal fraud evolution available yet")

    df = series_df.sort_values("window_start").reset_index(drop=True)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["window_start"],
            y=df["fraud_rate"] * 100.0,
            name="Suspicious Rate (%)",
            mode="lines+markers",
            line=dict(color=WARNING_AMBER, width=2.5, shape="spline", smoothing=0.55),
            marker=dict(size=6, color=WARNING_AMBER, line=dict(color=BG_CARD, width=1.2)),
            fill="tozeroy",
            fillcolor="rgba(245, 158, 11, 0.13)",
            hovertemplate="<b>%{x}</b><br>Fraud Rate: <b>%{y:.2f}%</b><extra></extra>",
        )
    )
    if "critical_alerts" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["window_start"],
                y=df["critical_alerts"],
                name="Critical Alerts",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=CRITICAL_RED, width=2.0, dash="dot", shape="spline", smoothing=0.5),
                marker=dict(size=6, color=CRITICAL_RED, symbol="diamond"),
                hovertemplate="<b>%{x}</b><br>Critical Alerts: <b>%{y:,}</b><extra></extra>",
            )
        )
    _apply_dark_theme(
        fig,
        title=f"Fraud Rate & Critical Alert Evolution ({granularity_label})",
        height=345,
    )
    fig.update_layout(
        hovermode="x unified",
        yaxis=dict(title="Suspicious Rate (%)", gridcolor=GRID_COLOR, rangemode="tozero"),
        yaxis2=dict(title="Critical Alerts", overlaying="y", side="right", showgrid=False, rangemode="tozero"),
    )
    return fig


# =============================================================================
# ANOMALY DETECTION CHARTS (ISOLATION FOREST — TASK B1)
# =============================================================================
def plot_normal_vs_anomaly_donut(n_total: int, n_anomalies: int) -> go.Figure:
    """Donut chart showing Normal vs. Anomalous transaction counts."""
    if n_total <= 0:
        return _empty_fig("No Isolation Forest scoring counts available")

    n_normal = max(n_total - n_anomalies, 0)
    df = pd.DataFrame({"Status": ["NORMAL", "ANOMALOUS"], "Count": [n_normal, n_anomalies]})
    fig = px.pie(
        df,
        names="Status",
        values="Count",
        hole=0.65,
        color="Status",
        color_discrete_map={"NORMAL": PRIMARY_BLUE, "ANOMALOUS": CRITICAL_RED},
    )
    fig.update_traces(
        textposition="outside",
        textinfo="label+percent",
        marker=dict(line=dict(color=BG_CARD, width=2.5)),
        textfont=dict(color=TEXT_PRIMARY, size=11),
    )
    fig.add_annotation(
        text=f"<b>{n_anomalies:,}</b><br><span style='font-size:11px;color:#94A3B8'>Anomalies</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=16, color=TEXT_PRIMARY),
    )
    return _apply_dark_theme(fig, title="Normal vs. Anomalous Transactions", height=345)


def plot_anomaly_by_type(by_type_records: list[dict[str, Any]]) -> go.Figure:
    """Bar chart of Isolation Forest anomaly rate by transaction type."""
    if not by_type_records:
        return _empty_fig("No Isolation Forest breakdown by type available")

    df = pd.DataFrame(by_type_records).sort_values("anomaly_rate", ascending=False)
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["type"],
                y=df["anomaly_rate"] * 100.0,
                text=[f"{int(a):,} ({r*100:.2f}%)" for a, r in zip(df["anomalies"], df["anomaly_rate"])],
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY, size=11),
                marker=dict(
                    color=df["anomaly_rate"],
                    colorscale=[[0, PRIMARY_BLUE], [0.5, ACCENT_TEAL], [1, CRITICAL_RED]],
                ),
                hovertemplate="<b>%{x}</b><br>Anomaly Rate: %{y:.3f}%<extra></extra>",
            )
        ]
    )
    _apply_dark_theme(fig, title="Isolation Forest Anomaly Rate by Type (%)", height=345)
    fig.update_yaxes(title="Anomaly Rate (%)")
    return fig


def plot_anomaly_score_distribution(anomalies_df: pd.DataFrame) -> go.Figure:
    """Histogram of Isolation Forest anomaly scores for detected anomalous transactions."""
    if anomalies_df is None or anomalies_df.empty or "anomaly_score" not in anomalies_df.columns:
        return _empty_fig("No scored anomaly distribution available")

    fig = px.histogram(
        anomalies_df,
        x="anomaly_score",
        nbins=35,
        color="type" if "type" in anomalies_df.columns else None,
        color_discrete_sequence=[PRIMARY_BLUE, ACCENT_TEAL, WARNING_AMBER, CRITICAL_RED, "#8B5CF6"],
        labels={"anomaly_score": "Isolation Forest Anomaly Score (Higher = More Anomalous)"},
    )
    return _apply_dark_theme(fig, title="Anomaly Score Distribution (Detected Outliers)", height=345)


# =============================================================================
# MODEL & DRIFT MONITORING CHARTS (EVIDENTLY + SUPERVISED PERFORMANCE)
# =============================================================================
def plot_feature_drift_psi(drift_summary: dict[str, Any]) -> go.Figure:
    """Horizontal bar chart of Population Stability Index (PSI) per monitored feature."""
    features = drift_summary.get("data_drift", {}).get("features", {})
    if not features:
        return _empty_fig("No feature drift metrics available")

    rows = [
        {
            "feature": name,
            "psi": info.get("psi", 0.0),
            "status": "Drifted" if info.get("drift_detected") else "Stable",
        }
        for name, info in features.items()
    ]
    df = pd.DataFrame(rows).sort_values("psi", ascending=True)
    fig = px.bar(
        df,
        x="psi",
        y="feature",
        orientation="h",
        color="status",
        color_discrete_map={"Drifted": CRITICAL_RED, "Stable": ACCENT_TEAL},
        labels={"psi": "PSI Score", "feature": "Feature"},
    )
    fig.add_vline(
        x=0.20,
        line_dash="dash",
        line_color=WARNING_AMBER,
        annotation_text="PSI Alert (0.20)",
        annotation_font_color=WARNING_AMBER,
    )
    return _apply_dark_theme(fig, title="Feature Distribution Drift (PSI)", height=355)


def plot_type_drift_comparison(drift_summary: dict[str, Any]) -> go.Figure:
    """Grouped bar chart comparing reference vs. current transaction type shares."""
    dist = drift_summary.get("data_drift", {}).get("transaction_type_drift", {}).get("distribution", {})
    if not dist:
        return _empty_fig("No transaction type drift comparison available")

    rows = []
    for tx_type, vals in dist.items():
        rows.append({"type": tx_type, "split": "Reference (Train)", "share": vals.get("ref_share", 0.0) * 100.0})
        rows.append({"type": tx_type, "split": "Current (Prod/Test)", "share": vals.get("cur_share", 0.0) * 100.0})
    df = pd.DataFrame(rows)

    fig = px.bar(
        df,
        x="type",
        y="share",
        color="split",
        barmode="group",
        color_discrete_map={"Reference (Train)": PRIMARY_BLUE, "Current (Prod/Test)": ACCENT_TEAL},
        labels={"share": "Share (%)", "type": "Transaction Type"},
    )
    return _apply_dark_theme(fig, title="Transaction Type Mix: Reference vs. Current (%)", height=355)


def plot_confusion_matrix(cm_dict: dict[str, int]) -> go.Figure:
    """Dark enterprise heatmap for the real supervised confusion matrix (TN, FP, FN, TP)."""
    if not cm_dict:
        return _empty_fig("Confusion matrix requires labeled Gold predictions")

    z = [
        [cm_dict.get("tn", 0), cm_dict.get("fp", 0)],
        [cm_dict.get("fn", 0), cm_dict.get("tp", 0)],
    ]
    labels = [
        [f"TN<br><b>{z[0][0]:,}</b>", f"FP<br><b>{z[0][1]:,}</b>"],
        [f"FN<br><b>{z[1][0]:,}</b>", f"TP<br><b>{z[1][1]:,}</b>"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Legit (0)", "Predicted Fraud (1)"],
            y=["Actual Legit (0)", "Actual Fraud (1)"],
            text=labels,
            texttemplate="%{text}",
            textfont=dict(size=14, color=TEXT_PRIMARY),
            colorscale=[[0, "#0F172A"], [0.5, "#1D4ED8"], [1, ACCENT_TEAL]],
            showscale=False,
        )
    )
    _apply_dark_theme(fig, title="Supervised Confusion Matrix (Threshold >= 0.50)", height=330)
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_performance_over_time(
    evolution_df: pd.DataFrame,
    val_precision_ref: float | None = None,
    test_precision_ref: float | None = None,
    title: str = "Model Performance Evolution Over Time (%)",
) -> go.Figure:
    """Smooth spline line chart tracking Precision, Recall, and F1 across time windows.

    Preserves NaN gaps (never plots 0% for windows without labeled data) and optionally
    overlays Youssef's Val (91.6%) and Test (82.7%) CRITICAL precision reference lines.
    """
    if evolution_df is None or evolution_df.empty:
        return _empty_fig("Not enough time-windowed labeled predictions yet")

    x_col = "fenetre_debut" if "fenetre_debut" in evolution_df.columns else "window_start"
    rec_col = "rappel" if "rappel" in evolution_df.columns else "recall"
    df = evolution_df.sort_values(x_col).reset_index(drop=True)

    fig = go.Figure()
    for col, label, color in [
        ("precision", "Precision", PRIMARY_BLUE),
        (rec_col, "Recall", ACCENT_TEAL),
        ("f1", "F1-Score", WARNING_AMBER),
    ]:
        if col in df.columns:
            y_vals = pd.to_numeric(df[col], errors="coerce") * 100.0
            fig.add_trace(
                go.Scatter(
                    x=df[x_col],
                    y=y_vals,
                    name=label,
                    mode="lines+markers",
                    connectgaps=False,
                    line=dict(color=color, width=2.4, shape="spline", smoothing=0.45),
                    marker=dict(size=7, color=color, line=dict(color=BG_CARD, width=1.2)),
                    hovertemplate=f"<b>%{{x}}</b><br>{label}: <b>%{{y:.2f}}%</b><extra></extra>",
                )
            )

    if val_precision_ref is not None:
        fig.add_hline(
            y=val_precision_ref * 100.0,
            line_dash="dash",
            line_color=ACCENT_TEAL,
            annotation_text=f"Val Ref ({val_precision_ref*100:.1f}%)",
            annotation_font_color=ACCENT_TEAL,
            annotation_position="top left",
        )
    if test_precision_ref is not None:
        fig.add_hline(
            y=test_precision_ref * 100.0,
            line_dash="dot",
            line_color=WARNING_AMBER,
            annotation_text=f"Test Ref ({test_precision_ref*100:.1f}%)",
            annotation_font_color=WARNING_AMBER,
            annotation_position="bottom left",
        )

    _apply_dark_theme(fig, title=title, height=345)
    fig.update_layout(hovermode="x unified", yaxis=dict(range=[0, 105], title="Score (%)"))
    return fig


def plot_pending_vs_labeled_windows(metrics_df: pd.DataFrame) -> go.Figure:
    """Stacked bar chart showing labeled vs. 24h-pending transactions per time window."""
    if metrics_df is None or metrics_df.empty or "fenetre_debut" not in metrics_df.columns:
        return _empty_fig("No delayed-label window inventory available")

    # Deduplicate across SUSPECT/CRITICAL (transaction counts are identical on both rows)
    df = (
        metrics_df.sort_values("fenetre_debut")
        .drop_duplicates(subset=["fenetre_debut", "model_version", "origine"])
        .groupby("fenetre_debut", as_index=False)
        .agg(
            labeled=("transactions_etiquetees", "sum"),
            pending=("en_attente_label", "sum"),
            unknown=("sans_verite_terrain", "sum"),
        )
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["fenetre_debut"],
            y=df["labeled"],
            name="Labeled (Ground Truth Arrived)",
            marker=dict(color=ACCENT_TEAL, opacity=0.88),
        )
    )
    fig.add_trace(
        go.Bar(
            x=df["fenetre_debut"],
            y=df["pending"],
            name="Pending Label (24h Delay)",
            marker=dict(color=WARNING_AMBER, opacity=0.88),
        )
    )
    if df["unknown"].sum() > 0:
        fig.add_trace(
            go.Bar(
                x=df["fenetre_debut"],
                y=df["unknown"],
                name="No Ground Truth",
                marker=dict(color=TEXT_MUTED, opacity=0.7),
            )
        )
    _apply_dark_theme(fig, title="Label Availability & 24h Delay by Window", height=330)
    fig.update_layout(barmode="stack", hovermode="x unified", yaxis=dict(title="Transactions"))
    return fig


def plot_val_vs_test_benchmark(benchmarks: dict[str, Any]) -> go.Figure:
    """Grouped bar chart comparing Youssef's Model A Validation vs. Test benchmarks (%)."""
    if not benchmarks or not benchmarks.get("available"):
        return _empty_fig("Model benchmarks unavailable")

    auc_a = benchmarks.get("auc_pr", {}).get("A", {})
    rows = [
        {"metric": "AUC-PR", "split": "Validation", "value": float(auc_a.get("val", 0.0)) * 100.0},
        {"metric": "AUC-PR", "split": "Test", "value": float(auc_a.get("test", 0.0)) * 100.0},
        {"metric": "CRITICAL Precision", "split": "Validation", "value": benchmarks["critical_precision_val"] * 100.0},
        {"metric": "CRITICAL Precision", "split": "Test", "value": benchmarks["critical_precision_test"] * 100.0},
        {"metric": "CRITICAL Recall", "split": "Validation", "value": benchmarks["critical_recall_val"] * 100.0},
        {"metric": "CRITICAL Recall", "split": "Test", "value": benchmarks["critical_recall_test"] * 100.0},
        {"metric": "SUSPECT Precision", "split": "Validation", "value": benchmarks["suspect_precision_val"] * 100.0},
        {"metric": "SUSPECT Precision", "split": "Test", "value": benchmarks["suspect_precision_test"] * 100.0},
        {"metric": "SUSPECT Recall", "split": "Validation", "value": benchmarks["suspect_recall_val"] * 100.0},
        {"metric": "SUSPECT Recall", "split": "Test", "value": benchmarks["suspect_recall_test"] * 100.0},
    ]
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="metric",
        y="value",
        color="split",
        barmode="group",
        text_auto=".1f",
        color_discrete_map={"Validation": PRIMARY_BLUE, "Test": ACCENT_TEAL},
        labels={"value": "Score (%)", "metric": "Metric", "split": "Split"},
    )
    _apply_dark_theme(fig, title="Frozen Model A (XGBoost) — Validation vs. Test Reference (%)", height=340)
    fig.update_yaxes(range=[0, 108])
    return fig


# =============================================================================
# SHAP EXPLAINABILITY CHARTS (REUSING YOUSSEF'S REAL SHAP OUTPUTS)
# =============================================================================
def plot_shap_type_effect(type_eff_df: pd.DataFrame, model_key: str = "A") -> go.Figure:
    """Diverging bar chart of mean SHAP log-odds contribution per transaction type."""
    if type_eff_df is None or type_eff_df.empty:
        return _empty_fig("Transaction type SHAP impact unavailable")

    df = type_eff_df.sort_values("mean_shap_logodds", ascending=True)
    colors = [CRITICAL_RED if v >= 0 else ACCENT_TEAL for v in df["mean_shap_logodds"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["mean_shap_logodds"],
                y=df["type"],
                orientation="h",
                marker=dict(color=colors),
                text=[f"{v:+.2f}" for v in df["mean_shap_logodds"]],
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY, size=11),
                hovertemplate="<b>%{y}</b><br>Mean SHAP (log-odds): <b>%{x:+.3f}</b><extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.0, line_color=TEXT_MUTED, line_width=1.2)
    return _apply_dark_theme(
        fig,
        title=f"Mean SHAP Impact by Transaction Type — Model {model_key} (Log-Odds)",
        height=360,
    )
def plot_shap_global_importance(global_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of global mean |SHAP| feature importance."""
    if global_df is None or global_df.empty:
        return _empty_fig("Global SHAP importance unavailable")

    df = global_df.head(15).sort_values("mean_abs_shap", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["mean_abs_shap"],
                y=df["feature"],
                orientation="h",
                marker=dict(color=PRIMARY_BLUE),
                hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
            )
        ]
    )
    return _apply_dark_theme(fig, title="Global Feature Importance (Mean |SHAP|)", height=360)


def plot_shap_summary_distribution(local_explanations: dict[str, dict[str, Any]]) -> go.Figure:
    """Beeswarm-style strip plot of real per-transaction SHAP contributions across top features."""
    if not local_explanations:
        return _empty_fig("SHAP summary plot unavailable")

    rows = []
    for tx_id, entry in list(local_explanations.items())[:250]:
        sv = entry.get("shap_values", {})
        if isinstance(sv, dict):
            for feat, val in sv.items():
                try:
                    rows.append({"feature": feat, "shap_value": float(val), "tx": tx_id})
                except (TypeError, ValueError):
                    continue
    if not rows:
        return _empty_fig("No numeric SHAP values available")

    df = pd.DataFrame(rows)
    top_feats = df.groupby("feature")["shap_value"].apply(lambda s: s.abs().mean()).nlargest(12).index.tolist()
    df = df[df["feature"].isin(top_feats)]
    df["direction"] = np.where(df["shap_value"] >= 0, "Increases Fraud Risk (+)", "Decreases Fraud Risk (-)")

    fig = px.strip(
        df,
        x="shap_value",
        y="feature",
        color="direction",
        color_discrete_map={"Increases Fraud Risk (+)": CRITICAL_RED, "Decreases Fraud Risk (-)": ACCENT_TEAL},
        labels={"shap_value": "SHAP Impact on Fraud Log-Odds", "feature": "Feature"},
    )
    fig.add_vline(x=0.0, line_dash="dot", line_color=TEXT_MUTED)
    return _apply_dark_theme(fig, title="SHAP Summary Distribution Across Scored Alerts", height=360)


def plot_shap_local_waterfall(shap_values: dict[str, float], tx_id: str) -> go.Figure:
    """Diverging bar chart of positive (fraud risk) and negative (legit) SHAP contributions."""
    if not shap_values:
        return _empty_fig(f"No local SHAP explanation for {tx_id}")

    items = []
    for k, v in shap_values.items():
        try:
            items.append((str(k), float(v)))
        except (TypeError, ValueError):
            continue
    if not items:
        return _empty_fig(f"No numeric SHAP values for {tx_id}")

    df = pd.DataFrame(items, columns=["feature", "value"])
    df["abs_val"] = df["value"].abs()
    df = df.sort_values("abs_val", ascending=False).head(12).sort_values("value", ascending=True)
    colors = [CRITICAL_RED if v >= 0 else ACCENT_TEAL for v in df["value"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=df["value"],
                y=df["feature"],
                orientation="h",
                marker=dict(color=colors),
                text=[f"{v:+.4f}" for v in df["value"]],
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY, size=11),
            )
        ]
    )
    fig.add_vline(x=0.0, line_color=TEXT_MUTED, line_width=1.2)
    return _apply_dark_theme(
        fig,
        title=f"Local SHAP Feature Contributions — {tx_id} (Red: +Risk | Teal: -Risk)",
        height=360,
    )
