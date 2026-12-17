"""Page renderers for all 8 sections of the NEXORA — AI Fraud Intelligence Center."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from dashboard.charts import (
    PLOTLY_CONFIG,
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
from explainability.shap_visualization import explain_transaction_with_frozen_model
from dashboard.components import (
    delta_pill_html,
    fmt_currency,
    fmt_pct,
    render_alert_row,
    render_empty_state,
    render_intelligence_header,
    render_kpi_card,
    render_section_header,
    render_service_card,
    severity_badge,
)
from dashboard.data_loader import (
    check_services_health,
    load_alerts_data,
    load_anomaly_data,
    load_drift_data,
    load_gold_data,
    load_model_performance,
    load_shap_data,
)
from dashboard.theme import (
    ACCENT_TEAL,
    CRITICAL_RED,
    PRIMARY_BLUE,
    SUCCESS_GREEN,
    WARNING_AMBER,
)


# =============================================================================
# 1. OVERVIEW
# =============================================================================
def render_overview_page(suffix: str = "") -> None:
    gold = load_gold_data(suffix=suffix)
    alerts = load_alerts_data(limit=100)
    health = check_services_health(suffix=suffix)

    is_live = bool(gold["connected"] or health["kafka"]["status"] == "ONLINE")
    render_intelligence_header(
        page_title="NEXORA — AI Fraud Intelligence Center",
        subtitle="Real-Time Banking Fraud Detection & Risk Analytics",
        is_live=is_live,
        last_updated=gold["fetched_at"],
        icon="shield",
    )

    k = gold["global_kpis"]
    deltas = gold.get("kpi_deltas", {})
    has_gold = gold["connected"]

    # 6 Executive KPI Cards with real temporal variation badges (when >= 2 real windows exist)
    r1 = st.columns(3)
    with r1[0]:
        render_kpi_card(
            label="Total Transactions",
            value=f"{int(k.get('total_transactions', 0)):,}" if has_gold else "0",
            subtitle="Scored in Gold Lakehouse" if has_gold else "Waiting for pipeline ingestion",
            icon="credit-card",
            accent=PRIMARY_BLUE,
            delta_html=delta_pill_html(deltas.get("total_transactions")) if has_gold else "",
        )
    with r1[1]:
        n_susp = int(k.get("suspicious_transactions", 0)) if has_gold else alerts["stats"]["total_alerts"]
        n_crit = int(k.get("critical_alerts", 0)) if has_gold else alerts["stats"]["critical_alerts"]
        n_s = int(k.get("suspect_alerts", 0)) if has_gold else alerts["stats"]["suspect_alerts"]
        render_kpi_card(
            label="Fraud Alerts",
            value=f"{n_susp:,}",
            subtitle=f"{severity_badge('CRITICAL')} {n_crit:,} &nbsp; {severity_badge('SUSPECT')} {n_s:,}",
            icon="alert-triangle",
            accent=CRITICAL_RED,
            delta_html=delta_pill_html(deltas.get("fraud_alerts"), inverse_good=True) if has_gold else "",
        )
    with r1[2]:
        render_kpi_card(
            label="Fraud Rate",
            value=fmt_pct(k.get("fraud_rate"), decimals=3) if has_gold else "N/A",
            subtitle="Suspicious share (score >= 0.50)" if has_gold else "Requires Gold scored data",
            icon="trending-up",
            accent=WARNING_AMBER,
            delta_html=delta_pill_html(deltas.get("fraud_rate"), inverse_good=True) if has_gold else "",
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    r2 = st.columns(3)
    with r2[0]:
        susp_amt = fmt_currency(k.get("suspicious_amount")) if has_gold else "N/A"
        render_kpi_card(
            label="Transaction Volume",
            value=fmt_currency(k.get("total_amount")) if has_gold else "N/A",
            subtitle=f"Suspicious exposure: <b>{susp_amt}</b>" if has_gold else "No transaction volume yet",
            icon="dollar-sign",
            accent=ACCENT_TEAL,
            delta_html=delta_pill_html(deltas.get("total_amount")) if has_gold else "",
        )
    with r2[1]:
        tpm = float(k.get("tx_per_minute", 0.0)) if has_gold else 0.0
        tph = float(k.get("tx_per_hour", 0.0)) if has_gold else 0.0
        render_kpi_card(
            label="Throughput (Event Time)",
            value=f"{tpm:,.1f} tx/min" if has_gold else "0.0 tx/min",
            subtitle=f"{tph:,.0f} tx/hour across event windows" if has_gold else "Awaiting streaming batches",
            icon="zap",
            accent=PRIMARY_BLUE,
            delta_html=delta_pill_html(deltas.get("tx_per_minute")) if has_gold else "",
        )
    with r2[2]:
        cf = k.get("confirmed_frauds")
        cf_valid = has_gold and cf is not None and not pd.isna(cf)
        cfr = k.get("confirmed_fraud_rate")
        render_kpi_card(
            label="Confirmed Frauds",
            value=f"{int(cf):,}" if cf_valid else "Pending labels",
            subtitle=f"Confirmed rate: {fmt_pct(cfr, decimals=3)}" if cf_valid else "Ground truth reconciliation",
            icon="check-circle",
            accent=SUCCESS_GREEN if cf_valid else ACCENT_TEAL,
            delta_html=delta_pill_html(deltas.get("confirmed_frauds"), inverse_good=True) if cf_valid else "",
        )

    if not has_gold:
        render_empty_state(
            title="Gold Lakehouse Awaiting Live Pipeline Data",
            body_html=(
                "No scored transactions have been written to <code>s3://gold/scored_transactions</code> yet. "
                "To populate live KPIs and real multi-point time series, replay transactions and run Jobs 1–4:<br>"
                "<code>python -m producer.replay --burst --limit 2000 --inject-fraud-every 40</code><br>"
                "<code>docker exec spark python streaming/job1_kafka_to_bronze.py</code> → "
                "<code>job2_bronze_to_silver.py --once</code> → <code>job3_silver_to_gold.py --once</code> → "
                "<code>kpi/aggregations.py --once</code>"
            ),
            icon="database",
        )
    else:
        gran_label = gold.get("series_granularity", "Event Windows")
        render_section_header(
            "Real-Time Risk Telemetry",
            f"Adaptive multi-point time series ({gran_label}) & Risk Level Distribution",
            icon="activity",
        )
        c_left, c_right = st.columns([1.85, 1.0])
        with c_left:
            st.plotly_chart(
                plot_activity_over_time(gold["activity_series"], granularity_label=gran_label),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
        with c_right:
            st.plotly_chart(
                plot_severity_distribution(gold["by_severity"]),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    # Fraud Intelligence Live Feed (real alerts + real latest scored transactions)
    render_section_header(
        "Fraud Intelligence Live Feed",
        "Real-time stream of latest fraud alerts (`fraud.alerts`) and scored banking transactions (Gold)",
        icon="zap",
    )
    feed_mode = st.radio(
        "Feed View",
        ["All Live Events", "Fraud Alerts Only (SUSPECT / CRITICAL)", "Latest Scored Transactions"],
        horizontal=True,
        label_visibility="collapsed",
        key="ov_feed_mode",
    )

    adf = alerts["alerts_df"]
    scored_df = gold["scored"]
    feed_items: list[tuple[dict, str]] = []

    if feed_mode in {"All Live Events", "Fraud Alerts Only (SUSPECT / CRITICAL)"}:
        if not adf.empty:
            for _, r in adf.head(6 if feed_mode == "All Live Events" else 10).iterrows():
                feed_items.append((r.to_dict(), "KAFKA ALERT"))
        elif has_gold and not scored_df.empty:
            g_al = scored_df[scored_df["alert_level"].isin(["SUSPECT", "CRITICAL"])].sort_values(
                "fraud_score", ascending=False
            )
            for _, r in g_al.head(6 if feed_mode == "All Live Events" else 10).iterrows():
                feed_items.append((r.to_dict(), "GOLD ALERT"))

    if feed_mode in {"All Live Events", "Latest Scored Transactions"} and has_gold and not scored_df.empty:
        ts_col = "event_ts" if "event_ts" in scored_df.columns else ("scored_at" if "scored_at" in scored_df.columns else None)
        latest_tx = scored_df.sort_values(ts_col, ascending=False) if ts_col else scored_df
        seen_ids = {str(item[0].get("transaction_id")) for item in feed_items}
        limit_tx = 6 if feed_mode == "All Live Events" else 10
        added = 0
        for _, r in latest_tx.iterrows():
            tid = str(r.get("transaction_id"))
            if tid in seen_ids:
                continue
            feed_items.append((r.to_dict(), "GOLD STREAM"))
            seen_ids.add(tid)
            added += 1
            if added >= limit_tx:
                break

    if feed_items:
        for row_dict, tag in feed_items[:10]:
            render_alert_row(row_dict, source_tag=tag)
    else:
        render_empty_state(
            title="Live Feed Waiting for Incoming Events",
            body_html=(
                "No live transactions or alerts have arrived yet. Once <code>producer/replay.py</code> "
                "and Spark Jobs 1–3 run, real transactions and <code>SUSPECT</code>/<code>CRITICAL</code> alerts "
                "will stream directly into this feed."
            ),
            icon="zap",
        )

    # Platform Services Status Strip (Kafka, Spark, MinIO, MLflow)
    render_section_header(
        "Core Infrastructure Health",
        "Real live status of Kafka/Redpanda, Spark & Delta Lake, MinIO S3, and MLflow",
        icon="server",
    )
    sc = st.columns(4)
    for col, key, icon in zip(
        sc,
        ["kafka", "spark", "minio", "mlflow"],
        ["zap", "layers", "database", "cpu"],
    ):
        svc = health[key]
        with col:
            render_service_card(
                name=svc["name"],
                status=svc["status"],
                endpoint=svc["endpoint"],
                detail=svc["detail"],
                latency_ms=svc.get("latency_ms"),
                icon=icon,
            )


# =============================================================================
# 2. TRANSACTION MONITORING (SEARCH + FILTERS + PAGINATION)
# =============================================================================
def render_transaction_monitoring_page(suffix: str = "") -> None:
    gold = load_gold_data(suffix=suffix)
    render_intelligence_header(
        page_title="NEXORA — Transaction Monitoring",
        subtitle="Real-Time Scored Transaction Explorer with Multi-Criteria Filtering & Pagination",
        is_live=gold["connected"],
        last_updated=gold["fetched_at"],
        icon="credit-card",
    )

    scored = gold["scored"]
    if scored.empty:
        render_empty_state(
            title="No Scored Transactions Available",
            body_html="Run the Kafka producer and Spark Jobs 1–3 to populate <code>s3://gold/scored_transactions</code>.",
            icon="credit-card",
        )
        return

    f1, f2, f3, f4 = st.columns([1.8, 1.0, 1.0, 1.0])
    search_q = f1.text_input("Search Transaction ID or Account", placeholder="TX05408227 or C6142...", key="tx_search")
    sev_filter = f2.selectbox("Risk Level", ["ALL", "CRITICAL", "SUSPECT", "NORMAL"], key="tx_sev")
    type_opts = ["ALL"] + sorted(scored["type"].dropna().unique().tolist())
    type_filter = f3.selectbox("Transaction Type", type_opts, key="tx_type")
    sort_choice = f4.selectbox(
        "Sort By",
        ["Latest Event", "Highest Fraud Score", "Highest Amount", "Lowest Amount"],
        key="tx_sort",
    )

    view = scored.copy()
    if "alert_level" in view.columns:
        view["alert_level"] = view["alert_level"].replace({"OK": "NORMAL"})

    if search_q.strip():
        q = search_q.strip().lower()
        mask = view["transaction_id"].astype(str).str.lower().str.contains(q, na=False)
        if "account_orig" in view.columns:
            mask |= view["account_orig"].astype(str).str.lower().str.contains(q, na=False)
        if "account_dest" in view.columns:
            mask |= view["account_dest"].astype(str).str.lower().str.contains(q, na=False)
        view = view[mask]

    if sev_filter != "ALL":
        view = view[view["alert_level"] == sev_filter]
    if type_filter != "ALL":
        view = view[view["type"] == type_filter]

    if sort_choice == "Highest Fraud Score" and "fraud_score" in view.columns:
        view = view.sort_values("fraud_score", ascending=False)
    elif sort_choice == "Highest Amount" and "amount" in view.columns:
        view = view.sort_values("amount", ascending=False)
    elif sort_choice == "Lowest Amount" and "amount" in view.columns:
        view = view.sort_values("amount", ascending=True)
    else:
        ts_col = "event_ts" if "event_ts" in view.columns else ("scored_at" if "scored_at" in view.columns else None)
        if ts_col:
            view = view.sort_values(ts_col, ascending=False)

    total_rows = len(view)
    if total_rows == 0:
        st.info("No transactions match the active filters.")
        return

    p1, p2, p3 = st.columns([1.2, 1.0, 2.2])
    page_size = p1.selectbox("Rows per page", [25, 50, 100, 250], index=1, key="tx_page_size")
    total_pages = max(1, math.ceil(total_rows / page_size))
    page_num = p2.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1, key="tx_page_num")
    start_idx = (int(page_num) - 1) * page_size
    end_idx = min(start_idx + page_size, total_rows)
    p3.markdown(
        f"<div style='padding-top:28px;text-align:right;font-size:0.82rem;color:#94A3B8;'>"
        f"Showing <b>{start_idx + 1:,}–{end_idx:,}</b> of <b>{total_rows:,}</b> matching transactions "
        f"(Page {int(page_num)} / {total_pages})</div>",
        unsafe_allow_html=True,
    )

    display_cols = [
        c
        for c in [
            "transaction_id",
            "event_ts",
            "type",
            "amount",
            "fraud_score",
            "alert_level",
            "account_orig",
            "account_dest",
            "model_version",
        ]
        if c in view.columns
    ]
    st.dataframe(
        view[display_cols].iloc[start_idx:end_idx],
        use_container_width=True,
        hide_index=True,
        height=540,
        column_config={
            "transaction_id": st.column_config.TextColumn("Transaction ID"),
            "event_ts": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm:ss"),
            "type": st.column_config.TextColumn("Transaction Type"),
            "amount": st.column_config.NumberColumn("Amount", format="$%,.2f"),
            "fraud_score": st.column_config.ProgressColumn(
                "Fraud Score", min_value=0.0, max_value=1.0, format="%.4f"
            ),
            "alert_level": st.column_config.TextColumn("Alert Level"),
            "account_orig": st.column_config.TextColumn("Origin Account"),
            "account_dest": st.column_config.TextColumn("Destination Account"),
            "model_version": st.column_config.TextColumn("Model Version"),
        },
    )


# =============================================================================
# 3. FRAUD ALERTS CENTER
# =============================================================================
def render_fraud_alerts_page(suffix: str = "") -> None:
    gold = load_gold_data(suffix=suffix)
    all_alerts = load_alerts_data(limit=1000)
    stats = all_alerts["stats"]

    render_intelligence_header(
        page_title="NEXORA — Fraud Alerts Command Center",
        subtitle="Real-Time SUSPECT (>= 0.50) & CRITICAL (>= 0.85) Alert Triage from Kafka `fraud.alerts`",
        is_live=all_alerts["available"],
        last_updated=gold["fetched_at"],
        icon="alert-triangle",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Alerts", f"{stats['total_alerts']:,}", "Deduplicated in SQLite WAL", "alert-triangle", PRIMARY_BLUE)
    with c2:
        render_kpi_card("CRITICAL Alerts", f"{stats['critical_alerts']:,}", "Fraud score >= 0.85", "shield", CRITICAL_RED)
    with c3:
        render_kpi_card("SUSPECT Alerts", f"{stats['suspect_alerts']:,}", "0.50 <= score < 0.85", "activity", WARNING_AMBER)
    with c4:
        render_kpi_card("Malformed Rejected", f"{stats['malformed_messages']:,}", "Quarantined payloads", "info", ACCENT_TEAL)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns([1.4, 1.0, 1.0, 1.0])
    search_id = f1.text_input("Search Alert Transaction ID", placeholder="TX... or INJ...", key="al_search")
    sev = f2.selectbox("Severity", ["ALL", "CRITICAL", "SUSPECT"], key="al_sev")
    tx_t = f3.selectbox("Transaction Type", ["ALL", "TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"], key="al_type")
    sort_by = f4.selectbox("Sort By", ["received_at", "fraud_score", "amount", "event_time"], key="al_sort")

    data = load_alerts_data(limit=1000, alert_level=sev, tx_type=tx_t)
    if not data["available"]:
        render_empty_state(
            title="Alert Consumer Store Not Initialized",
            body_html="Start the Kafka alert consumer: <code>python -m alerts.consumer</code> (or <code>docker compose up -d alert-consumer</code>).",
            icon="alert-triangle",
        )
        return

    adf = data["alerts_df"]
    if not adf.empty and search_id.strip():
        adf = adf[adf["transaction_id"].astype(str).str.contains(search_id.strip(), case=False, na=False)]

    if adf.empty:
        render_empty_state(
            title="No Matching Fraud Alerts",
            body_html="The consumer is connected and listening on <code>fraud.alerts</code>. No alerts match the active filters yet.",
            icon="shield",
        )
        return

    adf = adf.sort_values(sort_by, ascending=False)

    render_section_header("Live Priority Alert Feed", f"Showing top {min(len(adf), 8)} alerts by {sort_by}", icon="zap")
    for _, row in adf.head(8).iterrows():
        render_alert_row(row.to_dict(), source_tag="KAFKA ALERT")

    render_section_header("Complete Alert History", f"{len(adf):,} stored alerts", icon="clock")
    cols = [
        c
        for c in [
            "transaction_id",
            "alert_level",
            "fraud_score",
            "amount",
            "type",
            "event_time",
            "received_at",
            "account_orig",
            "account_dest",
            "model_version",
        ]
        if c in adf.columns
    ]
    st.dataframe(
        adf[cols],
        use_container_width=True,
        hide_index=True,
        height=420,
        column_config={
            "amount": st.column_config.NumberColumn("Amount", format="$%,.2f"),
            "fraud_score": st.column_config.ProgressColumn(
                "Fraud Score", min_value=0.0, max_value=1.0, format="%.4f"
            ),
        },
    )


# =============================================================================
# 4. FRAUD ANALYTICS
# =============================================================================
def render_fraud_analytics_page(suffix: str = "") -> None:
    gold = load_gold_data(suffix=suffix)
    render_intelligence_header(
        page_title="NEXORA — Fraud Analytics",
        subtitle="Risk Breakdown by Transaction Type, Score Distribution, Financial Exposure & Temporal Trends",
        is_live=gold["connected"],
        last_updated=gold["fetched_at"],
        icon="bar-chart-3",
    )

    if not gold["connected"]:
        render_empty_state(
            title="Analytics Waiting for Gold Data",
            body_html="Charts will automatically render once <code>s3://gold/scored_transactions</code> contains scored transactions.",
            icon="bar-chart-3",
        )
        return

    gran_label = gold.get("series_granularity", "Event Windows")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.plotly_chart(plot_fraud_by_type(gold["by_type"]), use_container_width=True, config=PLOTLY_CONFIG)
    with r1c2:
        st.plotly_chart(plot_suspicious_amounts_by_type(gold["by_type"]), use_container_width=True, config=PLOTLY_CONFIG)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.plotly_chart(plot_score_distribution(gold["scored"]), use_container_width=True, config=PLOTLY_CONFIG)
    with r2c2:
        st.plotly_chart(
            plot_fraud_evolution_over_time(gold["activity_series"], granularity_label=gran_label),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    if not gold["by_type"].empty:
        render_section_header("Exposure & Risk Breakdown by Transaction Type", "Aggregated from Gold tables", icon="layers")
        st.dataframe(
            gold["by_type"],
            use_container_width=True,
            hide_index=True,
            column_config={
                "fraud_rate": st.column_config.NumberColumn("Suspicious Rate", format="%.4f"),
                "total_amount": st.column_config.NumberColumn("Total Volume", format="$%,.2f"),
                "suspicious_amount": st.column_config.NumberColumn("Suspicious Amount", format="$%,.2f"),
            },
        )


# =============================================================================
# 5. ANOMALY DETECTION (ISOLATION FOREST — TASK B1)
# =============================================================================
def render_anomaly_detection_page() -> None:
    anom = load_anomaly_data()
    ts = (anom["summary"] or {}).get("scored_at") or (anom["metrics"] or {}).get("evaluated_at") or "Not evaluated"

    render_intelligence_header(
        page_title="NEXORA — Unsupervised Anomaly Detection",
        subtitle="Isolation Forest Statistical Outlier Surveillance (Task B1 · Complementary Signal, Not Confirmed Fraud)",
        is_live=anom["available"],
        last_updated=str(ts),
        icon="radar",
    )

    if not anom["available"]:
        render_empty_state(
            title="Isolation Forest Artifacts Not Found",
            body_html=(
                "Train and score the Isolation Forest model using:<br>"
                "<code>python -m anomaly_detection.train --sample 100000 --eval-sample 50000</code><br>"
                "<code>python -m anomaly_detection.predict --limit 50000</code>"
            ),
            icon="radar",
        )
        return

    m = anom["metrics"] or {}
    s = anom["summary"] or {}
    eval_n = int(s.get("n_evaluated", m.get("n_evaluated", 0)))
    eval_anom = int(s.get("n_anomalies", m.get("n_anomalies", 0)))
    eval_norm = max(eval_n - eval_anom, 0)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Evaluated Tx (Test)", f"{eval_n:,}", f"Normal: {eval_norm:,}", "database", PRIMARY_BLUE)
    with k2:
        render_kpi_card("Detected Anomalies", f"{eval_anom:,}", f"Rate: {fmt_pct(s.get('anomaly_rate', m.get('anomaly_rate')), 3)}", "radar", CRITICAL_RED)
    with k3:
        mean_sc = s.get("mean_anomaly_score", m.get("mean_anomaly_score", 0.0))
        render_kpi_card("Mean Anomaly Score", f"{float(mean_sc):.4f}", "Higher = more anomalous", "activity", ACCENT_TEAL)
    with k4:
        p95_sc = s.get("p95_anomaly_score", m.get("p95_anomaly_score", 0.0))
        render_kpi_card("P95 Anomaly Score", f"{float(p95_sc):.4f}", "95th percentile cutoff", "trending-up", WARNING_AMBER)
    with k5:
        auc_roc = m.get("auc_roc_vs_fraud")
        render_kpi_card(
            "Val AUC-ROC vs Fraud",
            f"{auc_roc:.4f}" if auc_roc is not None else "N/A",
            f"Precision: {fmt_pct(m.get('precision_vs_fraud'), 1)} | Recall: {fmt_pct(m.get('recall_vs_fraud'), 1)}",
            "check-circle",
            SUCCESS_GREEN,
        )

    st.markdown(
        """
        <div class="panel-card" style="border-left:3px solid #14B8A6;margin-top:0.9rem;">
            <span style="font-size:0.83rem;color:#CBD5E1;">
                <b style="color:#2DD4BF;">Governance Note:</b> Isolation Forest is trained <b>strictly unsupervised</b> on 16 numerical & behavioral features.
                A flagged anomaly represents a rare statistical deviation and must <b>not</b> be treated automatically as confirmed fraud.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.0, 1.3])
    with c1:
        st.plotly_chart(plot_normal_vs_anomaly_donut(eval_n, eval_anom), use_container_width=True, config=PLOTLY_CONFIG)
    with c2:
        st.plotly_chart(plot_anomaly_by_type(s.get("by_type", [])), use_container_width=True, config=PLOTLY_CONFIG)

    anom_df = anom["anomalies_df"]
    if not anom_df.empty:
        st.plotly_chart(plot_anomaly_score_distribution(anom_df), use_container_width=True, config=PLOTLY_CONFIG)

        render_section_header("Detected Anomalous Transactions", f"Top {len(anom_df):,} outliers ranked by Anomaly Score", icon="alert-triangle")
        af1, af2 = st.columns([1.6, 1.0])
        a_search = af1.text_input("Search Anomaly Transaction ID", placeholder="TX...", key="anom_search")
        a_types = ["ALL"] + sorted(anom_df["type"].dropna().unique().tolist()) if "type" in anom_df.columns else ["ALL"]
        a_type = af2.selectbox("Filter by Type", a_types, key="anom_type")

        aview = anom_df.copy()
        if a_search.strip() and "transaction_id" in aview.columns:
            aview = aview[aview["transaction_id"].astype(str).str.contains(a_search.strip(), case=False, na=False)]
        if a_type != "ALL" and "type" in aview.columns:
            aview = aview[aview["type"] == a_type]

        st.dataframe(
            aview.head(200),
            use_container_width=True,
            hide_index=True,
            height=420,
            column_config={
                "amount": st.column_config.NumberColumn("Amount", format="$%,.2f"),
                "anomaly_score": st.column_config.NumberColumn("Anomaly Score", format="%.4f"),
            },
        )


# =============================================================================
# 6. MODEL & DRIFT MONITORING (EVIDENTLY B3 + REAL SUPERVISED METRICS)
# =============================================================================
def render_model_drift_page(suffix: str = "") -> None:
    drift = load_drift_data()
    perf = load_model_performance(suffix=suffix)
    ts = (drift["summary"] or {}).get("generated_at") or "Not generated"

    render_intelligence_header(
        page_title="NEXORA — Model & Drift Monitoring",
        subtitle="Evidently Input Data Drift, Data Quality & Real Ground-Truth Model Performance Tracking",
        is_live=drift["available"] or perf["available"],
        last_updated=str(ts),
        icon="activity",
    )

    render_section_header("1. Evidently Data Drift & Data Quality (Task B3)", "Reference (train.parquet) vs. Current Production/Test", icon="radar")
    if not drift["available"]:
        render_empty_state(
            title="No Evidently Drift Report Generated Yet",
            body_html="Generate the real drift report via: <code>python -m monitoring.evidently_reports --sample 50000</code>",
            icon="activity",
        )
    else:
        ds = drift["summary"]
        dd = ds.get("data_drift", {})
        cd = ds.get("concept_drift", {})
        ev = ds.get("evidently", {})
        dq_cur = ds.get("data_quality", {}).get("current", {})

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            drifted = bool(dd.get("dataset_drift_detected"))
            render_kpi_card(
                "Data Drift Status",
                "DRIFT DETECTED" if drifted else "STABLE",
                f"Evidently: {ev.get('status', 'ready')}",
                "activity",
                CRITICAL_RED if drifted else SUCCESS_GREEN,
            )
        with d2:
            render_kpi_card(
                "Drifted Features",
                f"{len(dd.get('drifted_features', []))} / {dd.get('n_features_checked', 0)}",
                f"Drift share: {fmt_pct(dd.get('drift_share', 0.0), 1)}",
                "bar-chart-3",
                WARNING_AMBER if dd.get("drifted_features") else ACCENT_TEAL,
            )
        with d3:
            tvd = dd.get("transaction_type_drift", {}).get("tvd", 0.0)
            render_kpi_card(
                "Type Mix Shift (TVD)",
                f"{tvd:.4f}",
                "Alert threshold >= 0.10",
                "layers",
                CRITICAL_RED if tvd >= 0.10 else PRIMARY_BLUE,
            )
        with d4:
            cd_val = "PENDING" if not cd.get("evaluated") else ("TARGET SHIFT" if cd.get("detected") else "STABLE")
            render_kpi_card(
                "Concept / Target Drift",
                cd_val,
                f"Status: {cd.get('status', 'n/a')}",
                "shield",
                WARNING_AMBER if cd.get("detected") else ACCENT_TEAL,
            )

        st.markdown(
            f"""
            <div class="panel-card" style="border-left:3px solid #3B82F6;margin-top:0.9rem;">
                <div style="font-size:0.83rem;color:#CBD5E1;line-height:1.5;">
                    <b style="color:#60A5FA;">Methodological Distinction:</b>
                    <b>Data Drift</b> tracks feature distribution shift <i>P(X)</i>.
                    <b>Concept Drift</b> requires confirmed labels <i>P(Y|X)</i> and is never inferred from feature drift alone.
                    Current Data Quality ({dq_cur.get('row_count', 0):,} rows):
                    <b>{dq_cur.get('duplicate_transaction_ids', 0)}</b> duplicates ·
                    <b>{dq_cur.get('negative_amounts', 0)}</b> negative amounts ·
                    <b>{dq_cur.get('unknown_types', 0)}</b> unknown types.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        dc1, dc2 = st.columns(2)
        with dc1:
            st.plotly_chart(plot_feature_drift_psi(ds), use_container_width=True, config=PLOTLY_CONFIG)
        with dc2:
            st.plotly_chart(plot_type_drift_comparison(ds), use_container_width=True, config=PLOTLY_CONFIG)

        if drift["html_content"]:
            with st.expander("Open Full Interactive Evidently HTML Report", expanded=False):
                components.html(drift["html_content"], height=720, scrolling=True)

    render_section_header(
        "2. Supervised Model Performance Monitoring Over Time (Task B4)",
        "Delayed-label evaluation (24h simulated delay), Val/Test benchmarks & degradation warnings",
        icon="trending-up",
    )
    bm = perf.get("benchmarks", {})
    sim_24h = perf.get("simulation_24h", pd.DataFrame())
    live_24h = perf.get("live_windows_24h", pd.DataFrame())
    live_sum = perf.get("live_summary", {})

    # Top benchmark & threshold KPI strip (real frozen XGBoost Model A from Youssef)
    if bm.get("available"):
        auc_a = bm.get("auc_pr", {}).get("A", {})
        auc_b = bm.get("auc_pr", {}).get("B", {})
        seuils_a = bm.get("thresholds_model_a", {"SUSPECT": 0.645, "CRITICAL": 0.939})
        b1, b2, b3, b4, b5 = st.columns(5)
        with b1:
            render_kpi_card(
                "Model A AUC-PR (Test)",
                f"{float(auc_a.get('test', 0.0)):.4f}",
                f"Val: {float(auc_a.get('val', 0.0)):.4f} · Model B Test: {float(auc_b.get('test', 0.0)):.4f}",
                "trending-up",
                PRIMARY_BLUE,
            )
        with b2:
            render_kpi_card(
                "CRITICAL Precision Ref",
                fmt_pct(bm["critical_precision_test"], 2),
                f"Val ref: {fmt_pct(bm['critical_precision_val'], 2)} (threshold >= {seuils_a['CRITICAL']})",
                "check-circle",
                SUCCESS_GREEN,
            )
        with b3:
            render_kpi_card(
                "CRITICAL Recall Ref",
                fmt_pct(bm["critical_recall_test"], 2),
                f"Val ref: {fmt_pct(bm['critical_recall_val'], 2)}",
                "radar",
                ACCENT_TEAL,
            )
        with b4:
            render_kpi_card(
                "SUSPECT Precision Ref",
                fmt_pct(bm["suspect_precision_test"], 2),
                f"Val ref: {fmt_pct(bm['suspect_precision_val'], 2)} (threshold >= {seuils_a['SUSPECT']})",
                "activity",
                WARNING_AMBER,
            )
        with b5:
            live_status_val = f"{live_sum.get('n_labeled', 0):,} tx" if perf.get("live_available") else "Standby"
            render_kpi_card(
                "Live Gold Eval Source",
                live_status_val,
                f"Source: {perf.get('live_source', 'none')}",
                "database",
                PRIMARY_BLUE if perf.get("live_available") else WARNING_AMBER,
            )
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Select between Live Production `model_metrics` and Youssef's 24h Val Simulation Reference
    source_options = []
    if perf.get("live_available") and not live_24h.empty:
        source_options.append("Live Production (Gold + 24h Delayed Labels)")
    if not sim_24h.empty:
        source_options.append("Reference 24h Delayed-Label Simulation (Youssef Val)")

    if not source_options:
        render_empty_state(
            title="Real Model Performance Metrics Pending Scored Gold Data",
            body_html=(
                f"{perf.get('reason', 'Unavailable')}<br><br>"
                "Metrics (Precision, Recall, F1-Score, AUC-PR, Confusion Matrix) are calculated strictly by joining "
                "real scored predictions in <code>s3://gold/scored_transactions</code> with confirmed labels in "
                "<code>data/processed/ground_truth.parquet</code> (24h simulated delay)."
            ),
            icon="trending-up",
        )
    else:
        ctrl1, ctrl2, ctrl3 = st.columns([1.8, 1.0, 1.0])
        chosen_src = ctrl1.selectbox("Monitoring Data Source", source_options, key="b4_source")
        chosen_level = ctrl2.selectbox("Alert Level (Non-Additive)", ["CRITICAL", "SUSPECT"], key="b4_level")
        include_fallback = ctrl3.selectbox("Model Scope", ["ML Model Only (est_fallback=False)", "Fallback Rules Only"], key="b4_fb")

        is_sim = chosen_src.startswith("Reference")
        active_df = sim_24h.copy() if is_sim else live_24h.copy()
        active_warnings = perf.get("simulation_warnings", []) if is_sim else perf.get("live_warnings", [])

        if is_sim:
            st.markdown(
                """
                <div class="panel-card" style="border-left:3px solid #F59E0B;margin-top:0.4rem;">
                    <span style="font-size:0.83rem;color:#CBD5E1;">
                        <b style="color:#FBBF24;">Reference Simulation View:</b> Displaying Youssef's 24h delayed-label
                        <code>model_metrics</code> simulation (<code>ml/reports/model_metrics_simulation.json</code>, Val split).
                        Live production metrics from <code>s3://gold/model_metrics</code> or <code>scored_transactions</code>
                        appear automatically once Gold contains scored data.
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Render structured degradation & label-delay monitoring warnings
        for w in active_warnings:
            border_c = CRITICAL_RED if w["severity"] == "CRITICAL" else (WARNING_AMBER if w["severity"] == "WARNING" else PRIMARY_BLUE)
            st.markdown(
                f"""
                <div class="panel-card" style="border-left:3px solid {border_c};padding:0.75rem 1rem;margin-bottom:0.55rem;">
                    <div style="font-size:0.84rem;font-weight:600;color:#F1F5F9;">
                        {severity_badge(w['severity'])} &nbsp; {w['title']}
                    </div>
                    <div style="font-size:0.80rem;color:#94A3B8;margin-top:4px;">{w['message']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Filter cleanly by fallback flag, flux origin, and level (CRITICAL vs SUSPECT never summed)
        filt = active_df.copy()
        if "est_fallback" in filt.columns:
            want_fb = include_fallback.startswith("Fallback")
            filt = filt[filt["est_fallback"] == want_fb]
        if "origine" in filt.columns and (filt["origine"] == "flux").any():
            filt = filt[filt["origine"] == "flux"]
        filt_lvl = filt[filt["niveau"] == chosen_level].sort_values("fenetre_debut") if "niveau" in filt.columns else filt

        val_ref = bm.get("critical_precision_val") if chosen_level == "CRITICAL" else bm.get("suspect_precision_val")
        test_ref = bm.get("critical_precision_test") if chosen_level == "CRITICAL" else bm.get("suspect_precision_test")

        mc1, mc2 = st.columns([1.35, 1.0])
        with mc1:
            st.plotly_chart(
                plot_performance_over_time(
                    filt_lvl,
                    val_precision_ref=val_ref if not include_fallback.startswith("Fallback") else None,
                    test_precision_ref=test_ref if not include_fallback.startswith("Fallback") else None,
                    title=f"{chosen_level} Precision / Recall / F1 Over 24h Windows (%)",
                ),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
        with mc2:
            st.plotly_chart(
                plot_pending_vs_labeled_windows(filt),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

        # Confusion Matrix + Val vs Test official comparison
        bm_c1, bm_c2 = st.columns([1.0, 1.35])
        with bm_c1:
            cm_data = (
                live_sum.get("confusion_matrix")
                if (not is_sim and live_sum.get("confusion_matrix"))
                else (
                    bm.get("test_confusion_critical")
                    if chosen_level == "CRITICAL"
                    else bm.get("test_confusion_suspect")
                )
            )
            st.plotly_chart(plot_confusion_matrix(cm_data or {}), use_container_width=True, config=PLOTLY_CONFIG)
        with bm_c2:
            st.plotly_chart(plot_val_vs_test_benchmark(bm), use_container_width=True, config=PLOTLY_CONFIG)

        with st.expander(f"Detailed 24h Window Table ({chosen_level} · NULL precision = no labeled alerts yet)", expanded=False):
            show_cols = [
                c
                for c in [
                    "fenetre_debut",
                    "model_version",
                    "origine",
                    "niveau",
                    "transactions",
                    "transactions_etiquetees",
                    "en_attente_label",
                    "alertes",
                    "vrais_positifs",
                    "faux_positifs",
                    "faux_negatifs",
                    "precision",
                    "rappel",
                    "f1",
                    "fpr",
                ]
                if c in filt_lvl.columns
            ]
            st.dataframe(filt_lvl[show_cols], use_container_width=True, hide_index=True)


# =============================================================================
# 7. SHAP EXPLAINABILITY (TASK B2 — INTEGRATED WITH YOUSSEF'S REAL OUTPUTS)
# =============================================================================
def render_shap_explainability_page(suffix: str = "") -> None:
    shap_data = load_shap_data(suffix=suffix)
    gold = load_gold_data(suffix=suffix)
    alerts = load_alerts_data(limit=200)

    render_intelligence_header(
        page_title="NEXORA — SHAP Explainability",
        subtitle="Global Feature Importance, Type Risk Attribution & Per-Transaction TreeSHAP Explanations (Task B2)",
        is_live=shap_data["available"],
        last_updated=gold["fetched_at"],
        icon="cpu",
    )

    if not shap_data["available"]:
        render_empty_state(
            title="SHAP Explainability Artifacts Not Found",
            body_html=(
                "Expected Youssef's SHAP outputs in <code>ml/reports/shap_resultats.json</code> "
                "and <code>ml/reports/shap_exemples_A.json</code> (generated via <code>python -m ml.src.explain</code>)."
            ),
            icon="cpu",
        )
        return

    res = shap_data.get("shap_results") or {}
    model_choice = st.radio(
        "Explainability Model Scope",
        ["Model A — Production Stateless XGBoost (3 Grouped Features)", "Model B — Rolling Windows 1h/24h XGBoost (14 Features)"],
        horizontal=True,
        key="shap_model_choice",
    )
    m_key = "A" if model_choice.startswith("Model A") else "B"
    m_meta = res.get("modeles", {}).get(m_key, {})
    add = m_meta.get("additivite", {})
    ech = m_meta.get("echantillon", {})

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        bv = m_meta.get("valeur_base_logodds")
        render_kpi_card(
            f"Base Value (Model {m_key})",
            f"{bv:.4f}" if bv is not None else "N/A",
            "Expected log-odds prior",
            "cpu",
            PRIMARY_BLUE,
        )
    with k2:
        gap = add.get("ecart_max_logodds")
        render_kpi_card(
            "TreeSHAP Additivity Gap",
            f"{gap:.2e}" if gap is not None else "N/A",
            "Exactness check (tol < 1e-4)",
            "check-circle",
            SUCCESS_GREEN,
        )
    with k3:
        render_kpi_card(
            "Validation Sample Size",
            f"{int(ech.get('lignes', 0)):,}",
            f"{int(ech.get('fraudes', 0)):,} frauds ({float(ech.get('part_fraude', 0.0))*100:.1f}% stratified)",
            "database",
            ACCENT_TEAL,
        )
    with k4:
        render_kpi_card(
            "Local Explanations Ready",
            f"{len(shap_data['local_explanations']):,}",
            "Youssef Val cases + live alerts",
            "shield",
            WARNING_AMBER,
        )

    st.markdown(
        """
        <div class="panel-card" style="border-left:3px solid #3B82F6;margin-top:0.8rem;">
            <span style="font-size:0.83rem;color:#CBD5E1;line-height:1.5;">
                <b style="color:#60A5FA;">SHAP Interpretation & Sampling Note (Youssef's Contract):</b>
                SHAP values are expressed in <b>log-odds</b> (<code>base_value + sum(SHAP) = log-odds</code>,
                <code>score = sigmoid(log-odds)</code>). Global importances were computed on a stratified validation sample
                (~10% fraud vs 0.059% real flux) and describe <b>how the model computes its score</b>, not causal fraud root causes.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Global Feature Importance + Transaction Type SHAP Impact
    g_df = shap_data["global_importance_A"] if m_key == "A" else shap_data["global_importance_B"]
    t_df = shap_data["type_effect_A"] if m_key == "A" else shap_data["type_effect_B"]

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_shap_global_importance(g_df), use_container_width=True, config=PLOTLY_CONFIG)
    with c2:
        st.plotly_chart(plot_shap_type_effect(t_df, model_key=m_key), use_container_width=True, config=PLOTLY_CONFIG)

    # Youssef's Pre-rendered SHAP Summary & Amount-by-Type Figures
    figs = shap_data.get("figures", {})
    resume_fig = figs.get(f"resume_{m_key}")
    amt_fig = figs.get("amount_by_type_A") if m_key == "A" else None
    if resume_fig or amt_fig:
        with st.expander(f"SHAP Summary & Feature Interaction Plots — Model {m_key} (Generated by ml/src/explain.py)", expanded=False):
            fc1, fc2 = st.columns(2 if (resume_fig and amt_fig) else 1)
            if resume_fig:
                with fc1:
                    st.image(resume_fig, caption=f"TreeSHAP Summary Plot — Model {m_key}", use_container_width=True)
            if amt_fig:
                with fc2:
                    st.image(amt_fig, caption="Model A: Amount SHAP Effect by Transaction Type", use_container_width=True)

    # Local Transaction Explanation Inspector (Reference Cases + Live Alerts/Gold Lookup)
    render_section_header(
        "Local Transaction Explanation Inspector",
        "Inspect positive (+fraud risk) and negative (-legit) feature contributions by Transaction ID",
        icon="credit-card",
    )

    local_map = dict(shap_data["local_explanations"])
    # Build human-friendly labels for Youssef's 3 reference cases + live alerts
    case_names_fr = {
        "fraude_detectee": "Reference — Detected Fraud (TP)",
        "fausse_alerte": "Reference — False Alert (FP)",
        "fraude_manquee": "Reference — Missed Fraud (FN)",
    }

    # Include live alert / Gold transaction IDs so the user can inspect any live suspicious transaction
    live_rows_by_id: dict[str, dict] = {}
    if not alerts["alerts_df"].empty:
        for _, r in alerts["alerts_df"].head(100).iterrows():
            live_rows_by_id[str(r["transaction_id"])] = r.to_dict()
    if gold["connected"] and not gold["scored"].empty:
        top_gold = gold["scored"].sort_values("fraud_score", ascending=False).head(50)
        for _, r in top_gold.iterrows():
            tid = str(r["transaction_id"])
            if tid not in live_rows_by_id:
                live_rows_by_id[tid] = r.to_dict()

    option_labels: list[str] = []
    option_to_tx: dict[str, str] = {}
    for tid, entry in local_map.items():
        cl = entry.get("case_label")
        tag = case_names_fr.get(cl, "Live SHAP") if cl else entry.get("source", "SHAP")
        lbl = f"{tid}  ·  {tag}  (score={entry['score']:.4f} · {entry['level']})" if entry.get("score") is not None else f"{tid} · {tag}"
        option_labels.append(lbl)
        option_to_tx[lbl] = tid

    for tid, rdict in live_rows_by_id.items():
        if tid in local_map:
            continue
        sc = float(rdict.get("fraud_score", 0.0))
        lvl = str(rdict.get("alert_level", "OK"))
        lbl = f"{tid}  ·  Live Transaction (score={sc:.4f} · {lvl})"
        option_labels.append(lbl)
        option_to_tx[lbl] = tid

    if not option_labels:
        st.info("No transactions available for local SHAP inspection.")
        return

    chosen_lbl = st.selectbox("Select Transaction to Explain", option_labels, key="shap_tx_select")
    selected_tx = option_to_tx[chosen_lbl]

    entry = local_map.get(selected_tx)
    on_demand_err = None
    if entry is None and selected_tx in live_rows_by_id:
        entry, on_demand_err = explain_transaction_with_frozen_model(live_rows_by_id[selected_tx])

    if entry is None:
        render_empty_state(
            title=f"SHAP Explanation Unavailable for {selected_tx}",
            body_html=(
                f"No precomputed SHAP explanation exists for transaction <code>{selected_tx}</code>, "
                f"and on-demand frozen-model attribution was skipped ({on_demand_err or 'missing features'}).<br>"
                "Select one of Youssef's reference cases above or attach <code>shap_explanation</code> in <code>fraud.alerts</code>."
            ),
            icon="info",
        )
        return

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Transaction ID", selected_tx, f"Source: {entry.get('source', 'youssef')}", "credit-card", PRIMARY_BLUE)
    with m2:
        sc = entry.get("score")
        render_kpi_card("Fraud Score", f"{sc:.4f}" if sc is not None else "N/A", str(entry.get("level", "")), "alert-triangle", CRITICAL_RED if (sc or 0) >= 0.85 else WARNING_AMBER)
    with m3:
        bv = entry.get("base_value")
        render_kpi_card("Base Log-Odds", f"{bv:.4f}" if bv is not None else "N/A", "Prior expectation", "cpu", ACCENT_TEAL)
    with m4:
        gt_flag = entry.get("is_fraud")
        gt_str = "Confirmed Fraud" if gt_flag == 1 else ("Legitimate" if gt_flag == 0 else "Unlabeled Live")
        render_kpi_card("Model Version", str(entry.get("model_version", "unknown"))[:22], gt_str, "shield", SUCCESS_GREEN if gt_flag == 0 else CRITICAL_RED)

    lc1, lc2 = st.columns([1.35, 1.0])
    with lc1:
        st.plotly_chart(
            plot_shap_local_waterfall(entry.get("shap_values", {}), selected_tx),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
    with lc2:
        tf_df = pd.DataFrame(entry.get("top_features", []))
        if not tf_df.empty:
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            st.dataframe(
                tf_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "feature": st.column_config.TextColumn("Feature"),
                    "value": st.column_config.TextColumn("Observed Value"),
                    "shap_value": st.column_config.NumberColumn("SHAP (Log-Odds)", format="%+.4f"),
                    "direction": st.column_config.TextColumn("Impact Direction"),
                },
            )


# =============================================================================
# 8. SYSTEM HEALTH
# =============================================================================
def render_system_health_page(suffix: str = "") -> None:
    health = check_services_health(suffix=suffix)
    anom = load_anomaly_data()
    drift = load_drift_data()
    gold = load_gold_data(suffix=suffix)

    n_online = sum(1 for v in health.values() if v["status"] == "ONLINE")
    render_intelligence_header(
        page_title="NEXORA — System Health & Pipeline Telemetry",
        subtitle=f"Real-Time Diagnostics Across Kafka, Spark, MinIO, MLflow & Alert Consumer ({n_online}/{len(health)} Online)",
        is_live=n_online >= 3,
        last_updated=gold["fetched_at"],
        icon="server",
    )

    render_section_header("Core Platform Services", "Direct Kafka AdminClient, S3 boto3, Delta Lake, MLflow HTTP & SQLite probes", icon="server")
    r1 = st.columns(3)
    for col, key, icon in zip(r1, ["kafka", "minio", "spark"], ["zap", "database", "layers"]):
        svc = health[key]
        with col:
            render_service_card(svc["name"], svc["status"], svc["endpoint"], svc["detail"], svc.get("latency_ms"), icon)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    r2 = st.columns(2)
    for col, key, icon in zip(r2, ["mlflow", "alert_consumer"], ["cpu", "alert-triangle"]):
        svc = health[key]
        with col:
            render_service_card(svc["name"], svc["status"], svc["endpoint"], svc["detail"], svc.get("latency_ms"), icon)

    # Delta Lakehouse Layer Breakdown
    render_section_header("Delta Lakehouse Inventory (MinIO)", "Live row counts across Bronze, Silver, Gold & KPI tables", icon="database")
    counts = health["spark"].get("counts", {"bronze": 0, "silver": 0, "gold": 0, "kpis": 0})
    last_scored = health["spark"].get("last_scored_at")
    latest_model = health["spark"].get("latest_model", "none")

    lc = st.columns(4)
    with lc[0]:
        render_kpi_card("Bronze Raw Layer", f"{counts['bronze']:,}", "s3://bronze/transactions", "database", PRIMARY_BLUE)
    with lc[1]:
        render_kpi_card("Silver Clean Layer", f"{counts['silver']:,}", "s3://silver/transactions", "layers", ACCENT_TEAL)
    with lc[2]:
        render_kpi_card(
            "Gold Scored Layer",
            f"{counts['gold']:,}",
            f"Model: {latest_model}" if latest_model != "none" else "s3://gold/scored_transactions",
            "shield",
            WARNING_AMBER,
        )
    with lc[3]:
        render_kpi_card(
            "Gold KPI Windows",
            f"{counts['kpis']:,}",
            f"Last scored: {last_scored[:19]}" if last_scored else "s3://gold/fraud_kpis",
            "bar-chart-3",
            SUCCESS_GREEN,
        )

    # AI & Monitoring Artifacts Status
    render_section_header("AI & Monitoring Artifacts", "Local model & Evidently report verification", icon="cpu")
    ac = st.columns(2)
    with ac[0]:
        render_service_card(
            name="Isolation Forest Model (B1)",
            status="ONLINE" if anom["model_exists"] else "STANDBY",
            endpoint="models/anomaly_detection/isolation_forest.joblib",
            detail=(
                f"Trained & evaluated ({(anom['metrics'] or {}).get('n_evaluated', 0):,} val rows)"
                if anom["available"]
                else "Run `python -m anomaly_detection.train`"
            ),
            icon="radar",
        )
    with ac[1]:
        ev_status = (drift["summary"] or {}).get("evidently", {}).get("status", "missing")
        render_service_card(
            name="Evidently Data Drift Report (B3)",
            status="ONLINE" if drift["available"] else "STANDBY",
            endpoint="data/monitoring/evidently_data_drift.html",
            detail=f"Report status: {ev_status}" if drift["available"] else "Run `python -m monitoring.evidently_reports`",
            icon="activity",
        )
