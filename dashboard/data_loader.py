"""Cached, fault-tolerant data loaders for the NEXORA — AI Fraud Intelligence Center.

Connects strictly to real project data sources:
  - MinIO Delta tables (`s3://gold/scored_transactions`, `s3://gold/fraud_kpis*`, Bronze/Silver)
  - Alert SQLite WAL store populated by `alerts/consumer.py`
  - Isolation Forest artifacts (`models/anomaly_detection/`, `data/monitoring/`)
  - Evidently Data Drift JSON & HTML reports (`data/monitoring/`)
  - Ground-truth evaluation (`data/processed/ground_truth.parquet`) when matched to scored Gold data
  - Live service health checks (Kafka/Redpanda, MinIO, Spark/Delta Lake, MLflow, Alert Consumer)

Never fabricates KPIs, deltas, metrics, or SHAP explanations when a source is unavailable.
"""
from __future__ import annotations

import json
import os
import socket
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from alerts.alert_processor import AlertStore, DEFAULT_ALERTS_DB
from common.config import (
    AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY,
    KAFKA_BOOTSTRAP,
    MLFLOW_TRACKING_URI,
    S3_ENDPOINT,
)
from common.schemas import TOPIC_ALERTS, TOPIC_DLQ, TOPIC_RAW
from explainability.shap_visualization import (
    get_available_shap_figures,
    global_importance_dataframe,
    load_youssef_shap_examples,
    load_youssef_shap_results,
    normalize_local_explanation,
    type_shap_effect_dataframe,
)
from kpi.queries import (
    compute_kpis_by_severity_pandas,
    compute_kpis_by_type_pandas,
    compute_kpis_pandas,
    compute_windowed_kpis_pandas,
    fetch_gold_kpis,
    load_ground_truth,
    read_delta_table,
)
from monitoring.performance import (
    DEFAULT_LABEL_DELAY_HOURS,
    compute_delayed_window_metrics,
    detect_performance_degradation,
    load_model_metrics_delta,
    load_simulation_metrics_24h,
    load_youssef_benchmarks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ANOMALY_METRICS_PATH = REPO_ROOT / "models" / "anomaly_detection" / "metrics.json"
ANOMALY_SUMMARY_PATH = REPO_ROOT / "data" / "monitoring" / "anomaly_summary.json"
ANOMALY_SCORED_PATH = REPO_ROOT / "data" / "monitoring" / "anomaly_scored.parquet"
ANOMALY_MODEL_PATH = REPO_ROOT / "models" / "anomaly_detection" / "isolation_forest.joblib"
DRIFT_SUMMARY_PATH = REPO_ROOT / "data" / "monitoring" / "drift_summary.json"
DRIFT_HTML_PATH = REPO_ROOT / "data" / "monitoring" / "evidently_data_drift.html"
THRESHOLD_SUSPECT = float(os.getenv("THRESHOLD_SUSPECT", "0.5"))


@st.cache_data(ttl=300, show_spinner=False)
def _cached_ground_truth() -> pd.DataFrame | None:
    """Cache the 6.3M-row ground_truth.parquet in memory so it is never re-read every 3s."""
    return load_ground_truth()


def build_adaptive_time_series(
    scored_df: pd.DataFrame,
    hourly_kpis: pd.DataFrame,
    minute_kpis: pd.DataFrame | None = None,
    ground_truth: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, str]:
    """Select the finest meaningful real event-time series so charts never collapse to 1 bar.

    Never fabricates points: chooses strictly from real `event_ts` buckets
    (1h -> 1min -> 10s -> 1s) based on the actual time span of the data.
    """
    if hourly_kpis is not None and len(hourly_kpis) >= 4:
        return hourly_kpis.sort_values("window_start").reset_index(drop=True), "1-Hour Windows"

    if minute_kpis is not None and len(minute_kpis) >= 3:
        return minute_kpis.sort_values("window_start").reset_index(drop=True), "1-Minute Windows"

    if scored_df is not None and not scored_df.empty:
        for freq, label in [
            ("1h", "1-Hour Windows"),
            ("1min", "1-Minute Windows"),
            ("10s", "10-Second Windows"),
            ("1s", "1-Second Windows"),
        ]:
            series = compute_windowed_kpis_pandas(scored_df, freq=freq, ground_truth=ground_truth)
            if len(series) >= 3:
                return series.sort_values("window_start").reset_index(drop=True), label
        # Fall back to finest available bucket even if < 3 points
        finest = compute_windowed_kpis_pandas(scored_df, freq="1min", ground_truth=ground_truth)
        if not finest.empty:
            return finest.sort_values("window_start").reset_index(drop=True), "1-Minute Windows"

    if hourly_kpis is not None and not hourly_kpis.empty:
        return hourly_kpis.sort_values("window_start").reset_index(drop=True), "1-Hour Windows"

    return pd.DataFrame(), "Event Windows"


def compute_kpi_deltas(series_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute real period-over-period temporal variations (second half vs. first half).

    Returns empty dict if fewer than 2 real time buckets exist — never invents variations.
    """
    if series_df is None or len(series_df) < 2:
        return {}

    df = series_df.sort_values("window_start").reset_index(drop=True)
    mid = len(df) // 2
    prev = df.iloc[:mid]
    curr = df.iloc[mid:]

    def _pct_delta(prev_val: float, curr_val: float) -> dict[str, Any] | None:
        if prev_val <= 0 and curr_val <= 0:
            return {"pct": 0.0, "direction": "flat", "label": "0.0% vs prev"}
        if prev_val <= 0:
            return {"pct": None, "direction": "up", "label": f"+{curr_val:,.0f} new"}
        pct = ((curr_val - prev_val) / prev_val) * 100.0
        direction = "up" if pct > 0.05 else ("down" if pct < -0.05 else "flat")
        return {"pct": round(pct, 1), "direction": direction, "label": f"{pct:+.1f}% vs prev"}

    prev_tx = float(prev["total_transactions"].sum())
    curr_tx = float(curr["total_transactions"].sum())

    prev_alerts = float(prev["suspicious_transactions"].sum())
    curr_alerts = float(curr["suspicious_transactions"].sum())

    prev_rate = (prev_alerts / prev_tx * 100.0) if prev_tx > 0 else 0.0
    curr_rate = (curr_alerts / curr_tx * 100.0) if curr_tx > 0 else 0.0
    rate_pp = curr_rate - prev_rate
    rate_dir = "up" if rate_pp > 0.005 else ("down" if rate_pp < -0.005 else "flat")

    prev_amt = float(prev["total_amount"].sum()) if "total_amount" in df.columns else 0.0
    curr_amt = float(curr["total_amount"].sum()) if "total_amount" in df.columns else 0.0

    prev_tpm = float(prev["tx_per_minute"].mean()) if "tx_per_minute" in df.columns else 0.0
    curr_tpm = float(curr["tx_per_minute"].mean()) if "tx_per_minute" in df.columns else 0.0

    deltas: dict[str, dict[str, Any]] = {
        "total_transactions": _pct_delta(prev_tx, curr_tx) or {},
        "fraud_alerts": _pct_delta(prev_alerts, curr_alerts) or {},
        "fraud_rate": {
            "pp": round(rate_pp, 2),
            "direction": rate_dir,
            "label": f"{rate_pp:+.2f} pp vs prev",
        },
        "total_amount": _pct_delta(prev_amt, curr_amt) or {},
        "tx_per_minute": _pct_delta(prev_tpm, curr_tpm) or {},
    }

    if "confirmed_frauds" in df.columns and df["confirmed_frauds"].notna().any():
        prev_cf = float(prev["confirmed_frauds"].fillna(0).sum())
        curr_cf = float(curr["confirmed_frauds"].fillna(0).sum())
        deltas["confirmed_frauds"] = _pct_delta(prev_cf, curr_cf) or {}

    return deltas


@st.cache_data(ttl=20, show_spinner=False)
def load_gold_data(suffix: str = "") -> dict[str, Any]:
    """Load Gold Delta tables from MinIO with adaptive multi-point time series & deltas."""
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    try:
        tables = fetch_gold_kpis(suffix=suffix)
    except Exception as exc:
        return {
            "connected": False,
            "error": str(exc),
            "fetched_at": fetched_at,
            "scored": pd.DataFrame(),
            "kpis_table": pd.DataFrame(),
            "by_type": pd.DataFrame(),
            "by_severity": pd.DataFrame(),
            "global_kpis": compute_kpis_pandas(pd.DataFrame()),
            "hourly_kpis": pd.DataFrame(),
            "activity_series": pd.DataFrame(),
            "series_granularity": "Event Windows",
            "kpi_deltas": {},
        }

    scored = tables["scored_transactions"]
    kpis_table = tables["fraud_kpis"]
    by_type = tables["by_type"]
    by_severity = tables["by_severity"]

    connected = not scored.empty or not kpis_table.empty
    gt = _cached_ground_truth() if not scored.empty else None

    minute_kpis = pd.DataFrame()
    if not kpis_table.empty and "window_granularity" in kpis_table.columns:
        g_rows = kpis_table[kpis_table["window_granularity"] == "global"]
        global_kpis = g_rows.iloc[0].to_dict() if not g_rows.empty else compute_kpis_pandas(scored, ground_truth=gt)
        hourly_kpis = (
            kpis_table[kpis_table["window_granularity"] == "1h"]
            .sort_values("window_start")
            .reset_index(drop=True)
        )
        minute_kpis = (
            kpis_table[kpis_table["window_granularity"] == "1m"]
            .sort_values("window_start")
            .reset_index(drop=True)
        )
    elif not scored.empty:
        global_kpis = compute_kpis_pandas(scored, ground_truth=gt)
        hourly_kpis = compute_windowed_kpis_pandas(scored, freq="1h", ground_truth=gt)
    else:
        global_kpis = compute_kpis_pandas(scored)
        hourly_kpis = pd.DataFrame()

    if by_type.empty and not scored.empty:
        by_type = compute_kpis_by_type_pandas(scored, ground_truth=gt)
    if by_severity.empty and not scored.empty:
        by_severity = compute_kpis_by_severity_pandas(scored)

    activity_series, granularity_label = build_adaptive_time_series(
        scored_df=scored,
        hourly_kpis=hourly_kpis,
        minute_kpis=minute_kpis,
        ground_truth=gt,
    )
    kpi_deltas = compute_kpi_deltas(activity_series)

    return {
        "connected": connected,
        "error": None if connected else "No data in MinIO Gold tables yet (run producer + Jobs 1-3).",
        "fetched_at": fetched_at,
        "scored": scored,
        "kpis_table": kpis_table,
        "by_type": by_type,
        "by_severity": by_severity,
        "global_kpis": global_kpis,
        "hourly_kpis": hourly_kpis,
        "activity_series": activity_series,
        "series_granularity": granularity_label,
        "kpi_deltas": kpi_deltas,
    }


@st.cache_data(ttl=15, show_spinner=False)
def load_alerts_data(
    limit: int = 1000,
    alert_level: str = "ALL",
    tx_type: str = "ALL",
) -> dict[str, Any]:
    """Read deduplicated alerts from the SQLite WAL store populated by `alerts/consumer.py`."""
    db_path = Path(os.getenv("ALERTS_DB_PATH", DEFAULT_ALERTS_DB))
    if not db_path.exists():
        return {
            "available": False,
            "db_path": str(db_path),
            "alerts_df": pd.DataFrame(),
            "stats": {
                "total_alerts": 0,
                "suspect_alerts": 0,
                "critical_alerts": 0,
                "malformed_messages": 0,
            },
        }
    store = AlertStore(db_path)
    rows = store.get_alerts(limit=limit, alert_level=alert_level, tx_type=tx_type)
    stats = store.get_stats()
    return {
        "available": True,
        "db_path": str(db_path),
        "alerts_df": pd.DataFrame(rows),
        "stats": stats,
    }


@st.cache_data(ttl=60, show_spinner=False)
def load_anomaly_data() -> dict[str, Any]:
    """Load real Isolation Forest training metrics, test summary, and scored anomalies."""
    metrics = (
        json.loads(ANOMALY_METRICS_PATH.read_text(encoding="utf-8"))
        if ANOMALY_METRICS_PATH.exists()
        else None
    )
    summary = (
        json.loads(ANOMALY_SUMMARY_PATH.read_text(encoding="utf-8"))
        if ANOMALY_SUMMARY_PATH.exists()
        else None
    )
    anomalies_df = (
        pd.read_parquet(ANOMALY_SCORED_PATH) if ANOMALY_SCORED_PATH.exists() else pd.DataFrame()
    )
    return {
        "available": metrics is not None or summary is not None,
        "model_exists": ANOMALY_MODEL_PATH.exists(),
        "metrics": metrics,
        "summary": summary,
        "anomalies_df": anomalies_df,
    }


@st.cache_data(ttl=60, show_spinner=False)
def load_drift_data() -> dict[str, Any]:
    """Load real Evidently Data Drift JSON summary and HTML report."""
    summary = (
        json.loads(DRIFT_SUMMARY_PATH.read_text(encoding="utf-8"))
        if DRIFT_SUMMARY_PATH.exists()
        else None
    )
    html_content = (
        DRIFT_HTML_PATH.read_text(encoding="utf-8") if DRIFT_HTML_PATH.exists() else None
    )
    return {
        "available": summary is not None,
        "summary": summary,
        "html_content": html_content,
        "html_path": str(DRIFT_HTML_PATH) if DRIFT_HTML_PATH.exists() else None,
    }


@st.cache_data(ttl=30, show_spinner=False)
def load_model_performance(
    suffix: str = "",
    label_delay_hours: float = DEFAULT_LABEL_DELAY_HOURS,
) -> dict[str, Any]:
    """Load Task B4 Model Performance Monitoring data (reusing Youssef's contract).

    Combines:
      1. Live production delayed-label metrics (`s3://gold/model_metrics` or computed from
         `s3://gold/scored_transactions` + `ground_truth.parquet` with 24h label delay).
      2. Youssef's frozen Val/Test benchmarks (`ml/reports/test_results.json`, `frozen_selection.json`).
      3. Youssef's 24h Val simulation reference (`ml/reports/model_metrics_simulation.json`),
         kept strictly separated from live production metrics.
      4. Structured degradation warnings (`detect_performance_degradation`).

    Never fabricates Precision, Recall, F1, or Confusion Matrix when ground truth is absent.
    """
    benchmarks = load_youssef_benchmarks()
    simulation_24h = load_simulation_metrics_24h()
    delta_metrics = load_model_metrics_delta(suffix=suffix)

    gold = load_gold_data(suffix=suffix)
    scored = gold["scored"]
    live_available = False
    live_source = "none"
    live_windows_24h = pd.DataFrame()
    live_windows_1h = pd.DataFrame()
    live_summary: dict[str, Any] = {}
    live_warnings: list[dict[str, str]] = []

    if not delta_metrics.empty:
        live_available = True
        live_source = "delta_model_metrics"
        if "duree_fenetre_h" in delta_metrics.columns:
            live_windows_24h = delta_metrics[delta_metrics["duree_fenetre_h"] == 24].copy()
            live_windows_1h = delta_metrics[delta_metrics["duree_fenetre_h"] == 1].copy()
        else:
            live_windows_24h = delta_metrics.copy()
        live_warnings = detect_performance_degradation(
            live_windows_24h if not live_windows_24h.empty else live_windows_1h,
            benchmarks=benchmarks,
        )
    elif scored is not None and not scored.empty and "transaction_id" in scored.columns:
        gt = _cached_ground_truth()
        inj_path = REPO_ROOT / "data" / "processed" / "injected_fraud_ids.txt"
        injected_ids = (
            {x.strip() for x in inj_path.read_text(encoding="utf-8").splitlines() if x.strip()}
            if inj_path.exists()
            else set()
        )
        live_windows_24h = compute_delayed_window_metrics(
            scored, gt, injected_ids=injected_ids, window_hours=24, label_delay_hours=label_delay_hours
        )
        live_windows_1h = compute_delayed_window_metrics(
            scored, gt, injected_ids=injected_ids, window_hours=1, label_delay_hours=label_delay_hours
        )
        if not live_windows_24h.empty:
            live_available = True
            live_source = "gold_scored_delayed_eval"
            live_warnings = detect_performance_degradation(live_windows_24h, benchmarks=benchmarks)

        # Also compute overall reconciled summary on labeled rows (excluding pending delay if any)
        if gt is not None and not gt.empty:
            merged = scored.merge(
                gt[["transaction_id", "is_fraud"]].drop_duplicates("transaction_id"),
                on="transaction_id",
                how="inner",
            ).dropna(subset=["is_fraud", "fraud_score"])
            if not merged.empty:
                from sklearn.metrics import (
                    average_precision_score,
                    confusion_matrix,
                    f1_score,
                    precision_score,
                    recall_score,
                )

                y_true = merged["is_fraud"].astype(int).to_numpy()
                y_score = pd.to_numeric(merged["fraud_score"], errors="coerce").fillna(0.0).to_numpy()
                y_pred = (merged["alert_level"].astype(str).str.upper().isin(["SUSPECT", "CRITICAL"])).astype(int).to_numpy()
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
                has_both = (y_true.sum() > 0) and (y_true.sum() < len(y_true))
                live_summary = {
                    "n_labeled": int(len(merged)),
                    "n_frauds": int(y_true.sum()),
                    "precision": float(precision_score(y_true, y_pred, zero_division=0)) if (tp + fp) > 0 else None,
                    "recall": float(recall_score(y_true, y_pred, zero_division=0)) if (tp + fn) > 0 else None,
                    "f1": float(f1_score(y_true, y_pred, zero_division=0)) if (tp + fp) > 0 and (tp + fn) > 0 else None,
                    "auc_pr": float(average_precision_score(y_true, y_score)) if has_both else None,
                    "fpr": float(fp / max(fp + tn, 1)),
                    "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                    "model_versions": sorted(merged["model_version"].dropna().unique().tolist())
                    if "model_version" in merged.columns
                    else [],
                }

    sim_warnings = (
        detect_performance_degradation(simulation_24h, benchmarks=benchmarks)
        if not simulation_24h.empty
        else []
    )

    return {
        "available": bool(live_available or benchmarks.get("available") or not simulation_24h.empty),
        "live_available": live_available,
        "live_source": live_source,
        "live_windows_24h": live_windows_24h,
        "live_windows_1h": live_windows_1h,
        "live_summary": live_summary,
        "live_warnings": live_warnings,
        "benchmarks": benchmarks,
        "simulation_24h": simulation_24h,
        "simulation_warnings": sim_warnings,
        "reason": None if live_available else "No live scored Gold transactions or `s3://gold/model_metrics` materialized yet.",
    }


@st.cache_data(ttl=30, show_spinner=False)
def load_shap_data(suffix: str = "") -> dict[str, Any]:
    """Load Task B2 SHAP data reusing Youssef's real outputs + live Kafka/Gold SHAP payloads.

    Sources (in priority order, never fabricated):
      1. Youssef's `ml/reports/shap_resultats.json` (Models A & B global importance, type effects, additivity)
      2. Youssef's `ml/reports/shap_exemples_A.json` (3 real reference cases on val)
      3. Youssef's `ml/reports/shap_*.png` (summary & amount-by-type plots)
      4. Live Kafka `fraud.alerts` (`shap_explanation` field) & optional `s3://gold/shap_explanations`
    """
    shap_results = load_youssef_shap_results()
    examples_raw = load_youssef_shap_examples()
    figures = get_available_shap_figures()

    global_a = global_importance_dataframe(shap_results, "A")
    global_b = global_importance_dataframe(shap_results, "B")
    type_eff_a = type_shap_effect_dataframe(shap_results, "A")
    type_eff_b = type_shap_effect_dataframe(shap_results, "B")

    base_a = (shap_results or {}).get("modeles", {}).get("A", {}).get("valeur_base_logodds")

    local_explanations: dict[str, dict[str, Any]] = {}
    reference_examples: dict[str, dict[str, Any]] = {}

    for case_name, entry in examples_raw.items():
        norm = normalize_local_explanation(
            entry,
            source="youssef_val_example",
            case_label=case_name,
            base_value=base_a,
        )
        reference_examples[case_name] = norm
        local_explanations[norm["transaction_id"]] = norm

    # Check live Kafka alerts for `shap_explanation` JSON payloads
    alerts = load_alerts_data(limit=500)
    adf = alerts["alerts_df"]
    if not adf.empty and "shap_explanation" in adf.columns:
        shap_rows = adf[adf["shap_explanation"].notna()]
        for _, row in shap_rows.iterrows():
            try:
                parsed = (
                    json.loads(row["shap_explanation"])
                    if isinstance(row["shap_explanation"], str)
                    else row["shap_explanation"]
                )
                if isinstance(parsed, dict):
                    merged_raw = {
                        "transaction_id": str(row["transaction_id"]),
                        "fraud_score": float(row.get("fraud_score", 0.0)),
                        "alert_level": str(row.get("alert_level", "SUSPECT")),
                        "model_version": str(row.get("model_version", "unknown")),
                        **parsed,
                    }
                    norm = normalize_local_explanation(merged_raw, source="kafka_live_alert")
                    local_explanations[norm["transaction_id"]] = norm
            except Exception:
                continue

    # Check optional Gold Delta table `s3://gold/shap_explanations`
    shap_table = read_delta_table(f"s3://gold/shap_explanations{suffix}")
    if not shap_table.empty and "transaction_id" in shap_table.columns:
        for _, row in shap_table.head(300).iterrows():
            try:
                raw_sv = row.get("shap_values") or row.get("top_features")
                parsed_sv = json.loads(raw_sv) if isinstance(raw_sv, str) else raw_sv
                payload = {
                    "transaction_id": str(row["transaction_id"]),
                    "fraud_score": float(row["fraud_score"]) if "fraud_score" in row and pd.notna(row["fraud_score"]) else None,
                    "alert_level": str(row.get("alert_level", "")) if "alert_level" in row else "",
                    "model_version": str(row.get("model_version", "unknown")),
                    "base_value": float(row["base_value"]) if "base_value" in row and pd.notna(row["base_value"]) else None,
                }
                if isinstance(parsed_sv, list):
                    payload["top_features"] = parsed_sv
                elif isinstance(parsed_sv, dict):
                    payload["shap_values"] = parsed_sv
                norm = normalize_local_explanation(payload, source="gold_delta_shap")
                local_explanations[norm["transaction_id"]] = norm
            except Exception:
                continue

    available = bool(shap_results or local_explanations or figures)
    return {
        "available": available,
        "shap_results": shap_results,
        "global_importance": global_a,
        "global_importance_A": global_a,
        "global_importance_B": global_b,
        "type_effect_A": type_eff_a,
        "type_effect_B": type_eff_b,
        "reference_examples": reference_examples,
        "local_explanations": local_explanations,
        "figures": {k: str(v) for k, v in figures.items()},
    }


def _tcp_probe(host: str, port: int, timeout: float = 0.35) -> tuple[bool, float]:
    target_host = "127.0.0.1" if host == "localhost" else host
    t0 = time.perf_counter()
    try:
        with socket.create_connection((target_host, port), timeout=timeout):
            return True, round((time.perf_counter() - t0) * 1000.0, 1)
    except OSError:
        return False, round((time.perf_counter() - t0) * 1000.0, 1)


@st.cache_data(ttl=20, show_spinner=False)
def check_services_health(suffix: str = "") -> dict[str, dict[str, Any]]:
    """Probe real health of Kafka/Redpanda, MinIO, Spark/Delta Lake, MLflow, and Alert Consumer."""
    results: dict[str, dict[str, Any]] = {}

    # 1. Kafka / Redpanda — real AdminClient topic metadata probe when reachable
    kafka_addr = os.getenv("KAFKA_BOOTSTRAP", KAFKA_BOOTSTRAP)
    k_host, _, k_port_s = kafka_addr.partition(":")
    k_ok, k_ms = _tcp_probe(k_host, int(k_port_s or 9092))
    if k_ok:
        topic_detail = "Broker reachable"
        topics_found: dict[str, int] = {}
        try:
            from confluent_kafka.admin import AdminClient

            t0 = time.perf_counter()
            admin = AdminClient({"bootstrap.servers": kafka_addr, "socket.timeout.ms": 1500})
            md = admin.list_topics(timeout=2.0)
            k_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            for t in (TOPIC_RAW, TOPIC_DLQ, TOPIC_ALERTS):
                if t in md.topics:
                    topics_found[t] = len(md.topics[t].partitions)
            present_str = ", ".join(f"{t}({p}p)" for t, p in topics_found.items())
            topic_detail = (
                f"{len(md.brokers)} broker(s) · {present_str}"
                if topics_found
                else f"{len(md.brokers)} broker(s) · expected topics not created yet"
            )
        except Exception:
            topic_detail = "TCP reachable (topic metadata check skipped)"
        results["kafka"] = {
            "name": "Kafka / Redpanda",
            "status": "ONLINE",
            "latency_ms": k_ms,
            "endpoint": kafka_addr,
            "detail": topic_detail,
            "topics": topics_found,
        }
    else:
        results["kafka"] = {
            "name": "Kafka / Redpanda",
            "status": "OFFLINE",
            "latency_ms": None,
            "endpoint": kafka_addr,
            "detail": "Broker unreachable — start Redpanda via `docker compose up -d`",
            "topics": {},
        }

    # 2. MinIO (S3) — fast TCP pre-check before boto3 list_buckets
    s3_ep = os.getenv("S3_ENDPOINT") or os.getenv("MINIO_ENDPOINT") or S3_ENDPOINT
    from urllib.parse import urlparse

    s3_parsed = urlparse(s3_ep)
    s3_tcp_ok, _ = _tcp_probe(s3_parsed.hostname or "127.0.0.1", s3_parsed.port or 9000)
    t0 = time.perf_counter()
    required_buckets = {"bronze", "silver", "gold", "checkpoints", "mlflow"}
    if not s3_tcp_ok:
        results["minio"] = {
            "name": "MinIO S3 Lakehouse",
            "status": "OFFLINE",
            "latency_ms": None,
            "endpoint": s3_ep,
            "detail": "Port unreachable (start MinIO via `docker compose up -d`)",
            "buckets": [],
        }
    else:
        try:
            import boto3
            from botocore.config import Config

            s3 = boto3.client(
                "s3",
                endpoint_url=s3_ep,
                aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", AWS_ACCESS_KEY_ID),
                aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", AWS_SECRET_ACCESS_KEY),
                region_name="us-east-1",
                config=Config(connect_timeout=1.0, read_timeout=1.5, retries={"max_attempts": 1}),
            )
            buckets = sorted(b["Name"] for b in s3.list_buckets().get("Buckets", []))
            m_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            missing = sorted(required_buckets - set(buckets))
            results["minio"] = {
                "name": "MinIO S3 Lakehouse",
                "status": "ONLINE" if not missing else "STANDBY",
                "latency_ms": m_ms,
                "endpoint": s3_ep,
                "detail": (
                    f"5/5 buckets ready ({', '.join(buckets[:5])})"
                    if not missing
                    else f"Missing buckets: {', '.join(missing)}"
                ),
                "buckets": buckets,
            }
        except Exception as exc:
            results["minio"] = {
                "name": "MinIO S3 Lakehouse",
                "status": "OFFLINE",
                "latency_ms": None,
                "endpoint": s3_ep,
                "detail": f"Unreachable ({type(exc).__name__})",
                "buckets": [],
            }

    # 3. Spark / Delta Lakehouse — real Delta counts + latest scored_at + model_version
    gold = load_gold_data(suffix=suffix)
    minio_up = results["minio"]["status"] in {"ONLINE", "STANDBY"}
    bronze_df = read_delta_table(f"s3://bronze/transactions{suffix}") if minio_up else pd.DataFrame()
    silver_df = read_delta_table(f"s3://silver/transactions{suffix}") if minio_up else pd.DataFrame()
    n_bronze = int(len(bronze_df))
    n_silver = int(len(silver_df))
    n_gold = int(len(gold["scored"]))
    n_kpis = int(len(gold["kpis_table"]))

    latest_model = "none"
    last_scored = None
    if not gold["scored"].empty:
        if "model_version" in gold["scored"].columns:
            latest_model = str(gold["scored"]["model_version"].dropna().iloc[-1]) if gold["scored"]["model_version"].notna().any() else "unknown"
        if "scored_at" in gold["scored"].columns:
            last_scored = str(pd.to_datetime(gold["scored"]["scored_at"], utc=True, errors="coerce").max())

    spark_ui_ok, _ = _tcp_probe("spark" if "minio:" in s3_ep else "localhost", 4040, timeout=0.5)
    spark_active = n_gold > 0 or n_silver > 0 or n_bronze > 0 or spark_ui_ok
    spark_detail = f"Bronze: {n_bronze:,} · Silver: {n_silver:,} · Gold: {n_gold:,} · KPIs: {n_kpis:,}"
    if latest_model != "none":
        spark_detail += f" · Model: {latest_model}"
    results["spark"] = {
        "name": "Spark & Delta Lake",
        "status": "ONLINE" if spark_active else ("STANDBY" if minio_up else "OFFLINE"),
        "latency_ms": None,
        "endpoint": "Spark 3.5.1 · Delta 3.2.0" + (" (UI :4040 active)" if spark_ui_ok else ""),
        "detail": spark_detail,
        "counts": {"bronze": n_bronze, "silver": n_silver, "gold": n_gold, "kpis": n_kpis},
        "last_scored_at": last_scored,
        "latest_model": latest_model,
    }

    # 4. MLflow Tracking Server — fast TCP pre-check + /health + experiment count
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    if mlflow_uri == "http://localhost:5000" and "minio:" in s3_ep:
        mlflow_uri = "http://mlflow:5000"
    ml_parsed = urlparse(mlflow_uri)
    ml_tcp_ok, _ = _tcp_probe(ml_parsed.hostname or "127.0.0.1", ml_parsed.port or 5000)
    if not ml_tcp_ok:
        results["mlflow"] = {
            "name": "MLflow Registry",
            "status": "OFFLINE",
            "latency_ms": None,
            "endpoint": mlflow_uri,
            "detail": "Port unreachable (start MLflow via `docker compose up -d`)",
        }
    else:
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(mlflow_uri.rstrip("/") + "/health", timeout=1.5) as resp:
                ok = resp.status == 200
                ml_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            exp_info = "Tracking server /health OK"
            if ok:
                try:
                    req = urllib.request.Request(
                        mlflow_uri.rstrip("/") + "/api/2.0/mlflow/experiments/search?max_results=20"
                    )
                    with urllib.request.urlopen(req, timeout=1.5) as er:
                        payload = json.loads(er.read().decode("utf-8"))
                        n_exp = len(payload.get("experiments", []))
                        exp_info = f"Healthy · {n_exp} experiment(s) tracked"
                except Exception:
                    pass
            results["mlflow"] = {
                "name": "MLflow Registry",
                "status": "ONLINE" if ok else "STANDBY",
                "latency_ms": ml_ms,
                "endpoint": mlflow_uri,
                "detail": exp_info,
            }
        except Exception as exc:
            results["mlflow"] = {
                "name": "MLflow Registry",
                "status": "OFFLINE",
                "latency_ms": None,
                "endpoint": mlflow_uri,
                "detail": f"Unreachable ({type(exc).__name__})",
            }

    # 5. Alert Consumer (SQLite WAL)
    alerts = load_alerts_data(limit=5)
    last_rx = None
    if alerts["available"] and not alerts["alerts_df"].empty and "received_at" in alerts["alerts_df"].columns:
        last_rx = str(alerts["alerts_df"]["received_at"].iloc[0])
    detail_ac = (
        f"{alerts['stats']['total_alerts']:,} stored "
        f"({alerts['stats']['critical_alerts']:,} critical · {alerts['stats']['suspect_alerts']:,} suspect · "
        f"{alerts['stats']['malformed_messages']:,} malformed)"
        if alerts["available"]
        else "Alert database not initialized yet"
    )
    if last_rx:
        detail_ac += f" · Last: {last_rx}"
    results["alert_consumer"] = {
        "name": "Alert Consumer (Kafka → SQLite)",
        "status": "ONLINE" if alerts["available"] else "STANDBY",
        "latency_ms": None,
        "endpoint": "fraud.alerts -> SQLite WAL",
        "detail": detail_ac,
    }

    return results
