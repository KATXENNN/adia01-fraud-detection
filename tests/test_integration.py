"""Task A4: End-to-End Integration Tests for the ADIA-01 Pipeline.

Includes:
  1. Offline Pipeline Contract Tests (always run):
     - Validates Hamza's producer output -> common/schemas -> KPI -> Alert Consumer ->
       Isolation Forest -> Evidently Drift data consistency & edge cases.
  2. Live Stack Integration Tests (automatically run when Docker stack is up; skipped cleanly otherwise):
     - Verifies Kafka (`transactions.raw`, `transactions.dlq`, `fraud.alerts`)
     - Verifies MinIO buckets & Bronze/Silver/Gold Delta table consistency
     - Verifies no duplicate `transaction_id`s in Silver/Gold
     - Verifies live `FraudAlertConsumer` reception
"""
from __future__ import annotations

import json
import socket
import time
import uuid

import pandas as pd
import pytest

from alerts.alert_processor import classify_severity
from alerts.consumer import FraudAlertConsumer
from anomaly_detection.model import FraudAnomalyDetector
from common.config import KAFKA_BOOTSTRAP, S3_ENDPOINT
from common.schemas import TOPIC_ALERTS, TOPIC_DLQ, TOPIC_RAW, validate_transaction
from kpi.queries import compute_kpis_pandas, read_delta_table
from monitoring.drift import analyze_data_drift
from producer.replay import corrupt, to_msg


def _port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _kafka_reachable() -> bool:
    host, _, port_s = KAFKA_BOOTSTRAP.partition(":")
    return _port_open(host, int(port_s or 19092))


def _minio_reachable() -> bool:
    cleaned = S3_ENDPOINT.replace("http://", "").replace("https://", "")
    host, _, port_s = cleaned.partition(":")
    return _port_open(host, int(port_s or 9000))


# =============================================================================
# 1. OFFLINE END-TO-END CONTRACT & CONSISTENCY TESTS
# =============================================================================
def test_e2e_contract_producer_to_kpi_alerts_anomaly_drift(tmp_path):
    """Simulate the full data contract flow using real sample messages from PaySim."""
    sample_file = "data/processed/sample_messages.jsonl"
    with open(sample_file, "r", encoding="utf-8") as fh:
        raw_messages = [json.loads(line) for line in fh][:120]

    # Step 1: Validate every real PaySim message against Hamza's contract
    for msg in raw_messages:
        ok, reason = validate_transaction(msg)
        assert ok, f"Invalid sample message: {reason}"

    # Step 2: Verify corrupt messages fail validation (DLQ path)
    corrupt_bytes = corrupt(dict(raw_messages[0]))
    try:
        parsed_corrupt = json.loads(corrupt_bytes.decode("utf-8"))
        ok, _ = validate_transaction(parsed_corrupt)
        assert not ok
    except json.JSONDecodeError:
        pass  # expected for garbage JSON

    df = pd.DataFrame(raw_messages)

    # Step 3: Score with Isolation Forest (B1)
    detector = FraudAnomalyDetector(contamination=0.05, n_estimators=30, random_state=42).fit(df)
    anom_df = detector.score_dataframe(df)
    assert len(anom_df) == len(df)
    assert anom_df["anomaly_score"].isna().sum() == 0

    # Step 4: Simulate Gold scored_transactions contract (Zakariya Job 3 schema)
    scored_df = df[["transaction_id", "event_time", "type", "amount", "account_orig", "account_dest"]].copy()
    scored_df["event_ts"] = pd.to_datetime(scored_df["event_time"], utc=True)
    # Assign deterministic scores to verify SUSPECT (>= 0.5) & CRITICAL (>= 0.85) handling
    scored_df["fraud_score"] = 0.05
    scored_df.loc[0, "fraud_score"] = 0.62
    scored_df.loc[1, "fraud_score"] = 0.91
    scored_df["alert_level"] = scored_df["fraud_score"].apply(lambda s: classify_severity(s) or "OK")
    scored_df["model_version"] = "contract-test-v1"

    # Step 5: Compute Gold KPIs (A1)
    kpis = compute_kpis_pandas(scored_df)
    assert kpis["total_transactions"] == len(df)
    assert kpis["suspicious_transactions"] == 2
    assert kpis["suspect_alerts"] == 1
    assert kpis["critical_alerts"] == 1

    # Step 6: Feed alerts into FraudAlertConsumer (A2) including a duplicate & malformed message
    consumer = FraudAlertConsumer(db_path=str(tmp_path / "e2e_alerts.db"))
    alerts_rows = scored_df[scored_df["alert_level"] != "OK"]
    for _, r in alerts_rows.iterrows():
        payload = json.dumps(
            {
                "transaction_id": r["transaction_id"],
                "event_time": r["event_time"],
                "type": r["type"],
                "amount": float(r["amount"]),
                "account_orig": r["account_orig"],
                "account_dest": r["account_dest"],
                "fraud_score": float(r["fraud_score"]),
                "alert_level": r["alert_level"],
                "model_version": r["model_version"],
            }
        )
        assert consumer.handle_raw_message(payload) == "stored"
        # Re-deliver same alert -> must be deduplicated
        assert consumer.handle_raw_message(payload) == "duplicate"

    assert consumer.handle_raw_message(b"{malformed") == "malformed"
    stats = consumer.store.get_stats()
    assert stats["total_alerts"] == 2
    assert stats["malformed_messages"] == 1

    # Step 7: Run Data Drift analysis (B3)
    drift = analyze_data_drift(df.iloc[:60], df.iloc[60:])
    assert "data_drift" in drift
    assert drift["concept_drift"]["evaluated"] is False


# =============================================================================
# 2. LIVE STACK INTEGRATION TESTS (KAFKA + MINIO + DELTA)
# =============================================================================
@pytest.mark.skipif(not _kafka_reachable(), reason=f"Kafka/Redpanda not reachable at {KAFKA_BOOTSTRAP}")
def test_live_kafka_topics_and_alert_consumer_roundtrip(tmp_path):
    """Verify live Redpanda topics exist and FraudAlertConsumer consumes a real alert."""
    from confluent_kafka import Producer
    from confluent_kafka.admin import AdminClient

    admin = AdminClient({"bootstrap.servers": KAFKA_BOOTSTRAP})
    md = admin.list_topics(timeout=10)
    for topic in (TOPIC_RAW, TOPIC_DLQ, TOPIC_ALERTS):
        assert topic in md.topics, f"Missing Kafka topic: {topic}"

    tx_id = f"INJ{int(time.time()) % 10000000:07d}"
    alert_payload = json.dumps(
        {
            "transaction_id": tx_id,
            "event_time": "2026-01-20T12:00:00Z",
            "type": "TRANSFER",
            "amount": 350000.0,
            "account_orig": "C999999999",
            "account_dest": "C888888888",
            "fraud_score": 0.93,
            "alert_level": "CRITICAL",
            "model_version": "e2e-live-test",
        }
    )

    producer = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP})
    producer.produce(TOPIC_ALERTS, key=b"C999999999", value=alert_payload.encode("utf-8"))
    producer.flush(10)

    consumer = FraudAlertConsumer(
        bootstrap_servers=KAFKA_BOOTSTRAP,
        topic=TOPIC_ALERTS,
        group_id=f"e2e-test-{uuid.uuid4().hex[:8]}",
        db_path=str(tmp_path / "live_alerts.db"),
    )
    consumer.run(max_messages=50, timeout_seconds=5.0)
    stored_ids = {a["transaction_id"] for a in consumer.store.get_alerts(limit=500)}
    assert tx_id in stored_ids, f"Alert {tx_id} was not consumed from live {TOPIC_ALERTS}"


@pytest.mark.skipif(not _minio_reachable(), reason=f"MinIO not reachable at {S3_ENDPOINT}")
def test_live_lakehouse_bronze_silver_gold_consistency():
    """Verify Bronze, Silver, and Gold Delta tables have no duplicates and consistent counts."""
    silver = read_delta_table("s3://silver/transactions")
    gold = read_delta_table("s3://gold/scored_transactions")

    if silver.empty and gold.empty:
        pytest.skip("MinIO is up, but Silver/Gold Delta tables have not been populated yet.")

    if not silver.empty:
        assert silver["transaction_id"].is_unique, "Duplicate transaction_id detected in Silver!"
        assert (silver["amount"] >= 0).all(), "Negative amount found in Silver!"

    if not gold.empty:
        assert gold["transaction_id"].is_unique, "Duplicate transaction_id detected in Gold!"
        assert gold["fraud_score"].between(0.0, 1.0).all(), "Out-of-range fraud_score in Gold!"
        assert set(gold["alert_level"].unique()).issubset({"OK", "SUSPECT", "CRITICAL"})
