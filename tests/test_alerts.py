"""Unit tests for Task A2: Kafka fraud alert parsing, severity, dedup, and storage."""
from __future__ import annotations

import json

from alerts.alert_processor import AlertStore, classify_severity, parse_and_validate_alert
from alerts.consumer import FraudAlertConsumer


def _valid_alert(tx_id: str = "TX05408227", score: float = 0.91, level: str = "CRITICAL") -> str:
    return json.dumps(
        {
            "transaction_id": tx_id,
            "event_time": "2026-01-16T17:02:14Z",
            "type": "TRANSFER",
            "amount": 450000.0,
            "account_orig": "C111111111",
            "account_dest": "C222222222",
            "fraud_score": score,
            "alert_level": level,
            "model_version": "gbt-paysim-20260116",
        }
    )


def test_classify_severity_thresholds():
    assert classify_severity(0.10) is None
    assert classify_severity(0.499) is None
    assert classify_severity(0.50) == "SUSPECT"
    assert classify_severity(0.849) == "SUSPECT"
    assert classify_severity(0.85) == "CRITICAL"
    assert classify_severity(0.99) == "CRITICAL"


def test_parse_valid_suspect_and_critical():
    rec_crit, err = parse_and_validate_alert(_valid_alert("TX00000001", 0.91, "CRITICAL"))
    assert err is None
    assert rec_crit is not None
    assert rec_crit.alert_level == "CRITICAL"
    assert rec_crit.fraud_score == 0.91

    rec_susp, err = parse_and_validate_alert(_valid_alert("TX00000002", 0.62, "SUSPECT"))
    assert err is None
    assert rec_susp is not None
    assert rec_susp.alert_level == "SUSPECT"


def test_parse_optional_shap_explanation():
    payload = json.loads(_valid_alert("TX00000003", 0.88, "CRITICAL"))
    payload["shap_explanation"] = {"amount": 0.42, "orig_emptied": 0.35}
    rec, err = parse_and_validate_alert(json.dumps(payload))
    assert err is None
    assert rec is not None
    assert json.loads(rec.shap_explanation)["amount"] == 0.42


def test_parse_malformed_messages():
    assert parse_and_validate_alert(b"{bad json")[1].startswith("invalid_json")
    assert parse_and_validate_alert(b"[]")[1] == "payload_not_object"

    missing = json.loads(_valid_alert())
    del missing["amount"]
    assert parse_and_validate_alert(json.dumps(missing))[1] == "missing_field: amount"

    neg = json.loads(_valid_alert())
    neg["amount"] = -10.0
    assert parse_and_validate_alert(json.dumps(neg))[1] == "negative_amount"

    bad_score = json.loads(_valid_alert())
    bad_score["fraud_score"] = 1.5
    assert parse_and_validate_alert(json.dumps(bad_score))[1].startswith("fraud_score_out_of_range")

    bad_type = json.loads(_valid_alert())
    bad_type["type"] = "CRYPTO"
    assert parse_and_validate_alert(json.dumps(bad_type))[1].startswith("unknown_transaction_type")


def test_consumer_deduplication_and_persistence(tmp_path):
    db_file = tmp_path / "alerts.db"
    consumer = FraudAlertConsumer(db_path=str(db_file))

    assert consumer.handle_raw_message(_valid_alert("TX00000010", 0.92, "CRITICAL"), 0, 1) == "stored"
    assert consumer.handle_raw_message(_valid_alert("TX00000010", 0.92, "CRITICAL"), 0, 2) == "duplicate"
    assert consumer.handle_raw_message(_valid_alert("TX00000011", 0.60, "SUSPECT"), 0, 3) == "stored"
    assert consumer.handle_raw_message(b"{not json", 0, 4) == "malformed"

    stats = consumer.store.get_stats()
    assert stats == {
        "total_alerts": 2,
        "suspect_alerts": 1,
        "critical_alerts": 1,
        "malformed_messages": 1,
    }

    # Verify DB-level deduplication even across a fresh consumer restart
    consumer2 = FraudAlertConsumer(db_path=str(db_file))
    assert consumer2.handle_raw_message(_valid_alert("TX00000010", 0.92, "CRITICAL"), 0, 5) == "duplicate"

    crit_only = AlertStore(db_file).get_alerts(alert_level="CRITICAL")
    assert len(crit_only) == 1
    assert crit_only[0]["transaction_id"] == "TX00000010"
