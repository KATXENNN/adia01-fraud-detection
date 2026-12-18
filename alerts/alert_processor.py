"""Alert validation, severity handling, deduplication, and SQLite WAL storage (Task A2).

Respects Zakariya's `fraud.alerts` schema from `streaming/job3_silver_to_gold.py`:
  transaction_id, event_time, type, amount, account_orig, account_dest,
  fraud_score, alert_level, model_version, [optional: shap_explanation]

Does NOT create a second scoring system: Job 3's `fraud_score` and thresholds
(SUSPECT >= 0.5, CRITICAL >= 0.85) remain the single source of truth.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common.schemas import TX_TYPES

logger = logging.getLogger("alerts.processor")

THRESHOLD_SUSPECT = float(os.getenv("THRESHOLD_SUSPECT", "0.5"))
THRESHOLD_CRITICAL = float(os.getenv("THRESHOLD_CRITICAL", "0.85"))
DEFAULT_ALERTS_DB = os.getenv(
    "ALERTS_DB_PATH",
    str(Path(__file__).resolve().parents[1] / "data" / "alerts" / "fraud_alerts.db"),
)

VALID_SEVERITIES = {"SUSPECT", "CRITICAL"}


@dataclass(frozen=True)
class AlertRecord:
    transaction_id: str
    event_time: str
    type: str
    amount: float
    account_orig: str
    account_dest: str
    fraud_score: float
    alert_level: str
    model_version: str
    shap_explanation: str | None = None
    received_at: str = ""
    kafka_partition: int | None = None
    kafka_offset: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_severity(fraud_score: float) -> str | None:
    """Map a fraud score to SUSPECT / CRITICAL using the project's canonical thresholds."""
    if fraud_score >= THRESHOLD_CRITICAL:
        return "CRITICAL"
    if fraud_score >= THRESHOLD_SUSPECT:
        return "SUSPECT"
    return None


def parse_and_validate_alert(
    raw_payload: bytes | str,
    kafka_partition: int | None = None,
    kafka_offset: int | None = None,
) -> tuple[AlertRecord | None, str | None]:
    """Parse and validate a raw Kafka message from `fraud.alerts`.

    Returns `(AlertRecord, None)` on success, or `(None, error_reason)` if invalid.
    """
    if isinstance(raw_payload, bytes):
        try:
            text = raw_payload.decode("utf-8")
        except UnicodeDecodeError:
            return None, "invalid_utf8"
    elif isinstance(raw_payload, str):
        text = raw_payload
    else:
        return None, "invalid_payload_type"

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json: {exc.msg}"

    if not isinstance(data, dict):
        return None, "payload_not_object"

    required = ["transaction_id", "event_time", "type", "amount", "fraud_score"]
    for field in required:
        if field not in data or data[field] is None:
            return None, f"missing_field: {field}"

    tx_id = str(data["transaction_id"]).strip()
    if not tx_id:
        return None, "empty_transaction_id"

    tx_type = str(data["type"]).strip()
    if tx_type not in TX_TYPES:
        return None, f"unknown_transaction_type: {tx_type}"

    try:
        amount = float(data["amount"])
    except (TypeError, ValueError):
        return None, "invalid_amount"
    if amount < 0:
        return None, "negative_amount"

    try:
        fraud_score = float(data["fraud_score"])
    except (TypeError, ValueError):
        return None, "invalid_fraud_score"
    if not (0.0 <= fraud_score <= 1.0):
        return None, f"fraud_score_out_of_range: {fraud_score}"

    event_time = str(data["event_time"]).strip()
    try:
        datetime.fromisoformat(event_time.replace("Z", "+00:00"))
    except ValueError:
        return None, f"invalid_event_time: {event_time}"

    raw_level = data.get("alert_level")
    expected_level = classify_severity(fraud_score)
    if raw_level is not None:
        alert_level = str(raw_level).strip().upper()
        if alert_level not in VALID_SEVERITIES:
            return None, f"invalid_alert_level: {alert_level}"
    else:
        if expected_level is None:
            return None, f"score_below_suspect_threshold: {fraud_score}"
        alert_level = expected_level

    shap_raw = data.get("shap_explanation")
    shap_json: str | None = None
    if shap_raw is not None:
        shap_json = shap_raw if isinstance(shap_raw, str) else json.dumps(shap_raw)

    record = AlertRecord(
        transaction_id=tx_id,
        event_time=event_time,
        type=tx_type,
        amount=amount,
        account_orig=str(data.get("account_orig", "")),
        account_dest=str(data.get("account_dest", "")),
        fraud_score=fraud_score,
        alert_level=alert_level,
        model_version=str(data.get("model_version", "unknown")),
        shap_explanation=shap_json,
        received_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        kafka_partition=kafka_partition,
        kafka_offset=kafka_offset,
    )
    return record, None


class AlertStore:
    """Thread-safe, deduplicated SQLite (WAL mode) alert store shared with the dashboard."""

    def __init__(self, db_path: str | Path = DEFAULT_ALERTS_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fraud_alerts (
                    transaction_id TEXT PRIMARY KEY,
                    event_time TEXT NOT NULL,
                    type TEXT NOT NULL,
                    amount REAL NOT NULL,
                    account_orig TEXT,
                    account_dest TEXT,
                    fraud_score REAL NOT NULL,
                    alert_level TEXT NOT NULL,
                    model_version TEXT,
                    shap_explanation TEXT,
                    received_at TEXT NOT NULL,
                    kafka_partition INTEGER,
                    kafka_offset INTEGER
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_level ON fraud_alerts (alert_level)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_received ON fraud_alerts (received_at DESC)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS malformed_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    raw_payload TEXT,
                    error_reason TEXT NOT NULL,
                    kafka_partition INTEGER,
                    kafka_offset INTEGER,
                    received_at TEXT NOT NULL
                )
                """
            )

    def save_alert(self, alert: AlertRecord) -> bool:
        """Persist an alert. Returns True if newly inserted, False if duplicate."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO fraud_alerts (
                    transaction_id, event_time, type, amount,
                    account_orig, account_dest, fraud_score, alert_level,
                    model_version, shap_explanation, received_at,
                    kafka_partition, kafka_offset
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.transaction_id,
                    alert.event_time,
                    alert.type,
                    alert.amount,
                    alert.account_orig,
                    alert.account_dest,
                    alert.fraud_score,
                    alert.alert_level,
                    alert.model_version,
                    alert.shap_explanation,
                    alert.received_at,
                    alert.kafka_partition,
                    alert.kafka_offset,
                ),
            )
            return cur.rowcount > 0

    def record_malformed(
        self,
        raw_payload: str,
        error_reason: str,
        kafka_partition: int | None = None,
        kafka_offset: int | None = None,
    ) -> None:
        """Log a malformed message so errors remain visible and auditable."""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO malformed_alerts (
                    raw_payload, error_reason, kafka_partition, kafka_offset, received_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (raw_payload[:2000], error_reason, kafka_partition, kafka_offset, now),
            )

    def get_alerts(
        self,
        limit: int = 500,
        alert_level: str | None = None,
        tx_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query stored alerts with optional severity/type filtering."""
        clauses: list[str] = []
        params: list[Any] = []
        if alert_level and alert_level != "ALL":
            clauses.append("alert_level = ?")
            params.append(alert_level)
        if tx_type and tx_type != "ALL":
            clauses.append("type = ?")
            params.append(tx_type)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM fraud_alerts
            {where_sql}
            ORDER BY received_at DESC, event_time DESC
            LIMIT ?
        """
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> dict[str, int]:
        """Return summary counts of stored alerts and malformed messages."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM fraud_alerts").fetchone()[0]
            suspect = conn.execute(
                "SELECT COUNT(*) FROM fraud_alerts WHERE alert_level = 'SUSPECT'"
            ).fetchone()[0]
            critical = conn.execute(
                "SELECT COUNT(*) FROM fraud_alerts WHERE alert_level = 'CRITICAL'"
            ).fetchone()[0]
            malformed = conn.execute("SELECT COUNT(*) FROM malformed_alerts").fetchone()[0]
        return {
            "total_alerts": int(total),
            "suspect_alerts": int(suspect),
            "critical_alerts": int(critical),
            "malformed_messages": int(malformed),
        }
