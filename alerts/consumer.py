"""Continuous Kafka/Redpanda consumer for the `fraud.alerts` topic (Task A2).

Consumes alerts published by Zakariya's `job3_silver_to_gold.py`, validates and
deduplicates them via `AlertStore` (SQLite WAL), and makes them immediately available
to the Streamlit dashboard without blocking the UI.

Usage (Windows PowerShell):
  python -m alerts.consumer
  python -m alerts.consumer --bootstrap localhost:19092 --group-id adia01-alert-consumer
  python -m alerts.consumer --max-messages 50 --timeout 15
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repository root is on sys.path whether run as `python -m alerts.consumer` or `python alerts/consumer.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alerts.alert_processor import AlertStore, DEFAULT_ALERTS_DB, parse_and_validate_alert
from common.config import KAFKA_BOOTSTRAP
from common.schemas import TOPIC_ALERTS

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("alerts.consumer")


class FraudAlertConsumer:
    """Resilient Redpanda/Kafka consumer for `fraud.alerts`."""

    def __init__(
        self,
        bootstrap_servers: str = KAFKA_BOOTSTRAP,
        topic: str = TOPIC_ALERTS,
        group_id: str = "adia01-fraud-alert-consumer",
        db_path: str = DEFAULT_ALERTS_DB,
        auto_offset_reset: str = "earliest",
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.group_id = group_id
        self.auto_offset_reset = auto_offset_reset
        self.store = AlertStore(db_path)
        self._running = False
        self._seen_ids: set[str] = set()
        self.metrics: dict[str, int] = {
            "consumed": 0,
            "stored": 0,
            "duplicates": 0,
            "malformed": 0,
            "errors": 0,
        }

    def handle_raw_message(
        self,
        raw_value: bytes | str | None,
        partition: int | None = None,
        offset: int | None = None,
    ) -> str:
        """Process a single raw Kafka message payload. Returns status string."""
        self.metrics["consumed"] += 1
        if raw_value is None:
            self.metrics["malformed"] += 1
            self.store.record_malformed("", "empty_payload", partition, offset)
            logger.warning("Malformed alert (p=%s off=%s): empty_payload", partition, offset)
            return "malformed"

        record, err = parse_and_validate_alert(
            raw_value, kafka_partition=partition, kafka_offset=offset
        )
        if err or record is None:
            self.metrics["malformed"] += 1
            text = (
                raw_value.decode("utf-8", errors="replace")
                if isinstance(raw_value, bytes)
                else str(raw_value)
            )
            self.store.record_malformed(text, err or "unknown_error", partition, offset)
            logger.warning("Malformed alert (p=%s off=%s): %s", partition, offset, err)
            return "malformed"

        if record.transaction_id in self._seen_ids:
            self.metrics["duplicates"] += 1
            return "duplicate"

        inserted = self.store.save_alert(record)
        self._seen_ids.add(record.transaction_id)
        if inserted:
            self.metrics["stored"] += 1
            logger.info(
                "[%s] tx=%s type=%s amount=%.2f score=%.4f model=%s",
                record.alert_level,
                record.transaction_id,
                record.type,
                record.amount,
                record.fraud_score,
                record.model_version,
            )
            return "stored"

        self.metrics["duplicates"] += 1
        return "duplicate"

    def stop(self, *_args: Any) -> None:
        logger.info("Shutdown signal received; stopping FraudAlertConsumer...")
        self._running = False

    def run(
        self,
        max_messages: int = 0,
        timeout_seconds: float = 0.0,
        poll_interval: float = 1.0,
    ) -> dict[str, int]:
        """Run the consumer loop until stopped or limits reached."""
        from confluent_kafka import Consumer, KafkaError

        conf = {
            "bootstrap.servers": self.bootstrap_servers,
            "group.id": self.group_id,
            "auto.offset.reset": self.auto_offset_reset,
            "enable.auto.commit": False,
        }
        consumer = Consumer(conf)
        consumer.subscribe([self.topic])
        self._running = True
        deadline = time.monotonic() + timeout_seconds if timeout_seconds > 0 else None

        logger.info(
            "FraudAlertConsumer listening on %s / %s (group=%s, db=%s)",
            self.bootstrap_servers,
            self.topic,
            self.group_id,
            self.store.db_path,
        )

        try:
            while self._running:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                if max_messages > 0 and self.metrics["consumed"] >= max_messages:
                    break

                msg = consumer.poll(poll_interval)
                if msg is None:
                    continue
                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    self.metrics["errors"] += 1
                    logger.error("Kafka consumer error: %s", msg.error())
                    continue

                self.handle_raw_message(
                    msg.value(),
                    partition=msg.partition(),
                    offset=msg.offset(),
                )
                consumer.commit(message=msg, asynchronous=False)
        finally:
            consumer.close()
            logger.info("FraudAlertConsumer closed. Metrics: %s", self.metrics)
        return dict(self.metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Consume real-time fraud alerts from Kafka/Redpanda.")
    parser.add_argument("--bootstrap", default=KAFKA_BOOTSTRAP, help="Kafka bootstrap servers.")
    parser.add_argument("--topic", default=TOPIC_ALERTS, help="Kafka alerts topic (default: fraud.alerts).")
    parser.add_argument("--group-id", default=os.getenv("ALERTS_GROUP_ID", "adia01-fraud-alert-consumer"))
    parser.add_argument("--db-path", default=DEFAULT_ALERTS_DB, help="SQLite DB path for persisted alerts.")
    parser.add_argument("--max-messages", type=int, default=0, help="Stop after N messages (0 = infinite).")
    parser.add_argument("--timeout", type=float, default=0.0, help="Stop after N seconds (0 = infinite).")
    args = parser.parse_args()

    consumer = FraudAlertConsumer(
        bootstrap_servers=args.bootstrap,
        topic=args.topic,
        group_id=args.group_id,
        db_path=args.db_path,
    )
    signal.signal(signal.SIGINT, consumer.stop)
    signal.signal(signal.SIGTERM, consumer.stop)
    consumer.run(max_messages=args.max_messages, timeout_seconds=args.timeout)


if __name__ == "__main__":
    main()
