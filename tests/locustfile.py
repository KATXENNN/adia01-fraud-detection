"""Task A4: Load Testing with Locust (Kafka Ingestion Throughput + Streamlit Dashboard).

Supports two load-testing user classes:
  1. `KafkaTransactionLoadUser`: Publishes valid PaySim transactions (and optional corrupt
     messages) into `transactions.raw` at configurable concurrency, measuring Kafka produce
     latency and throughput in Locust.
  2. `DashboardLoadUser`: Exercises the Streamlit dashboard HTTP health and main page endpoints.

Usage (Windows PowerShell):
  # Headless load test (10 users, spawn rate 2/s, duration 30s, export CSV + HTML):
  locust -f tests/locustfile.py --headless -u 10 -r 2 -t 30s --host http://localhost:8502 --csv data/monitoring/load_test --html data/monitoring/load_test_report.html

  # Interactive Web UI (http://localhost:8089):
  locust -f tests/locustfile.py --host http://localhost:8502

  # Kafka ingestion only:
  locust -f tests/locustfile.py KafkaTransactionLoadUser --headless -u 5 -r 5 -t 20s
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

from locust import HttpUser, User, between, events, task

from common.config import KAFKA_BOOTSTRAP
from common.schemas import TOPIC_RAW

SAMPLE_FILE = Path(__file__).resolve().parents[1] / "data" / "processed" / "sample_messages.jsonl"
CORRUPT_RATIO = float(os.getenv("LOAD_TEST_CORRUPT_RATIO", "0.01"))


def _load_sample_messages() -> list[dict]:
    if not SAMPLE_FILE.exists():
        return [
            {
                "transaction_id": "TX00000001",
                "event_time": "2026-01-16T17:02:14Z",
                "step": 378,
                "type": "TRANSFER",
                "amount": 12500.0,
                "account_orig": "C100000001",
                "oldbalance_orig": 50000.0,
                "newbalance_orig": 37500.0,
                "account_dest": "C200000001",
                "oldbalance_dest": 0.0,
                "newbalance_dest": 12500.0,
                "is_flagged_fraud": 0,
            }
        ]
    with SAMPLE_FILE.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


SAMPLE_POOL = _load_sample_messages()


class KafkaTransactionLoadUser(User):
    """Locust virtual user publishing banking transactions to Kafka `transactions.raw`."""

    wait_time = between(0.01, 0.05)

    def on_start(self) -> None:
        from confluent_kafka import Producer

        self._delivery_errors = 0
        self._counter = 0
        self._producer = Producer(
            {
                "bootstrap.servers": os.getenv("KAFKA_BOOTSTRAP", KAFKA_BOOTSTRAP),
                "linger.ms": 5,
                "compression.type": "lz4",
                "acks": "1",
            }
        )

    def _on_delivery(self, err, _msg) -> None:
        if err is not None:
            self._delivery_errors += 1
            events.request.fire(
                request_type="KAFKA",
                name="kafka_delivery_error",
                response_time=0.0,
                response_length=0,
                exception=RuntimeError(str(err)),
            )

    def on_stop(self) -> None:
        if hasattr(self, "_producer") and self._producer is not None:
            self._producer.flush(5)

    @task(10)
    def send_transaction(self) -> None:
        self._counter += 1
        template = dict(random.choice(SAMPLE_POOL))
        template["transaction_id"] = f"TX{random.randint(70000000, 99999999)}"
        template["produced_at"] = int(time.time() * 1000)

        if random.random() < CORRUPT_RATIO:
            payload = b"{corrupt_load_test_json"
            name = "kafka_produce_corrupt"
        else:
            payload = json.dumps(template).encode("utf-8")
            name = "kafka_produce_valid"

        start = time.perf_counter()
        err_exc: Exception | None = None
        try:
            self._producer.produce(
                TOPIC_RAW,
                key=str(template["account_orig"]).encode("utf-8"),
                value=payload,
                on_delivery=self._on_delivery,
            )
            self._producer.poll(0)
        except Exception as exc:
            err_exc = exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        events.request.fire(
            request_type="KAFKA",
            name=name,
            response_time=elapsed_ms,
            response_length=len(payload),
            exception=err_exc,
        )


class DashboardLoadUser(HttpUser):
    """Locust virtual user testing the Streamlit dashboard responsiveness."""

    wait_time = between(1.0, 3.0)

    @task(3)
    def check_health(self) -> None:
        self.client.get("/_stcore/health", name="dashboard_health")

    @task(1)
    def load_home(self) -> None:
        self.client.get("/", name="dashboard_home")
