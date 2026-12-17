"""Unit tests for Task A1: Gold KPI aggregations and edge-case handling."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kpi.queries import (
    compute_kpis_by_severity_pandas,
    compute_kpis_by_type_pandas,
    compute_kpis_pandas,
    compute_windowed_kpis_pandas,
)


def _sample_scored_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "transaction_id": "TX00000001",
                "event_ts": "2026-01-16T17:00:00Z",
                "type": "PAYMENT",
                "amount": 100.0,
                "fraud_score": 0.05,
                "alert_level": "OK",
                "model_version": "gbt-paysim-test",
            },
            {
                "transaction_id": "TX00000002",
                "event_ts": "2026-01-16T17:01:00Z",
                "type": "TRANSFER",
                "amount": 50000.0,
                "fraud_score": 0.65,
                "alert_level": "SUSPECT",
                "model_version": "gbt-paysim-test",
            },
            {
                "transaction_id": "TX00000003",
                "event_ts": "2026-01-16T17:02:00Z",
                "type": "CASH_OUT",
                "amount": 250000.0,
                "fraud_score": 0.92,
                "alert_level": "CRITICAL",
                "model_version": "gbt-paysim-test",
            },
            {
                "transaction_id": "TX00000004",
                "event_ts": "2026-01-16T18:00:00Z",
                "type": "CASH_OUT",
                "amount": 400.0,
                "fraud_score": 0.10,
                "alert_level": "OK",
                "model_version": "gbt-paysim-test",
            },
        ]
    )


def test_compute_kpis_without_ground_truth():
    df = _sample_scored_df()
    kpis = compute_kpis_pandas(df)

    assert kpis["total_transactions"] == 4
    assert kpis["suspicious_transactions"] == 2
    assert kpis["suspect_alerts"] == 1
    assert kpis["critical_alerts"] == 1
    assert kpis["confirmed_frauds"] is None
    assert kpis["confirmed_fraud_rate"] is None
    assert kpis["fraud_rate"] == pytest.approx(0.5)
    assert kpis["total_amount"] == pytest.approx(300500.0)
    assert kpis["suspicious_amount"] == pytest.approx(300000.0)
    # 4 transactions over 60 minutes -> 4/60 per min, 4 per hour
    assert kpis["tx_per_minute"] == pytest.approx(4 / 60.0)
    assert kpis["tx_per_hour"] == pytest.approx(4.0)


def test_compute_kpis_with_ground_truth():
    df = _sample_scored_df()
    gt = pd.DataFrame(
        [
            {"transaction_id": "TX00000001", "is_fraud": 0},
            {"transaction_id": "TX00000002", "is_fraud": 0},
            {"transaction_id": "TX00000003", "is_fraud": 1},
            {"transaction_id": "TX00000004", "is_fraud": 0},
        ]
    )
    kpis = compute_kpis_pandas(df, ground_truth=gt)
    assert kpis["confirmed_frauds"] == 1
    assert kpis["labeled_transactions"] == 4
    assert kpis["confirmed_fraud_rate"] == pytest.approx(0.25)


def test_compute_kpis_handles_empty_and_missing_values():
    empty_kpis = compute_kpis_pandas(pd.DataFrame())
    assert empty_kpis["total_transactions"] == 0
    assert empty_kpis["fraud_rate"] == 0.0
    assert empty_kpis["confirmed_frauds"] is None

    null_df = pd.DataFrame(
        [
            {
                "transaction_id": "TX1",
                "event_ts": None,
                "type": None,
                "amount": np.nan,
                "fraud_score": np.nan,
                "alert_level": None,
            }
        ]
    )
    kpis = compute_kpis_pandas(null_df)
    assert kpis["total_transactions"] == 1
    assert kpis["total_amount"] == 0.0
    assert kpis["suspicious_transactions"] == 0


def test_windowed_type_and_severity_aggregations():
    df = _sample_scored_df()

    hourly = compute_windowed_kpis_pandas(df, freq="1h")
    assert len(hourly) == 2
    assert hourly["total_transactions"].sum() == 4

    by_type = compute_kpis_by_type_pandas(df)
    cash_out = by_type[by_type["type"] == "CASH_OUT"].iloc[0]
    assert cash_out["total_transactions"] == 2
    assert cash_out["critical_alerts"] == 1
    assert cash_out["suspicious_amount"] == pytest.approx(250000.0)

    by_sev = compute_kpis_by_severity_pandas(df)
    assert set(by_sev["alert_level"]) == {"OK", "SUSPECT", "CRITICAL"}
    assert by_sev["share"].sum() == pytest.approx(1.0)
