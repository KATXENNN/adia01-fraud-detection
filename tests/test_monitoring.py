"""Unit tests for Task B3: Evidently data drift, quality, and concept-drift separation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from monitoring.drift import analyze_data_drift, compute_data_quality
from monitoring.evidently_reports import generate_evidently_report
from monitoring.performance import (
    compute_delayed_window_metrics,
    detect_performance_degradation,
    load_simulation_metrics_24h,
    load_youssef_benchmarks,
)


def _make_df(n: int = 400, amount_scale: float = 1.0, seed: int = 42, with_labels: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    types = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"], size=n)
    amount = rng.lognormal(7.5, 0.7, size=n) * amount_scale
    old_o = amount + rng.uniform(500, 5000, size=n)
    new_o = old_o - amount
    old_d = rng.uniform(0, 5000, size=n)
    new_d = old_d + amount
    base_ts = pd.Timestamp("2026-01-16T00:00:00Z")
    ts = [base_ts + pd.Timedelta(seconds=int(i * 30)) for i in range(n)]

    data = {
        "transaction_id": [f"TX{i:08d}" for i in range(n)],
        "event_time": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in ts],
        "step": rng.integers(1, 200, size=n),
        "type": types,
        "amount": amount,
        "oldbalance_orig": old_o,
        "newbalance_orig": new_o,
        "oldbalance_dest": old_d,
        "newbalance_dest": new_d,
    }
    if with_labels:
        data["is_fraud"] = (rng.random(n) < 0.02).astype(int)
    return pd.DataFrame(data)


def test_no_drift_for_same_distribution():
    ref = _make_df(400, amount_scale=1.0, seed=1)
    cur = _make_df(400, amount_scale=1.0, seed=2)
    res = analyze_data_drift(ref, cur)

    assert res["data_drift"]["dataset_drift_detected"] is False
    assert res["data_drift"]["features"]["amount"]["drift_detected"] is False
    assert res["concept_drift"]["evaluated"] is False
    assert res["concept_drift"]["detected"] is False


def test_drift_detected_without_claiming_concept_drift():
    ref = _make_df(400, amount_scale=1.0, seed=1, with_labels=False)
    cur = _make_df(400, amount_scale=50.0, seed=2, with_labels=False)
    cur["type"] = "TRANSFER"

    res = analyze_data_drift(ref, cur)
    assert res["data_drift"]["features"]["amount"]["drift_detected"] is True
    assert res["data_drift"]["transaction_type_drift"]["drift_detected"] is True
    assert res["data_drift"]["dataset_drift_detected"] is True
    # Critical rule: NEVER claim concept drift from feature drift alone
    assert res["concept_drift"]["evaluated"] is False
    assert res["concept_drift"]["detected"] is False


def test_data_quality_detects_issues():
    df = _make_df(50)
    df.loc[0, "amount"] = -100.0
    df.loc[1, "transaction_id"] = df.loc[2, "transaction_id"]
    df.loc[3, "type"] = "INVALID_TYPE"
    df.loc[4, "oldbalance_orig"] = np.nan

    q = compute_data_quality(df)
    assert q["negative_amounts"] == 1
    assert q["duplicate_transaction_ids"] == 1
    assert q["unknown_types"] == 1
    assert q["missing_value_rates"]["oldbalance_orig"] > 0


def test_generate_evidently_report_writes_json_and_html(tmp_path):
    ref = _make_df(300, amount_scale=1.0, seed=10)
    cur = _make_df(300, amount_scale=5.0, seed=20)
    html_out = tmp_path / "drift.html"
    json_out = tmp_path / "drift.json"

    summary = generate_evidently_report(ref, cur, html_output=html_out, json_output=json_out)
    assert json_out.exists()
    assert "data_drift" in summary
    if summary["evidently"]["status"] == "generated":
        assert html_out.exists()


def test_youssef_benchmarks_and_simulation_24h_load():
    bm = load_youssef_benchmarks()
    assert bm["available"] is True
    assert 0.90 < bm["critical_precision_val"] < 0.93
    assert 0.80 < bm["critical_precision_test"] < 0.85
    assert bm["thresholds_model_a"]["CRITICAL"] == 0.939
    assert bm["thresholds_model_a"]["SUSPECT"] == 0.645

    sim_24h = load_simulation_metrics_24h()
    assert not sim_24h.empty
    assert {"fenetre_debut", "niveau", "precision", "rappel", "en_attente_label", "est_fallback"}.issubset(
        sim_24h.columns
    )


def test_delayed_label_metrics_respect_24h_delay_and_null_precision():
    # Day 1 (labeled, > 24h before ref) + Day 3 (pending label, < 24h before ref)
    scored = pd.DataFrame(
        [
            {
                "transaction_id": "TX1",
                "event_ts": "2026-01-16T01:00:00Z",
                "fraud_score": 0.96,
                "alert_level": "CRITICAL",
                "model_version": "xgb-paysim-A2",
            },
            {
                "transaction_id": "TX2",
                "event_ts": "2026-01-16T02:00:00Z",
                "fraud_score": 0.95,
                "alert_level": "CRITICAL",
                "model_version": "xgb-paysim-A2",
            },
            {
                "transaction_id": "TX3",
                "event_ts": "2026-01-18T12:00:00Z",
                "fraud_score": 0.97,
                "alert_level": "CRITICAL",
                "model_version": "xgb-paysim-A2",
            },
        ]
    )
    gt = pd.DataFrame(
        [
            {"transaction_id": "TX1", "is_fraud": 1},
            {"transaction_id": "TX2", "is_fraud": 0},
            {"transaction_id": "TX3", "is_fraud": 1},
        ]
    )

    m = compute_delayed_window_metrics(scored, gt, window_hours=24, label_delay_hours=24.0)
    crit = m[m["niveau"] == "CRITICAL"].sort_values("fenetre_debut")
    assert len(crit) == 2

    # Window 1 (2026-01-16): 2 labeled alerts (1 TP, 1 FP) -> precision = 0.5, recall = 1.0
    w1 = crit.iloc[0]
    assert w1["transactions_etiquetees"] == 2
    assert w1["en_attente_label"] == 0
    assert w1["precision"] == 0.5
    assert w1["rappel"] == 1.0

    # Window 2 (2026-01-18): within 24h of max event_ts -> pending label -> precision & recall MUST be NaN (never 0!)
    w2 = crit.iloc[1]
    assert w2["transactions_etiquetees"] == 0
    assert w2["en_attente_label"] == 1
    assert pd.isna(w2["precision"])
    assert pd.isna(w2["rappel"])

    # Degradation detector must catch CRITICAL precision = 0.50 (< 0.8268) AND pending labels!
    warns = detect_performance_degradation(m)
    codes = {w["code"] for w in warns}
    assert "CRITICAL_PRECISION_DEGRADATION" in codes
    assert "HIGH_PENDING_LABELS" in codes
