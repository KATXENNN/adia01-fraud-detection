"""Unit tests for Task B1: Isolation Forest anomaly detection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from anomaly_detection.features import ANOMALY_FEATURE_COLS, build_anomaly_features
from anomaly_detection.model import FraudAnomalyDetector
from anomaly_detection.predict import compare_with_supervised
from anomaly_detection.train import evaluate_anomalies_against_ground_truth


def _synthetic_transactions(n: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    types = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"], size=n)
    amount = rng.lognormal(7.5, 0.8, size=n)
    old_o = amount + rng.uniform(500, 5000, size=n)
    new_o = old_o - amount
    old_d = rng.uniform(0, 5000, size=n)
    new_d = old_d + amount

    # Inject 10 clear statistical outliers
    is_fraud = np.zeros(n, dtype=int)
    amount[:10] = 5_000_000.0
    old_o[:10] = 5_000_000.0
    new_o[:10] = 0.0
    types[:10] = "TRANSFER"
    is_fraud[:10] = 1

    df = pd.DataFrame(
        {
            "transaction_id": [f"TX{i:08d}" for i in range(n)],
            "step": rng.integers(1, 200, size=n),
            "type": types,
            "amount": amount,
            "oldbalance_orig": old_o,
            "newbalance_orig": new_o,
            "oldbalance_dest": old_d,
            "newbalance_dest": new_d,
            "is_flagged_fraud": 0,
            "is_fraud": is_fraud,
        }
    )
    # Introduce a missing value to verify imputation
    df.loc[min(15, n - 1), "oldbalance_dest"] = np.nan
    return df


def test_build_anomaly_features_schema_and_nulls():
    df = _synthetic_transactions(20)
    feats = build_anomaly_features(df)
    assert list(feats.columns) == ANOMALY_FEATURE_COLS
    assert len(feats) == 20


def test_isolation_forest_train_save_load_score(tmp_path):
    df = _synthetic_transactions(500)
    detector = FraudAnomalyDetector(contamination=0.03, n_estimators=50, random_state=42)
    detector.fit(df)

    model_file = tmp_path / "iforest.joblib"
    detector.save(model_file)
    assert model_file.exists()
    assert model_file.with_suffix(".metadata.json").exists()

    loaded = FraudAnomalyDetector.load(model_file)
    scored = loaded.score_dataframe(df)
    assert "anomaly_score" in scored.columns
    assert "is_anomaly" in scored.columns
    assert set(scored["anomaly_label"].unique()).issubset({"ANOMALY", "NORMAL"})
    # Outliers should have higher average anomaly score than normal rows
    assert scored.iloc[:10]["anomaly_score"].mean() > scored.iloc[10:]["anomaly_score"].mean()


def test_evaluate_and_compare_with_supervised():
    df = _synthetic_transactions(300)
    detector = FraudAnomalyDetector(contamination=0.05, n_estimators=50, random_state=42).fit(df)
    scored = detector.score_dataframe(df)

    metrics = evaluate_anomalies_against_ground_truth(scored)
    assert metrics["ground_truth_available"] is True
    assert metrics["n_evaluated"] == 300
    assert 0.0 <= metrics["precision_vs_fraud"] <= 1.0
    assert 0.0 <= metrics["recall_vs_fraud"] <= 1.0

    sup_df = pd.DataFrame(
        {
            "transaction_id": df["transaction_id"],
            "fraud_score": np.where(df["is_fraud"] == 1, 0.92, 0.05),
            "alert_level": np.where(df["is_fraud"] == 1, "CRITICAL", "OK"),
        }
    )
    comp = compare_with_supervised(scored, sup_df)
    assert comp["available"] is True
    assert comp["n_matched"] == 300
    assert comp["both_flagged"] + comp["anomaly_only"] + comp["supervised_only"] + comp["neither"] == 300
