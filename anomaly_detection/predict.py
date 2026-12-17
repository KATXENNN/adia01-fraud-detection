"""Batch anomaly scoring & comparison against the supervised fraud model (Task B1).

Usage (Windows PowerShell):
  python -m anomaly_detection.predict --input data/processed/test.parquet --limit 50000
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from anomaly_detection.model import DEFAULT_MODEL_PATH, FraudAnomalyDetector
from anomaly_detection.train import evaluate_anomalies_against_ground_truth

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("anomaly_detection.predict")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PARQUET = REPO_ROOT / "data" / "monitoring" / "anomaly_scored.parquet"
DEFAULT_SUMMARY_JSON = REPO_ROOT / "data" / "monitoring" / "anomaly_summary.json"


def compare_with_supervised(
    anomaly_df: pd.DataFrame,
    supervised_df: pd.DataFrame | None = None,
    suspect_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compare unsupervised Isolation Forest anomalies against supervised fraud predictions."""
    if supervised_df is None or supervised_df.empty or anomaly_df.empty:
        return {"available": False}
    if "transaction_id" not in anomaly_df.columns or "transaction_id" not in supervised_df.columns:
        return {"available": False}

    merged = anomaly_df[["transaction_id", "is_anomaly", "anomaly_score"]].merge(
        supervised_df[["transaction_id", "fraud_score", "alert_level"]],
        on="transaction_id",
        how="inner",
    )
    if merged.empty:
        return {"available": False}

    sup_flag = merged["fraud_score"] >= suspect_threshold
    anom_flag = merged["is_anomaly"] == 1
    both = int((sup_flag & anom_flag).sum())
    anom_only = int((~sup_flag & anom_flag).sum())
    sup_only = int((sup_flag & ~anom_flag).sum())
    neither = int((~sup_flag & ~anom_flag).sum())

    return {
        "available": True,
        "n_matched": int(len(merged)),
        "both_flagged": both,
        "anomaly_only": anom_only,
        "supervised_only": sup_only,
        "neither": neither,
        "agreement_rate": float((both + neither) / len(merged)),
    }


def run_prediction(
    input_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    output_parquet: str | Path = DEFAULT_OUTPUT_PARQUET,
    summary_json: str | Path = DEFAULT_SUMMARY_JSON,
    limit: int = 50_000,
) -> dict[str, Any]:
    """Score transactions from a Parquet file and save anomaly outputs for the dashboard."""
    detector = FraudAnomalyDetector.load(model_path)
    df = pd.read_parquet(input_path)
    if limit and len(df) > limit:
        df = df.head(limit)

    scored = detector.score_dataframe(df)
    summary = evaluate_anomalies_against_ground_truth(scored)
    summary["scored_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary["input_source"] = str(input_path)
    summary["by_type"] = (
        scored.groupby("type", as_index=False)
        .agg(
            total=("is_anomaly", "count"),
            anomalies=("is_anomaly", "sum"),
            mean_score=("anomaly_score", "mean"),
        )
        .assign(anomaly_rate=lambda d: d["anomalies"] / d["total"].clip(lower=1))
        .to_dict(orient="records")
    )

    out_pq = Path(output_parquet)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    keep_cols = [
        c
        for c in [
            "transaction_id",
            "event_time",
            "type",
            "amount",
            "account_orig",
            "account_dest",
            "anomaly_score",
            "is_anomaly",
            "anomaly_label",
            "is_fraud",
        ]
        if c in scored.columns
    ]
    # Persist top anomalies + sample for fast dashboard loading
    anomalies_only = scored[scored["is_anomaly"] == 1][keep_cols].sort_values(
        "anomaly_score", ascending=False
    )
    anomalies_only.head(5000).to_parquet(out_pq, index=False)

    out_json = Path(summary_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Anomaly scoring complete: %d/%d flagged as anomalies.", summary["n_anomalies"], summary["n_evaluated"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score transactions with Isolation Forest.")
    parser.add_argument("--input", default=str(REPO_ROOT / "data" / "processed" / "test.parquet"))
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PARQUET))
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY_JSON))
    parser.add_argument("--limit", type=int, default=50_000)
    args = parser.parse_args()

    run_prediction(
        input_path=args.input,
        model_path=args.model,
        output_parquet=args.output,
        summary_json=args.summary,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
