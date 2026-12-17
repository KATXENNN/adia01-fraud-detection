"""Train & evaluate the Isolation Forest anomaly detector on PaySim data (Task B1).

Usage (Windows PowerShell):
  python -m anomaly_detection.train --sample 150000 --eval-sample 100000
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from anomaly_detection.model import DEFAULT_MODEL_PATH, FraudAnomalyDetector

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("anomaly_detection.train")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_DATA = REPO_ROOT / "data" / "processed" / "train.parquet"
DEFAULT_EVAL_DATA = REPO_ROOT / "data" / "processed" / "val.parquet"
DEFAULT_METRICS_PATH = REPO_ROOT / "models" / "anomaly_detection" / "metrics.json"


def evaluate_anomalies_against_ground_truth(
    scored_df: pd.DataFrame,
    label_col: str = "is_fraud",
) -> dict[str, Any]:
    """Evaluate Isolation Forest predictions against ground truth when labels exist.

    An anomaly is NOT automatically a confirmed fraud; these metrics measure how well
    unsupervised statistical anomalies overlap with confirmed fraud labels.
    """
    n_total = int(len(scored_df))
    n_anomalies = int(scored_df["is_anomaly"].sum()) if n_total else 0
    result: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_evaluated": n_total,
        "n_anomalies": n_anomalies,
        "anomaly_rate": (n_anomalies / n_total) if n_total else 0.0,
        "mean_anomaly_score": float(scored_df["anomaly_score"].mean()) if n_total else 0.0,
        "p95_anomaly_score": float(np.percentile(scored_df["anomaly_score"], 95)) if n_total else 0.0,
        "ground_truth_available": False,
    }

    if label_col in scored_df.columns and scored_df[label_col].notna().any():
        labeled = scored_df.dropna(subset=[label_col])
        y_true = labeled[label_col].astype(int).to_numpy()
        y_pred = labeled["is_anomaly"].astype(int).to_numpy()
        y_score = labeled["anomaly_score"].astype(float).to_numpy()

        n_pos = int(y_true.sum())
        result["ground_truth_available"] = True
        result["n_labeled"] = int(len(labeled))
        result["n_confirmed_frauds"] = n_pos
        result["precision_vs_fraud"] = float(precision_score(y_true, y_pred, zero_division=0))
        result["recall_vs_fraud"] = float(recall_score(y_true, y_pred, zero_division=0))
        result["f1_vs_fraud"] = float(f1_score(y_true, y_pred, zero_division=0))
        if n_pos > 0 and n_pos < len(y_true):
            result["auc_pr_vs_fraud"] = float(average_precision_score(y_true, y_score))
            result["auc_roc_vs_fraud"] = float(roc_auc_score(y_true, y_score))
        else:
            result["auc_pr_vs_fraud"] = None
            result["auc_roc_vs_fraud"] = None

    return result


def train_and_evaluate(
    train_path: str | Path = DEFAULT_TRAIN_DATA,
    eval_path: str | Path = DEFAULT_EVAL_DATA,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    sample_size: int = 150_000,
    eval_sample_size: int = 100_000,
    contamination: float = 0.01,
    n_estimators: int = 150,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Isolation Forest on `train_path`, evaluate on `eval_path`, save model & metrics."""
    logger.info("Loading training data from %s ...", train_path)
    train_df = pd.read_parquet(train_path)
    if sample_size and len(train_df) > sample_size:
        train_df = train_df.sample(n=sample_size, random_state=random_state)

    detector = FraudAnomalyDetector(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    logger.info(
        "Training Isolation Forest on %d rows (contamination=%.4f, n_estimators=%d)...",
        len(train_df),
        contamination,
        n_estimators,
    )
    detector.fit(train_df)
    saved_path = detector.save(model_path)
    logger.info("Saved model to %s", saved_path)

    eval_df = pd.read_parquet(eval_path)
    if eval_sample_size and len(eval_df) > eval_sample_size:
        # Keep chronological or stratified sample preserving frauds for meaningful evaluation
        frauds = eval_df[eval_df["is_fraud"] == 1] if "is_fraud" in eval_df.columns else pd.DataFrame()
        normals = eval_df[eval_df["is_fraud"] == 0] if "is_fraud" in eval_df.columns else eval_df
        n_norm = max(eval_sample_size - len(frauds), 0)
        if len(normals) > n_norm:
            normals = normals.sample(n=n_norm, random_state=random_state)
        eval_df = pd.concat([frauds, normals], ignore_index=True)

    scored_eval = detector.score_dataframe(eval_df)
    metrics = evaluate_anomalies_against_ground_truth(scored_eval)
    metrics["model_metadata"] = detector.metadata
    metrics["train_source"] = str(train_path)
    metrics["eval_source"] = str(eval_path)

    out_metrics = Path(metrics_path)
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Evaluation metrics saved to %s: %s", out_metrics, json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Isolation Forest anomaly detection model.")
    parser.add_argument("--train", default=str(DEFAULT_TRAIN_DATA))
    parser.add_argument("--eval", default=str(DEFAULT_EVAL_DATA))
    parser.add_argument("--model-out", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--metrics-out", default=str(DEFAULT_METRICS_PATH))
    parser.add_argument("--sample", type=int, default=150_000, help="Max training rows (0 = all).")
    parser.add_argument("--eval-sample", type=int, default=100_000, help="Max eval rows (0 = all).")
    parser.add_argument("--contamination", type=float, default=0.01)
    parser.add_argument("--n-estimators", type=int, default=150)
    args = parser.parse_args()

    train_and_evaluate(
        train_path=args.train,
        eval_path=args.eval,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
        sample_size=args.sample,
        eval_sample_size=args.eval_sample,
        contamination=args.contamination,
        n_estimators=args.n_estimators,
    )


if __name__ == "__main__":
    main()
