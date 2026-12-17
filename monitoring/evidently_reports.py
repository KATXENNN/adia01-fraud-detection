"""Evidently Data Drift & Data Quality Report Generator (Task B3).

Generates:
  1. Interactive Evidently HTML report (`data/monitoring/evidently_data_drift.html`)
  2. Structured JSON summary (`data/monitoring/drift_summary.json`) for the Streamlit dashboard

Usage (Windows PowerShell):
  python -m monitoring.evidently_reports --sample 50000
  python -m monitoring.evidently_reports --from-silver --sample 50000
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from kpi.queries import read_delta_table
from monitoring.drift import MONITORED_NUMERIC_FEATURES, analyze_data_drift, prepare_drift_dataframe

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("monitoring.evidently_reports")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REF_PATH = REPO_ROOT / "data" / "processed" / "train.parquet"
DEFAULT_CUR_PATH = REPO_ROOT / "data" / "processed" / "test.parquet"
DEFAULT_HTML_OUT = REPO_ROOT / "data" / "monitoring" / "evidently_data_drift.html"
DEFAULT_JSON_OUT = REPO_ROOT / "data" / "monitoring" / "drift_summary.json"


def generate_evidently_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    html_output: str | Path = DEFAULT_HTML_OUT,
    json_output: str | Path = DEFAULT_JSON_OUT,
) -> dict[str, Any]:
    """Run Evidently DataDriftPreset + DataQualityPreset and save HTML + JSON summary."""
    summary = analyze_data_drift(reference_df, current_df)

    ref_prep = prepare_drift_dataframe(reference_df)[MONITORED_NUMERIC_FEATURES + ["type"]]
    cur_prep = prepare_drift_dataframe(current_df)[MONITORED_NUMERIC_FEATURES + ["type"]]

    html_path = Path(html_output)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    evidently_status = "not_run"

    try:
        from evidently.metric_preset import DataDriftPreset, DataQualityPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
        report.run(reference_data=ref_prep, current_data=cur_prep)
        report.save_html(str(html_path))
        evidently_dict = report.as_dict()
        evidently_status = "generated"

        # Extract Evidently's dataset-level drift summary if present
        for metric in evidently_dict.get("metrics", []):
            if metric.get("metric") == "DatasetDriftMetric":
                res = metric.get("result", {})
                summary["evidently"] = {
                    "status": "generated",
                    "html_path": str(html_path),
                    "dataset_drift": bool(res.get("dataset_drift", False)),
                    "share_of_drifted_columns": float(res.get("share_of_drifted_columns", 0.0)),
                    "number_of_drifted_columns": int(res.get("number_of_drifted_columns", 0)),
                    "number_of_columns": int(res.get("number_of_columns", 0)),
                }
                break
        if "evidently" not in summary:
            summary["evidently"] = {"status": evidently_status, "html_path": str(html_path)}
    except Exception as exc:
        logger.warning("Evidently HTML report generation skipped/failed: %s", exc)
        summary["evidently"] = {
            "status": f"unavailable: {type(exc).__name__}",
            "html_path": None,
        }

    json_path = Path(json_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Drift monitoring complete -> JSON: %s | HTML: %s (%s)",
        json_path,
        html_path,
        evidently_status,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Evidently Data Drift report.")
    parser.add_argument("--reference", default=str(DEFAULT_REF_PATH), help="Reference Parquet (train).")
    parser.add_argument("--current", default=str(DEFAULT_CUR_PATH), help="Current Parquet (test/prod).")
    parser.add_argument(
        "--from-silver",
        action="store_true",
        help="Read current production data from MinIO Delta table s3://silver/transactions.",
    )
    parser.add_argument("--sample", type=int, default=50_000, help="Max rows per split for fast reporting.")
    parser.add_argument("--html-out", default=str(DEFAULT_HTML_OUT))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON_OUT))
    args = parser.parse_args()

    ref_df = pd.read_parquet(args.reference)
    if args.sample and len(ref_df) > args.sample:
        ref_df = ref_df.sample(n=args.sample, random_state=42)

    if args.from_silver:
        cur_df = read_delta_table("s3://silver/transactions")
        if cur_df.empty:
            raise RuntimeError("s3://silver/transactions is empty or MinIO is unreachable.")
        if args.sample and len(cur_df) > args.sample:
            cur_df = cur_df.sample(n=args.sample, random_state=42)
    else:
        cur_df = pd.read_parquet(args.current)
        if args.sample and len(cur_df) > args.sample:
            cur_df = cur_df.sample(n=args.sample, random_state=42)

    generate_evidently_report(
        reference_df=ref_df,
        current_df=cur_df,
        html_output=args.html_out,
        json_output=args.json_out,
    )


if __name__ == "__main__":
    main()
