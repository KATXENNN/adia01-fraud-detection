"""Host-side Delta Lake / MinIO query helpers and Pandas KPI calculations (Task A1).

Allows the Streamlit dashboard and Pytest suite to read Delta tables directly from MinIO
using `deltalake` (no Spark JVM needed on Windows) while staying 100% compatible with
the schemas written by Zakariya's Job 2/Job 3 and `kpi/aggregations.py`.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common.config import AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, S3_ENDPOINT

logger = logging.getLogger("kpi.queries")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GROUND_TRUTH = REPO_ROOT / "data" / "processed" / "ground_truth.parquet"
DEFAULT_INJECTED_FRAUDS = REPO_ROOT / "data" / "processed" / "injected_fraud_ids.txt"


def get_storage_options() -> dict[str, str]:
    """Return S3/MinIO storage options for `deltalake.DeltaTable`."""
    endpoint = os.getenv("S3_ENDPOINT") or os.getenv("MINIO_ENDPOINT") or S3_ENDPOINT
    access_key = os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("MINIO_ACCESS_KEY") or AWS_ACCESS_KEY_ID
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY") or os.getenv("MINIO_SECRET_KEY") or AWS_SECRET_ACCESS_KEY
    return {
        "AWS_ENDPOINT_URL": endpoint,
        "AWS_ACCESS_KEY_ID": access_key,
        "AWS_SECRET_ACCESS_KEY": secret_key,
        "AWS_REGION": "us-east-1",
        "AWS_ALLOW_HTTP": "true",
        "AWS_S3_ALLOW_UNSAFE_RENAME": "true",
    }


def _s3_port_open(endpoint_url: str, timeout: float = 0.35) -> bool:
    """Sub-millisecond TCP check on MinIO endpoint (avoids Windows IPv6 localhost stalls)."""
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(endpoint_url)
    host = parsed.hostname or "127.0.0.1"
    if host == "localhost":
        host = "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 9000)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _delta_log_exists(s3_uri: str) -> bool:
    """Fast check whether a Delta table's `_delta_log/` exists in MinIO before invoking deltalake."""
    cleaned = s3_uri.replace("s3a://", "").replace("s3://", "").strip("/")
    bucket, _, prefix = cleaned.partition("/")
    if not bucket:
        return False
    log_prefix = f"{prefix.rstrip('/')}/_delta_log/" if prefix else "_delta_log/"
    opts = get_storage_options()
    if not _s3_port_open(opts["AWS_ENDPOINT_URL"]):
        return False
    try:
        import boto3
        from botocore.config import Config

        s3 = boto3.client(
            "s3",
            endpoint_url=opts["AWS_ENDPOINT_URL"],
            aws_access_key_id=opts["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=opts["AWS_SECRET_ACCESS_KEY"],
            region_name=opts["AWS_REGION"],
            config=Config(connect_timeout=1.0, read_timeout=1.5, retries={"max_attempts": 1}),
        )
        resp = s3.list_objects_v2(Bucket=bucket, Prefix=log_prefix, MaxKeys=1)
        return resp.get("KeyCount", 0) > 0
    except Exception:
        return False


def _read_active_delta_parquets(dt, storage_options: dict[str, str]) -> pd.DataFrame:
    """Fallback reader using DeltaTable.file_uris() (ACID active files) + boto3/pandas.

    Works around a known `deltalake>=1.0` + `pyarrow==15.0.2` bug on Hive-partitioned
    Delta tables (`TypeError: field() takes at least 2 positional arguments`).
    """
    import io
    from urllib.parse import unquote

    import boto3
    from botocore.config import Config

    uris = dt.file_uris()
    if not uris:
        return pd.DataFrame()

    s3 = boto3.client(
        "s3",
        endpoint_url=storage_options["AWS_ENDPOINT_URL"],
        aws_access_key_id=storage_options["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=storage_options["AWS_SECRET_ACCESS_KEY"],
        region_name=storage_options["AWS_REGION"],
        config=Config(connect_timeout=1.5, read_timeout=5.0, retries={"max_attempts": 1}),
    )

    frames: list[pd.DataFrame] = []
    for uri in uris:
        cleaned = uri.replace("s3a://", "").replace("s3://", "")
        bucket, _, key = cleaned.partition("/")
        if not bucket or not key:
            continue
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        part_df = pd.read_parquet(io.BytesIO(body))
        # Restore Hive partition columns (e.g. event_date=2026-01-16) if not stored inside parquet
        for segment in key.split("/")[:-1]:
            if "=" in segment:
                col_name, _, col_val = segment.partition("=")
                if col_name and col_name not in part_df.columns:
                    part_df[col_name] = unquote(col_val)
        frames.append(part_df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def read_delta_table(s3_uri: str) -> pd.DataFrame:
    """Read a Delta table from MinIO (`s3://bucket/table`) into a Pandas DataFrame.

    Returns an empty DataFrame quickly if the table does not exist or MinIO is unreachable.
    """
    normalized_uri = s3_uri.replace("s3a://", "s3://")
    if not _delta_log_exists(normalized_uri):
        return pd.DataFrame()
    opts = get_storage_options()
    try:
        from deltalake import DeltaTable

        dt = DeltaTable(normalized_uri, storage_options=opts)
        try:
            return dt.to_pandas()
        except TypeError:
            return _read_active_delta_parquets(dt, opts)
    except Exception as exc:
        logger.debug("Delta table %s unavailable: %s", normalized_uri, exc)
        return pd.DataFrame()


def load_ground_truth(
    gt_path: str | Path = DEFAULT_GROUND_TRUTH,
    injected_path: str | Path = DEFAULT_INJECTED_FRAUDS,
) -> pd.DataFrame | None:
    """Load ground-truth labels (`transaction_id`, `is_fraud`) if present on disk."""
    gt_file = Path(gt_path)
    if not gt_file.exists():
        return None
    gt = pd.read_parquet(gt_file, columns=["transaction_id", "is_fraud"])
    inj_file = Path(injected_path)
    if inj_file.exists():
        ids = [x.strip() for x in inj_file.read_text(encoding="utf-8").splitlines() if x.strip()]
        if ids:
            inj_df = pd.DataFrame({"transaction_id": ids, "is_fraud": 1})
            gt = pd.concat([gt, inj_df], ignore_index=True).drop_duplicates(subset=["transaction_id"])
    return gt


def _prepare_scored_df(df: pd.DataFrame, ground_truth: pd.DataFrame | None = None) -> pd.DataFrame:
    """Normalize nulls and optionally attach ground truth labels."""
    if df is None or df.empty:
        return pd.DataFrame(
            columns=[
                "transaction_id",
                "event_ts",
                "type",
                "amount",
                "fraud_score",
                "alert_level",
                "is_fraud",
            ]
        )

    out = df.copy()
    if "event_ts" not in out.columns and "event_time" in out.columns:
        out["event_ts"] = pd.to_datetime(out["event_time"], utc=True, errors="coerce")
    elif "event_ts" in out.columns:
        out["event_ts"] = pd.to_datetime(out["event_ts"], utc=True, errors="coerce")
    else:
        out["event_ts"] = pd.NaT

    out["amount"] = pd.to_numeric(out.get("amount", 0.0), errors="coerce").fillna(0.0)
    out["fraud_score"] = pd.to_numeric(out.get("fraud_score", 0.0), errors="coerce").fillna(0.0)
    out["alert_level"] = out.get("alert_level", "OK").fillna("OK").astype(str)
    out["type"] = out.get("type", "UNKNOWN").fillna("UNKNOWN").astype(str)

    if "is_fraud" not in out.columns:
        if ground_truth is not None and not ground_truth.empty and "transaction_id" in out.columns:
            out = out.merge(
                ground_truth[["transaction_id", "is_fraud"]].drop_duplicates("transaction_id"),
                on="transaction_id",
                how="left",
            )
        else:
            out["is_fraud"] = np.nan
    return out


def compute_kpis_pandas(
    scored_df: pd.DataFrame,
    ground_truth: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute global fraud KPIs from a scored transactions DataFrame.

    Matches the exact metric definitions of `kpi/aggregations.py` (PySpark).
    Handles empty DataFrames and missing values cleanly.
    """
    df = _prepare_scored_df(scored_df, ground_truth)
    total_tx = int(len(df))
    if total_tx == 0:
        return {
            "total_transactions": 0,
            "suspicious_transactions": 0,
            "suspect_alerts": 0,
            "critical_alerts": 0,
            "confirmed_frauds": None,
            "labeled_transactions": 0,
            "fraud_rate": 0.0,
            "confirmed_fraud_rate": None,
            "total_amount": 0.0,
            "suspicious_amount": 0.0,
            "avg_fraud_score": 0.0,
            "tx_per_minute": 0.0,
            "tx_per_hour": 0.0,
            "window_start": None,
            "window_end": None,
        }

    is_suspicious = df["alert_level"].isin(["SUSPECT", "CRITICAL"])
    suspicious_tx = int(is_suspicious.sum())
    suspect_alerts = int((df["alert_level"] == "SUSPECT").sum())
    critical_alerts = int((df["alert_level"] == "CRITICAL").sum())

    labeled_mask = df["is_fraud"].notna()
    labeled_count = int(labeled_mask.sum())
    confirmed_frauds = int((df.loc[labeled_mask, "is_fraud"] == 1).sum()) if labeled_count > 0 else None
    confirmed_fraud_rate = (confirmed_frauds / labeled_count) if labeled_count > 0 else None

    valid_ts = df["event_ts"].dropna()
    if len(valid_ts) >= 2:
        w_start = valid_ts.min()
        w_end = valid_ts.max()
        span_min = max((w_end - w_start).total_seconds() / 60.0, 1.0)
    elif len(valid_ts) == 1:
        w_start = w_end = valid_ts.iloc[0]
        span_min = 1.0
    else:
        w_start = w_end = None
        span_min = 1.0

    return {
        "total_transactions": total_tx,
        "suspicious_transactions": suspicious_tx,
        "suspect_alerts": suspect_alerts,
        "critical_alerts": critical_alerts,
        "confirmed_frauds": confirmed_frauds,
        "labeled_transactions": labeled_count,
        "fraud_rate": suspicious_tx / total_tx,
        "confirmed_fraud_rate": confirmed_fraud_rate,
        "total_amount": float(df["amount"].sum()),
        "suspicious_amount": float(df.loc[is_suspicious, "amount"].sum()),
        "avg_fraud_score": float(df["fraud_score"].mean()),
        "tx_per_minute": total_tx / span_min,
        "tx_per_hour": total_tx / (span_min / 60.0),
        "window_start": w_start,
        "window_end": w_end,
    }


def compute_windowed_kpis_pandas(
    scored_df: pd.DataFrame,
    freq: str = "1h",
    ground_truth: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute time-windowed KPIs (`1min` or `1h`) on `event_ts`."""
    df = _prepare_scored_df(scored_df, ground_truth)
    df = df.dropna(subset=["event_ts"])
    if df.empty:
        return pd.DataFrame(
            columns=[
                "window_start",
                "total_transactions",
                "suspicious_transactions",
                "suspect_alerts",
                "critical_alerts",
                "confirmed_frauds",
                "fraud_rate",
                "total_amount",
                "suspicious_amount",
                "tx_per_minute",
                "tx_per_hour",
            ]
        )

    df = df.copy()
    df["window_start"] = df["event_ts"].dt.floor(freq)
    df["is_suspicious"] = df["alert_level"].isin(["SUSPECT", "CRITICAL"]).astype(int)
    df["is_suspect"] = (df["alert_level"] == "SUSPECT").astype(int)
    df["is_critical"] = (df["alert_level"] == "CRITICAL").astype(int)
    df["suspicious_amt"] = np.where(df["is_suspicious"] == 1, df["amount"], 0.0)
    df["has_label"] = df["is_fraud"].notna().astype(int)
    df["confirmed_flag"] = np.where(df["is_fraud"] == 1, 1, 0)

    agg = (
        df.groupby("window_start", as_index=False)
        .agg(
            total_transactions=("transaction_id", "count"),
            suspicious_transactions=("is_suspicious", "sum"),
            suspect_alerts=("is_suspect", "sum"),
            critical_alerts=("is_critical", "sum"),
            labeled_transactions=("has_label", "sum"),
            confirmed_raw=("confirmed_flag", "sum"),
            total_amount=("amount", "sum"),
            suspicious_amount=("suspicious_amt", "sum"),
            avg_fraud_score=("fraud_score", "mean"),
        )
        .sort_values("window_start")
    )

    agg["confirmed_frauds"] = np.where(
        agg["labeled_transactions"] > 0, agg["confirmed_raw"], np.nan
    )
    agg["fraud_rate"] = np.where(
        agg["total_transactions"] > 0,
        agg["suspicious_transactions"] / agg["total_transactions"],
        0.0,
    )
    window_minutes = 60.0 if freq.lower().endswith("h") else 1.0
    agg["tx_per_minute"] = agg["total_transactions"] / window_minutes
    agg["tx_per_hour"] = agg["total_transactions"] / (window_minutes / 60.0)
    return agg.drop(columns=["confirmed_raw"])


def compute_kpis_by_type_pandas(
    scored_df: pd.DataFrame,
    ground_truth: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Distribution of transactions and fraud indicators by transaction type."""
    df = _prepare_scored_df(scored_df, ground_truth)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "type",
                "total_transactions",
                "suspicious_transactions",
                "suspect_alerts",
                "critical_alerts",
                "confirmed_frauds",
                "fraud_rate",
                "total_amount",
                "suspicious_amount",
            ]
        )

    df = df.copy()
    df["is_suspicious"] = df["alert_level"].isin(["SUSPECT", "CRITICAL"]).astype(int)
    df["is_suspect"] = (df["alert_level"] == "SUSPECT").astype(int)
    df["is_critical"] = (df["alert_level"] == "CRITICAL").astype(int)
    df["suspicious_amt"] = np.where(df["is_suspicious"] == 1, df["amount"], 0.0)
    df["has_label"] = df["is_fraud"].notna().astype(int)
    df["confirmed_flag"] = np.where(df["is_fraud"] == 1, 1, 0)

    out = (
        df.groupby("type", as_index=False)
        .agg(
            total_transactions=("transaction_id", "count"),
            suspicious_transactions=("is_suspicious", "sum"),
            suspect_alerts=("is_suspect", "sum"),
            critical_alerts=("is_critical", "sum"),
            labeled_transactions=("has_label", "sum"),
            confirmed_raw=("confirmed_flag", "sum"),
            total_amount=("amount", "sum"),
            suspicious_amount=("suspicious_amt", "sum"),
        )
        .sort_values("total_transactions", ascending=False)
    )
    out["confirmed_frauds"] = np.where(
        out["labeled_transactions"] > 0, out["confirmed_raw"], np.nan
    )
    out["fraud_rate"] = np.where(
        out["total_transactions"] > 0,
        out["suspicious_transactions"] / out["total_transactions"],
        0.0,
    )
    return out.drop(columns=["labeled_transactions", "confirmed_raw"])


def compute_kpis_by_severity_pandas(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Distribution of transactions/alerts by severity (`OK`, `SUSPECT`, `CRITICAL`)."""
    df = _prepare_scored_df(scored_df)
    if df.empty:
        return pd.DataFrame(
            columns=["alert_level", "transaction_count", "share", "total_amount", "avg_fraud_score"]
        )

    total = len(df)
    out = (
        df.groupby("alert_level", as_index=False)
        .agg(
            transaction_count=("transaction_id", "count"),
            total_amount=("amount", "sum"),
            avg_fraud_score=("fraud_score", "mean"),
        )
        .sort_values("transaction_count", ascending=False)
    )
    out["share"] = out["transaction_count"] / total
    return out


def fetch_gold_kpis(suffix: str = "") -> dict[str, pd.DataFrame]:
    """Fetch materialized Gold KPI tables from MinIO, checking S3 reachability once."""
    empty = {
        "fraud_kpis": pd.DataFrame(),
        "by_type": pd.DataFrame(),
        "by_severity": pd.DataFrame(),
        "scored_transactions": pd.DataFrame(),
    }
    opts = get_storage_options()
    if not _s3_port_open(opts["AWS_ENDPOINT_URL"]):
        return empty
    try:
        import boto3
        from botocore.config import Config

        s3 = boto3.client(
            "s3",
            endpoint_url=opts["AWS_ENDPOINT_URL"],
            aws_access_key_id=opts["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=opts["AWS_SECRET_ACCESS_KEY"],
            region_name=opts["AWS_REGION"],
            config=Config(connect_timeout=1.0, read_timeout=1.5, retries={"max_attempts": 1}),
        )
        s3.list_objects_v2(Bucket="gold", MaxKeys=1)
    except Exception:
        return empty

    return {
        "fraud_kpis": read_delta_table(f"s3://gold/fraud_kpis{suffix}"),
        "by_type": read_delta_table(f"s3://gold/fraud_kpis_by_type{suffix}"),
        "by_severity": read_delta_table(f"s3://gold/fraud_kpis_by_severity{suffix}"),
        "scored_transactions": read_delta_table(f"s3://gold/scored_transactions{suffix}"),
    }
