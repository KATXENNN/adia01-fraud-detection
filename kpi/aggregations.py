"""Task A1: Gold KPI Aggregations (PySpark + Delta Lake + MinIO + Spark SQL).

Reads Zakariya's Gold table `s3a://gold/scored_transactions` (and optionally joins
Hamza's `ground_truth.parquet` when available) to compute real-time banking fraud KPIs:
  - `s3a://gold/fraud_kpis`             (global, 1-hour, and 1-minute event-time windows)
  - `s3a://gold/fraud_kpis_by_type`     (distribution by transaction type)
  - `s3a://gold/fraud_kpis_by_severity` (distribution by alert_level: OK / SUSPECT / CRITICAL)

IMPORTANT: Per docs/data_contract.md §5, simulated `event_ts` values are in Jan 2026
and must NEVER be compared against `current_timestamp()`. All time windows use `event_ts`.

Usage inside the `spark` Docker container:
  python kpi/aggregations.py --once
  python kpi/aggregations.py --interval 15
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# Reuse Zakariya's shared SparkSession factory (Delta 3.2.0 + MinIO S3A + Kafka)
REPO_ROOT = Path(__file__).resolve().parents[1]
STREAMING_DIR = REPO_ROOT / "streaming"
for _p in (str(REPO_ROOT), str(STREAMING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from spark_session import get_spark  # noqa: E402

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("kpi.aggregations")

SUFFIX = os.getenv("PATH_SUFFIX", "")
GOLD_SCORED_PATH = "s3a://gold/scored_transactions" + SUFFIX
GOLD_KPIS_PATH = "s3a://gold/fraud_kpis" + SUFFIX
GOLD_KPIS_BY_TYPE_PATH = "s3a://gold/fraud_kpis_by_type" + SUFFIX
GOLD_KPIS_BY_SEVERITY_PATH = "s3a://gold/fraud_kpis_by_severity" + SUFFIX
GROUND_TRUTH_PATH = os.getenv(
    "GROUND_TRUTH_PATH", str(REPO_ROOT / "data" / "processed" / "ground_truth.parquet")
)
INJECTED_FRAUDS_PATH = os.getenv(
    "INJECTED_FRAUDS_PATH", str(REPO_ROOT / "data" / "processed" / "injected_fraud_ids.txt")
)

KPI_SCHEMA = StructType([
    StructField("window_granularity", StringType(), False),
    StructField("window_start", TimestampType(), True),
    StructField("window_end", TimestampType(), True),
    StructField("total_transactions", LongType(), False),
    StructField("suspicious_transactions", LongType(), False),
    StructField("suspect_alerts", LongType(), False),
    StructField("critical_alerts", LongType(), False),
    StructField("confirmed_frauds", LongType(), True),
    StructField("labeled_transactions", LongType(), False),
    StructField("fraud_rate", DoubleType(), False),
    StructField("confirmed_fraud_rate", DoubleType(), True),
    StructField("total_amount", DoubleType(), False),
    StructField("suspicious_amount", DoubleType(), False),
    StructField("avg_fraud_score", DoubleType(), False),
    StructField("tx_per_minute", DoubleType(), False),
    StructField("tx_per_hour", DoubleType(), False),
    StructField("computed_at", TimestampType(), False),
])


def _load_ground_truth(spark: SparkSession) -> DataFrame | None:
    """Load ground truth labels (`transaction_id`, `is_fraud`) if available."""
    gt_path = Path(GROUND_TRUTH_PATH)
    if not gt_path.exists():
        logger.warning("Ground truth file not found at %s; confirmed_frauds will be NULL.", gt_path)
        return None

    gt = spark.read.parquet(str(gt_path)).select(
        F.col("transaction_id").cast("string"),
        F.col("is_fraud").cast("int"),
    )

    inj_path = Path(INJECTED_FRAUDS_PATH)
    if inj_path.exists():
        ids = [line.strip() for line in inj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if ids:
            inj_df = spark.createDataFrame([(tid, 1) for tid in ids], ["transaction_id", "is_fraud"])
            gt = gt.unionByName(inj_df).dropDuplicates(["transaction_id"])

    return gt


def _attach_ground_truth(scored_df: DataFrame, gt_df: DataFrame | None) -> DataFrame:
    """Left-join scored transactions with ground truth when available."""
    cleaned = (
        scored_df
        .withColumn("amount", F.coalesce(F.col("amount").cast("double"), F.lit(0.0)))
        .withColumn("fraud_score", F.coalesce(F.col("fraud_score").cast("double"), F.lit(0.0)))
        .withColumn("alert_level", F.coalesce(F.col("alert_level"), F.lit("OK")))
        .withColumn("type", F.coalesce(F.col("type"), F.lit("UNKNOWN")))
    )
    if gt_df is None:
        return cleaned.withColumn("is_fraud", F.lit(None).cast(IntegerType()))
    return cleaned.join(gt_df, on="transaction_id", how="left")


def _build_kpi_agg_exprs(duration_minutes_col) -> list:
    """Shared aggregation expressions for global and windowed KPI tables."""
    is_suspicious = F.col("alert_level").isin("SUSPECT", "CRITICAL")
    total_tx = F.count(F.lit(1)).cast("long")
    suspicious_tx = F.sum(F.when(is_suspicious, 1).otherwise(0)).cast("long")
    suspect_cnt = F.sum(F.when(F.col("alert_level") == "SUSPECT", 1).otherwise(0)).cast("long")
    critical_cnt = F.sum(F.when(F.col("alert_level") == "CRITICAL", 1).otherwise(0)).cast("long")
    labeled_cnt = F.sum(F.when(F.col("is_fraud").isNotNull(), 1).otherwise(0)).cast("long")
    confirmed_sum = F.sum(F.when(F.col("is_fraud") == 1, 1).otherwise(0)).cast("long")
    confirmed_frauds = F.when(labeled_cnt > 0, confirmed_sum).otherwise(F.lit(None).cast("long"))

    safe_dur_min = F.when(duration_minutes_col > 0, duration_minutes_col).otherwise(F.lit(1.0))

    return [
        total_tx.alias("total_transactions"),
        suspicious_tx.alias("suspicious_transactions"),
        suspect_cnt.alias("suspect_alerts"),
        critical_cnt.alias("critical_alerts"),
        confirmed_frauds.alias("confirmed_frauds"),
        labeled_cnt.alias("labeled_transactions"),
        F.when(total_tx > 0, suspicious_tx / total_tx).otherwise(F.lit(0.0)).alias("fraud_rate"),
        F.when(labeled_cnt > 0, confirmed_sum / labeled_cnt)
         .otherwise(F.lit(None).cast("double"))
         .alias("confirmed_fraud_rate"),
        F.coalesce(F.sum("amount"), F.lit(0.0)).alias("total_amount"),
        F.coalesce(F.sum(F.when(is_suspicious, F.col("amount")).otherwise(0.0)), F.lit(0.0))
         .alias("suspicious_amount"),
        F.coalesce(F.avg("fraud_score"), F.lit(0.0)).alias("avg_fraud_score"),
        (total_tx / safe_dur_min).alias("tx_per_minute"),
        (total_tx / (safe_dur_min / F.lit(60.0))).alias("tx_per_hour"),
    ]


def compute_gold_kpis(
    spark: SparkSession,
    scored_df: DataFrame,
    gt_df: DataFrame | None = None,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Compute (fraud_kpis, fraud_kpis_by_type, fraud_kpis_by_severity) using PySpark & SQL."""
    enriched = _attach_ground_truth(scored_df, gt_df).cache()
    now_col = F.current_timestamp()

    if enriched.rdd.isEmpty():
        empty_kpis = spark.createDataFrame([], KPI_SCHEMA)
        empty_type = spark.createDataFrame(
            [],
            StructType([
                StructField("type", StringType(), False),
                StructField("total_transactions", LongType(), False),
                StructField("suspicious_transactions", LongType(), False),
                StructField("suspect_alerts", LongType(), False),
                StructField("critical_alerts", LongType(), False),
                StructField("confirmed_frauds", LongType(), True),
                StructField("fraud_rate", DoubleType(), False),
                StructField("total_amount", DoubleType(), False),
                StructField("suspicious_amount", DoubleType(), False),
                StructField("computed_at", TimestampType(), False),
            ]),
        )
        empty_sev = spark.createDataFrame(
            [],
            StructType([
                StructField("alert_level", StringType(), False),
                StructField("transaction_count", LongType(), False),
                StructField("share", DoubleType(), False),
                StructField("total_amount", DoubleType(), False),
                StructField("avg_fraud_score", DoubleType(), False),
                StructField("computed_at", TimestampType(), False),
            ]),
        )
        enriched.unpersist()
        return empty_kpis, empty_type, empty_sev

    # 1. Global KPI row (duration derived from event_ts span in minutes)
    span_min = (F.unix_timestamp(F.max("event_ts")) - F.unix_timestamp(F.min("event_ts"))) / F.lit(60.0)
    global_kpi = (
        enriched.agg(
            F.min("event_ts").alias("window_start"),
            F.max("event_ts").alias("window_end"),
            *_build_kpi_agg_exprs(span_min),
        )
        .withColumn("window_granularity", F.lit("global"))
        .withColumn("computed_at", now_col)
    )

    # 2. Hourly tumbling windows on event_ts
    hourly_kpi = (
        enriched.where(F.col("event_ts").isNotNull())
        .groupBy(F.window("event_ts", "1 hour").alias("w"))
        .agg(*_build_kpi_agg_exprs(F.lit(60.0)))
        .select(
            F.lit("1h").alias("window_granularity"),
            F.col("w.start").alias("window_start"),
            F.col("w.end").alias("window_end"),
            "total_transactions",
            "suspicious_transactions",
            "suspect_alerts",
            "critical_alerts",
            "confirmed_frauds",
            "labeled_transactions",
            "fraud_rate",
            "confirmed_fraud_rate",
            "total_amount",
            "suspicious_amount",
            "avg_fraud_score",
            "tx_per_minute",
            "tx_per_hour",
            now_col.alias("computed_at"),
        )
    )

    # 3. 1-minute tumbling windows on event_ts
    minute_kpi = (
        enriched.where(F.col("event_ts").isNotNull())
        .groupBy(F.window("event_ts", "1 minute").alias("w"))
        .agg(*_build_kpi_agg_exprs(F.lit(1.0)))
        .select(
            F.lit("1m").alias("window_granularity"),
            F.col("w.start").alias("window_start"),
            F.col("w.end").alias("window_end"),
            "total_transactions",
            "suspicious_transactions",
            "suspect_alerts",
            "critical_alerts",
            "confirmed_frauds",
            "labeled_transactions",
            "fraud_rate",
            "confirmed_fraud_rate",
            "total_amount",
            "suspicious_amount",
            "avg_fraud_score",
            "tx_per_minute",
            "tx_per_hour",
            now_col.alias("computed_at"),
        )
    )

    cols_order = [f.name for f in KPI_SCHEMA.fields]
    fraud_kpis = (
        global_kpi.select(*cols_order)
        .unionByName(hourly_kpi.select(*cols_order))
        .unionByName(minute_kpi.select(*cols_order))
    )

    # 4. Distribution by transaction type (Spark SQL)
    enriched.createOrReplaceTempView("scored_enriched")
    by_type = spark.sql("""
        SELECT
            type,
            CAST(COUNT(1) AS BIGINT) AS total_transactions,
            CAST(SUM(CASE WHEN alert_level IN ('SUSPECT', 'CRITICAL') THEN 1 ELSE 0 END) AS BIGINT) AS suspicious_transactions,
            CAST(SUM(CASE WHEN alert_level = 'SUSPECT' THEN 1 ELSE 0 END) AS BIGINT) AS suspect_alerts,
            CAST(SUM(CASE WHEN alert_level = 'CRITICAL' THEN 1 ELSE 0 END) AS BIGINT) AS critical_alerts,
            CASE
                WHEN SUM(CASE WHEN is_fraud IS NOT NULL THEN 1 ELSE 0 END) > 0
                THEN CAST(SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS BIGINT)
                ELSE CAST(NULL AS BIGINT)
            END AS confirmed_frauds,
            CASE
                WHEN COUNT(1) > 0
                THEN SUM(CASE WHEN alert_level IN ('SUSPECT', 'CRITICAL') THEN 1 ELSE 0 END) / CAST(COUNT(1) AS DOUBLE)
                ELSE 0.0
            END AS fraud_rate,
            COALESCE(SUM(amount), 0.0) AS total_amount,
            COALESCE(SUM(CASE WHEN alert_level IN ('SUSPECT', 'CRITICAL') THEN amount ELSE 0.0 END), 0.0) AS suspicious_amount,
            current_timestamp() AS computed_at
        FROM scored_enriched
        GROUP BY type
        ORDER BY total_transactions DESC
    """)

    # 5. Distribution by alert severity (Spark SQL)
    by_severity = spark.sql("""
        WITH totals AS (SELECT CAST(COUNT(1) AS DOUBLE) AS n_all FROM scored_enriched)
        SELECT
            s.alert_level,
            CAST(COUNT(1) AS BIGINT) AS transaction_count,
            CASE WHEN t.n_all > 0 THEN COUNT(1) / t.n_all ELSE 0.0 END AS share,
            COALESCE(SUM(s.amount), 0.0) AS total_amount,
            COALESCE(AVG(s.fraud_score), 0.0) AS avg_fraud_score,
            current_timestamp() AS computed_at
        FROM scored_enriched s
        CROSS JOIN totals t
        GROUP BY s.alert_level, t.n_all
        ORDER BY transaction_count DESC
    """)

    enriched.unpersist()
    return fraud_kpis, by_type, by_severity


def run_once(spark: SparkSession) -> bool:
    """Read Gold scored_transactions, compute KPIs, and write Delta tables to MinIO."""
    try:
        scored_df = spark.read.format("delta").load(GOLD_SCORED_PATH)
    except Exception as exc:
        logger.warning("Gold table %s not readable yet (%s). Skipping cycle.", GOLD_SCORED_PATH, exc)
        return False

    gt_df = _load_ground_truth(spark)
    fraud_kpis, by_type, by_severity = compute_gold_kpis(spark, scored_df, gt_df)

    (
        fraud_kpis.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(GOLD_KPIS_PATH)
    )
    (
        by_type.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(GOLD_KPIS_BY_TYPE_PATH)
    )
    (
        by_severity.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(GOLD_KPIS_BY_SEVERITY_PATH)
    )

    n_rows = fraud_kpis.count()
    logger.info(
        "Gold KPIs updated: %s (%d rows), %s, %s",
        GOLD_KPIS_PATH,
        n_rows,
        GOLD_KPIS_BY_TYPE_PATH,
        GOLD_KPIS_BY_SEVERITY_PATH,
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Gold Fraud KPIs in Delta Lake.")
    parser.add_argument("--once", action="store_true", help="Compute KPIs once and exit.")
    parser.add_argument(
        "--interval",
        type=int,
        default=15,
        help="Refresh interval in seconds when running continuously (default: 15).",
    )
    args = parser.parse_args()

    spark = get_spark("job4_gold_kpis")
    spark.sparkContext.setLogLevel("WARN")
    logger.info("KPI Aggregation job started: %s -> %s", GOLD_SCORED_PATH, GOLD_KPIS_PATH)

    if args.once:
        run_once(spark)
        return

    while True:
        run_once(spark)
        time.sleep(max(args.interval, 2))


if __name__ == "__main__":
    main()
