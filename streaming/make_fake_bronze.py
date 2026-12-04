"""Génère de fausses données Bronze pour tester le Job 2 SANS Kafka.
Écrit dans des chemins *_test (les vraies tables ne sont jamais touchées).

  python streaming/make_fake_bronze.py            # repart de zéro (efface les tables _test)
  python streaming/make_fake_bronze.py --dupes    # ajoute 100 doublons tardifs (test d'idempotence)

Contenu : 1000 valides + 1 valide à montant 0 + 5 invalides + 50 doublons.
Attendu après le Job 2 : silver = 1001, rejetées = 5, bronze distincts = 1006.
"""
import argparse
import datetime as dt
import os

import boto3
from pyspark.sql import functions as F
from pyspark.sql.types import (DateType, DoubleType, IntegerType, LongType, StringType,
                               StructField, StructType, TimestampType)

from spark_session import get_spark

SUFFIX = "_test"
BRONZE = "s3a://bronze/transactions" + SUFFIX
TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
BASE = dt.datetime(2026, 1, 16, 17, 0, 0)

SCHEMA = StructType([
    StructField("transaction_id", StringType()), StructField("event_time", StringType()),
    StructField("step", IntegerType()), StructField("type", StringType()),
    StructField("amount", DoubleType()), StructField("account_orig", StringType()),
    StructField("oldbalance_orig", DoubleType()), StructField("newbalance_orig", DoubleType()),
    StructField("account_dest", StringType()), StructField("oldbalance_dest", DoubleType()),
    StructField("newbalance_dest", DoubleType()), StructField("is_flagged_fraud", IntegerType()),
    StructField("produced_at", LongType()), StructField("raw_json", StringType()),
    StructField("kafka_key", StringType()), StructField("kafka_topic", StringType()),
    StructField("kafka_partition", IntegerType()), StructField("kafka_offset", LongType()),
    StructField("kafka_ts", TimestampType()), StructField("event_ts", TimestampType()),
    StructField("event_date", DateType()), StructField("ingested_at", TimestampType()),
    StructField("batch_id", LongType()),
])


def make_row(i, **over):
    ts = BASE + dt.timedelta(minutes=i)
    r = dict(transaction_id=f"TX{i:08d}", event_time=ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
             step=1 + i // 60, type=TYPES[i % 5], amount=float(10 + i),
             account_orig=f"C{i % 200:09d}", oldbalance_orig=1000.0, newbalance_orig=900.0,
             account_dest=f"M{i % 50:09d}", oldbalance_dest=0.0, newbalance_dest=10.0,
             is_flagged_fraud=0, produced_at=1767225600000 + i, raw_json="{}",
             kafka_key=f"C{i % 200:09d}", kafka_topic="transactions.raw",
             kafka_partition=i % 3, kafka_offset=i, kafka_ts=ts, event_ts=ts,
             event_date=ts.date(), ingested_at=dt.datetime.now(), batch_id=0)
    r.update(over)
    return tuple(r[f.name] for f in SCHEMA.fields)


def clean_test_data():
    s3 = boto3.client("s3", endpoint_url=os.getenv("MINIO_ENDPOINT", "http://minio:9000"),
                      aws_access_key_id=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
                      aws_secret_access_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
                      region_name="us-east-1")
    for bucket, prefix in [("bronze", "transactions_test/"), ("silver", "transactions_test/"),
                           ("silver", "_rejected_test/"),
                           ("checkpoints", "job2_bronze_to_silver_test/")]:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                s3.delete_objects(Bucket=bucket, Delete={"Objects": keys})
    print("tables _test effacées")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dupes", action="store_true")
    args = ap.parse_args()
    spark = get_spark("make_fake_bronze")
    spark.sparkContext.setLogLevel("ERROR")

    if args.dupes:
        old = spark.read.format("delta").load(BRONZE).orderBy("transaction_id").limit(100)
        (old.withColumn("kafka_offset", F.col("kafka_offset") + 100000)
            .withColumn("ingested_at", F.current_timestamp())
            .write.format("delta").mode("append").partitionBy("event_date").save(BRONZE))
        print("100 doublons tardifs ajoutés à Bronze _test")
        return

    clean_test_data()
    rows = [make_row(i) for i in range(1000)]
    rows.append(make_row(1005, amount=0.0))                       # valide : montant 0 conservé
    rows += [make_row(1000, type="UNKNOWN"),                      # type_inconnu
             make_row(1001, newbalance_orig=-5.0),                # solde_invalide
             make_row(1002, transaction_id="BAD123"),             # id_format_invalide
             make_row(1003, account_orig=""),                     # compte_vide
             make_row(1004, step=0)]                              # step_invalide
    rows += [make_row(i) for i in range(50)]                      # 50 doublons
    (spark.createDataFrame(rows, SCHEMA).write.format("delta")
     .mode("overwrite").partitionBy("event_date").save(BRONZE))
    print(f"Bronze _test écrite : {len(rows)} lignes (1006 transaction_id distincts)")


if __name__ == "__main__":
    main()
