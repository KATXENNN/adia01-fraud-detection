"""Tests de la couche de données (ml/src/data.py) sur un petit jeu (12 transactions)."""
import datetime as dt

import pandas as pd
from pyspark.sql import functions as F

from ml.src.data import (SILVER_TYPES, build_ground_truth_table, build_transactions_table,
                         load_labels, load_training_data, load_transactions, read_split)


def build(spark, data_dir):
    tx_path, gt_path = str(data_dir / "delta_tx"), str(data_dir / "delta_gt")
    build_transactions_table(spark, str(data_dir), tx_path)
    build_ground_truth_table(spark, str(data_dir), gt_path)
    return tx_path, gt_path


def test_schema_silver(spark, data_dir):
    tx_path, _ = build(spark, data_dir)
    types = dict(load_transactions(spark, path=tx_path).dtypes)
    expected = dict(SILVER_TYPES, split="string")
    assert types == expected


def test_no_label_in_transactions(spark, data_dir):
    tx_path, _ = build(spark, data_dir)
    assert "is_fraud" not in load_transactions(spark, path=tx_path).columns


def test_unique_transaction_id(spark, data_dir):
    tx_path, _ = build(spark, data_dir)
    tx = load_transactions(spark, path=tx_path)
    assert tx.count() == 12
    assert tx.select("transaction_id").distinct().count() == 12


def test_no_unmatched_label(spark, data_dir):
    tx_path, gt_path = build(spark, data_dir)
    tx = load_transactions(spark, path=tx_path)
    labels = load_labels(spark, gt_path)
    assert labels.join(tx, "transaction_id", "left_anti").count() == 0   # label sans transaction
    assert tx.join(labels, "transaction_id", "left_anti").count() == 0   # transaction sans label


def test_load_training_data(spark, data_dir):
    tx_path, gt_path = build(spark, data_dir)
    val = load_training_data(spark, "val", transactions_path=tx_path, ground_truth_path=gt_path)
    rows = val.orderBy("transaction_id").collect()
    assert [r.transaction_id for r in rows] == ["TX00000004", "TX00000005", "TX00000006", "TX00000007"]
    assert [r.is_fraud for r in rows] == [0, 1, 0, 0]
    assert {r.split for r in rows} == {"val"}


def test_event_ts_exact(spark, data_dir):
    """Conversion nanosecondes -> timestamp : valeur exacte, en UTC, et event_date cohérente."""
    # Attention : collect() convertit les timestamps dans le fuseau LOCAL de la machine.
    # On compare donc dans Spark (session en UTC) : texte formaté + secondes depuis 1970.
    row = (read_split(spark, "val", str(data_dir)).orderBy("transaction_id")
           .select(F.date_format("event_ts", "yyyy-MM-dd HH:mm:ss").alias("txt"),
                   F.unix_timestamp("event_ts").alias("epoch"), "event_date")
           .first())
    assert row.txt == "2026-01-14 10:40:12"
    assert row.epoch == int(pd.Timestamp("2026-01-14 10:40:12", tz="UTC").timestamp())
    assert row.event_date == dt.date(2026, 1, 14)


def test_build_twice_no_duplicates(spark, data_dir):
    tx_path, gt_path = build(spark, data_dir)
    build(spark, data_dir)                                                   # 2e construction
    tx = load_transactions(spark, path=tx_path)
    assert tx.count() == 12
    assert tx.select("transaction_id").distinct().count() == 12
    assert load_labels(spark, gt_path).count() == 12
    assert load_transactions(spark, version=0, path=tx_path).count() == 12


def test_time_travel(spark, data_dir):
    """Version 1 = version 0 + une ligne : version=0 doit renvoyer l'ancien contenu."""
    tx_path, _ = build(spark, data_dir)
    extra = load_transactions(spark, path=tx_path).limit(1).withColumn("transaction_id",
                                                                        F.lit("TX99999999"))
    extra.write.format("delta").mode("append").save(tx_path)

    v0 = load_transactions(spark, version=0, path=tx_path)
    v1 = load_transactions(spark, version=1, path=tx_path)
    latest = load_transactions(spark, path=tx_path)
    assert v0.count() == 12 and v1.count() == 13 and latest.count() == 13
    assert v0.where("transaction_id = 'TX99999999'").count() == 0
    assert v1.where("transaction_id = 'TX99999999'").count() == 1
