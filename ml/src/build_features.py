"""Construit la table Delta des features sur toute la chronologie (train + val + test).

  python -m ml.src.build_features

Les fenêtres sont calculées sur toute la chronologie AVANT de séparer les splits : val et test
profitent de l'historique antérieur, comme en production. Pas de is_fraud dans la table.
La version de la table source est enregistrée (colonne source_version + métadonnées du commit).
"""
import os
import time

from delta.tables import DeltaTable
from pyspark.sql import functions as F

from ml.src.data import TRANSACTIONS_PATH, _full_path, get_spark, load_transactions
from ml.src.features import FULL, WINDOW_COLS, add_all_features

FEATURES_PATH = os.getenv("FEATURES_PATH", "data/delta/features")
ID_COLS = ["transaction_id", "event_ts", "event_date", "split", "type"]


def build_features_table(spark, transactions_path: str = TRANSACTIONS_PATH,
                         path: str = FEATURES_PATH) -> int:
    """Calcule les features de toutes les transactions et les écrit (table écrasée). Renvoie la
    version de la table source utilisée."""
    version = DeltaTable.forPath(spark, _full_path(transactions_path)).history(1).first()["version"]
    tx = load_transactions(spark, version, transactions_path)
    feats = add_all_features(tx, tx.limit(0))           # tout est "nouveau", historique vide
    out = (feats.select(*ID_COLS, *FULL, *WINDOW_COLS)
                .withColumn("source_version", F.lit(version).cast("long")))
    (out.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
        .option("userMetadata", f"source={transactions_path} version={version}")
        .partitionBy("event_date").save(_full_path(path)))
    return version


def main():
    spark = get_spark("build_features")
    t0 = time.time()
    version = build_features_table(spark)
    elapsed = time.time() - t0
    n = spark.read.format("delta").load(_full_path(FEATURES_PATH)).count()
    print(f"features : {n:,} lignes -> {FEATURES_PATH} (source version {version}) en {elapsed:.0f} s")
    spark.stop()


if __name__ == "__main__":
    main()
