"""Construit (ou reconstruit) les deux tables Delta : transactions historiques et vérité terrain.

  python -m ml.src.build_tables

Relancer est sans risque : chaque table est écrasée (nouvelle version Delta), jamais dupliquée.
"""
from delta.tables import DeltaTable

from ml.src.data import (GROUND_TRUTH_PATH, TRANSACTIONS_PATH, _full_path,
                         build_ground_truth_table, build_transactions_table, get_spark)


def last_version(spark, path):
    return DeltaTable.forPath(spark, _full_path(path)).history(1).first()["version"]


def main():
    spark = get_spark("build_tables")
    build_transactions_table(spark)
    build_ground_truth_table(spark)
    for name, path in [("transactions", TRANSACTIONS_PATH), ("vérité terrain", GROUND_TRUTH_PATH)]:
        n = spark.read.format("delta").load(_full_path(path)).count()
        print(f"{name:15s} {path} : {n:,} lignes (version {last_version(spark, path)})")
    spark.stop()


if __name__ == "__main__":
    main()
