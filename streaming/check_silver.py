"""Vérifie Silver : comptes, doublons, rejets, cohérence avec Bronze.
Usage : python streaming/check_silver.py"""
import os
from spark_session import get_spark

SUFFIX = os.getenv("PATH_SUFFIX", "")

spark = get_spark("check_silver")
spark.sparkContext.setLogLevel("ERROR")

bronze = spark.read.format("delta").load("s3a://bronze/transactions" + SUFFIX)
silver = spark.read.format("delta").load("s3a://silver/transactions" + SUFFIX)
n_b, n_bd = bronze.count(), bronze.dropDuplicates(["transaction_id"]).count()
n_s = silver.count()
n_sd = silver.dropDuplicates(["transaction_id"]).count()
try:
    rej = spark.read.format("delta").load("s3a://silver/_rejected" + SUFFIX)
    n_r = rej.dropDuplicates(["transaction_id"]).count()
    print("\nRejetées par raison :")
    rej.groupBy("reject_reason").count().show(truncate=False)
except Exception:
    n_r = 0
    print("\nAucune ligne rejetée.")

print(f"Bronze : {n_b} lignes, {n_bd} transaction_id distincts")
print(f"Silver : {n_s} lignes, doublons = {n_s - n_sd}")
print(f"Rejetées : {n_r}")
print(f"Cohérence : silver + rejetées = {n_s + n_r} (attendu = bronze distincts = {n_bd}) ->",
      "OK" if n_s + n_r == n_bd else "ÉCART")
print("Types par statut :")
silver.groupBy("type", "status").count().orderBy("type").show()
silver.select("transaction_id", "event_ts", "type", "amount", "status").show(5, truncate=False)
