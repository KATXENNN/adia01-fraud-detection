"""Vérifie Gold : volumes, répartition des alertes, top scores.
Usage : python streaming/check_gold.py"""
import os
from pyspark.sql import functions as F
from spark_session import get_spark

SUFFIX = os.getenv("PATH_SUFFIX", "")
spark = get_spark("check_gold")
spark.sparkContext.setLogLevel("ERROR")

silver = spark.read.format("delta").load("s3a://silver/transactions" + SUFFIX)
gold = spark.read.format("delta").load("s3a://gold/scored_transactions" + SUFFIX)
n_s, n_g = silver.count(), gold.count()
n_gd = gold.dropDuplicates(["transaction_id"]).count()
print(f"Silver : {n_s} lignes | Gold : {n_g} lignes, doublons = {n_g - n_gd}")
print("Cohérence Silver = Gold :", "OK" if n_s == n_gd else "ÉCART")
print("Versions de modèle :")
gold.groupBy("model_version").count().show(truncate=False)
print("Niveaux d'alerte :")
gold.groupBy("alert_level").count().orderBy("alert_level").show()
print("Top 10 scores :")
gold.orderBy(F.desc("fraud_score")).select(
    "transaction_id", "type", "amount", "fraud_score", "alert_level").show(10, truncate=False)
