"""Vérifie le contenu de la table Bronze. Usage : python streaming/check_bronze.py"""
from pyspark.sql import functions as F
from spark_session import get_spark

spark = get_spark("check_bronze")
spark.sparkContext.setLogLevel("ERROR")
df = spark.read.format("delta").load("s3a://bronze/transactions")
print("Lignes Bronze :", df.count())
print("Doublons de transaction_id :", df.count() - df.dropDuplicates(["transaction_id"]).count())
df.groupBy("kafka_partition").count().orderBy("kafka_partition").show()
df.select("transaction_id", "event_time", "type", "amount", "account_orig",
          "kafka_partition", "kafka_offset").show(5, truncate=False)
