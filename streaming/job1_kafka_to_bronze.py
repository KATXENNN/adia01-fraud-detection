"""Job 1 : Kafka (transactions.raw) -> Bronze (Delta) + DLQ (transactions.dlq).

- Messages valides   -> table Delta s3a://bronze/transactions (payload brut + métadonnées Kafka)
- Messages invalides -> topic Kafka transactions.dlq (avec la raison du rejet)
Bronze est en append : les doublons éventuels (reprise après panne) sont supprimés dans le Job 2 (Silver).

Lancer :  python streaming/job1_kafka_to_bronze.py
"""
import os
from functools import reduce

from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, LongType, StringType,
                               StructField, StructType)

from spark_session import get_spark

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "redpanda:9092")
TOPIC_RAW = "transactions.raw"
TOPIC_DLQ = "transactions.dlq"
BRONZE_PATH = "s3a://bronze/transactions"
CHECKPOINT = "s3a://checkpoints/job1_kafka_to_bronze"
STARTING_OFFSETS = os.getenv("STARTING_OFFSETS", "earliest")
MAX_OFFSETS = os.getenv("MAX_OFFSETS_PER_TRIGGER", "20000")
TX_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
TS_FORMAT = "yyyy-MM-dd'T'HH:mm:ss'Z'"

# Contrat v1 (common/schemas.py de Hamza)
SCHEMA = StructType([
    StructField("transaction_id", StringType()),
    StructField("event_time", StringType()),
    StructField("step", IntegerType()),
    StructField("type", StringType()),
    StructField("amount", DoubleType()),
    StructField("account_orig", StringType()),
    StructField("oldbalance_orig", DoubleType()),
    StructField("newbalance_orig", DoubleType()),
    StructField("account_dest", StringType()),
    StructField("oldbalance_dest", DoubleType()),
    StructField("newbalance_dest", DoubleType()),
    StructField("is_flagged_fraud", IntegerType()),
    StructField("produced_at", LongType()),
])
REQUIRED = ["transaction_id", "event_time", "step", "type", "amount", "account_orig",
            "oldbalance_orig", "newbalance_orig", "account_dest",
            "oldbalance_dest", "newbalance_dest"]


def process_batch(batch_df, batch_id):
    batch_df = batch_df.persist()
    p = F.col("p")
    parsed = (batch_df
              .select(F.col("key").cast("string").alias("kafka_key"),
                      F.col("value").cast("string").alias("raw_json"),
                      F.col("topic").alias("kafka_topic"),
                      F.col("partition").alias("kafka_partition"),
                      F.col("offset").alias("kafka_offset"),
                      F.col("timestamp").alias("kafka_ts"))
              .withColumn("p", F.from_json("raw_json", SCHEMA)))

    any_required_null = reduce(lambda a, b: a | b, [p[c].isNull() for c in REQUIRED])
    reason = (F.when(p.isNull(), F.lit("json_invalide"))
               .when(any_required_null, F.lit("champ_manquant_ou_type_invalide"))
               .when(~p["type"].isin(TX_TYPES), F.lit("type_inconnu"))
               .when(p["amount"] < 0, F.lit("montant_negatif"))
               .when(F.to_timestamp(p["event_time"], TS_FORMAT).isNull(), F.lit("event_time_invalide")))
    tagged = parsed.withColumn("reject_reason", reason).persist()

    # --- valides -> Bronze ---
    valid = (tagged.where(F.col("reject_reason").isNull())
             .select("p.*", "raw_json", "kafka_key", "kafka_topic", "kafka_partition",
                     "kafka_offset", "kafka_ts")
             .withColumn("event_ts", F.to_timestamp("event_time", TS_FORMAT))
             .withColumn("event_date", F.to_date("event_ts"))
             .withColumn("ingested_at", F.current_timestamp())
             .withColumn("batch_id", F.lit(batch_id)))
    valid.write.format("delta").mode("append").partitionBy("event_date").save(BRONZE_PATH)

    # --- invalides -> DLQ (Kafka) ---
    invalid = tagged.where(F.col("reject_reason").isNotNull())
    (invalid.select(
        F.col("kafka_key").alias("key"),
        F.to_json(F.struct("raw_json", "reject_reason", "kafka_partition",
                           "kafka_offset", F.lit(batch_id).alias("batch_id"))).alias("value"))
     .write.format("kafka")
     .option("kafka.bootstrap.servers", BOOTSTRAP)
     .option("topic", TOPIC_DLQ)
     .save())

    n_in, n_bad = tagged.count(), invalid.count()
    print(f"[batch {batch_id}] lus={n_in} bronze={n_in - n_bad} dlq={n_bad}", flush=True)
    tagged.unpersist()
    batch_df.unpersist()


def main():
    spark = get_spark("job1_kafka_to_bronze")
    spark.sparkContext.setLogLevel("WARN")
    stream = (spark.readStream.format("kafka")
              .option("kafka.bootstrap.servers", BOOTSTRAP)
              .option("subscribe", TOPIC_RAW)
              .option("startingOffsets", STARTING_OFFSETS)
              .option("maxOffsetsPerTrigger", MAX_OFFSETS)
              .option("failOnDataLoss", "false")
              .load())
    query = (stream.writeStream
             .foreachBatch(process_batch)
             .option("checkpointLocation", CHECKPOINT)
             .trigger(processingTime="5 seconds")
             .start())
    print(f"Job 1 démarré : {BOOTSTRAP} / {TOPIC_RAW} -> {BRONZE_PATH}", flush=True)
    query.awaitTermination()


if __name__ == "__main__":
    main()
