"""Job 2 : Bronze (Delta) -> Silver (Delta), dédupliqué, qualité contrôlée, MERGE idempotent.

- Lit la table Bronze en streaming.
- Watermark 10 min + dropDuplicatesWithinWatermark sur transaction_id.
- Règles de qualité (quality.py) : lignes rejetées -> table s3a://silver/_rejected.
- MERGE sur transaction_id : relancer le job ne crée JAMAIS de doublon.
- Colonne status ('NEW') : le Job 3 pourra la mettre à jour (upsert du statut).

Lancer en continu : python streaming/job2_bronze_to_silver.py
Lancer une fois   : python streaming/job2_bronze_to_silver.py --once   (traite tout puis s'arrête)
"""
import argparse
import os

from delta.tables import DeltaTable
from pyspark.sql import functions as F

from quality import split_valid_rejected
from spark_session import get_spark

SUFFIX = os.getenv("PATH_SUFFIX", "")      # "_test" pour tester sans toucher aux vraies tables
BRONZE_PATH = "s3a://bronze/transactions" + SUFFIX
SILVER_PATH = "s3a://silver/transactions" + SUFFIX
REJECTED_PATH = "s3a://silver/_rejected" + SUFFIX
CHECKPOINT = "s3a://checkpoints/job2_bronze_to_silver" + SUFFIX
MAX_FILES = os.getenv("MAX_FILES_PER_TRIGGER", "100")

SILVER_COLS = ["transaction_id", "event_ts", "event_date", "step", "type", "amount",
               "account_orig", "oldbalance_orig", "newbalance_orig",
               "account_dest", "oldbalance_dest", "newbalance_dest",
               "is_flagged_fraud", "produced_at", "bronze_ingested_at",
               "status", "silver_ingested_at"]


def make_process_batch(spark):
    def process_batch(batch_df, batch_id):
        batch = (batch_df
                 .withColumn("is_flagged_fraud", F.coalesce(F.col("is_flagged_fraud"), F.lit(0)))
                 .withColumnRenamed("ingested_at", "bronze_ingested_at")
                 .withColumn("status", F.lit("NEW"))
                 .withColumn("silver_ingested_at", F.current_timestamp())
                 .dropDuplicates(["transaction_id"])        # sécurité à l'intérieur du batch
                 .persist())

        valid, rejected = split_valid_rejected(batch)
        valid = valid.select(*SILVER_COLS)

        # rejetées -> quarantaine (on garde la ligne brute et la raison)
        n_rej = rejected.count()
        if n_rej:
            (rejected.select("transaction_id", "raw_json", "reject_reason", "silver_ingested_at")
             .write.format("delta").mode("append").save(REJECTED_PATH))

        # valides -> MERGE idempotent
        n_valid = valid.count()
        if n_valid:
            if DeltaTable.isDeltaTable(spark, SILVER_PATH):
                (DeltaTable.forPath(spark, SILVER_PATH).alias("t")
                 .merge(valid.alias("s"),
                        "t.transaction_id = s.transaction_id AND t.event_date = s.event_date")
                 .whenNotMatchedInsertAll()
                 .execute())
            else:
                valid.write.format("delta").partitionBy("event_date").save(SILVER_PATH)

        print(f"[batch {batch_id}] bronze={n_valid + n_rej} silver<-{n_valid} rejetées={n_rej}",
              flush=True)
        batch.unpersist()
    return process_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="traite tout puis s'arrête")
    args = ap.parse_args()

    spark = get_spark("job2_bronze_to_silver")
    spark.sparkContext.setLogLevel("WARN")

    stream = (spark.readStream.format("delta")
              .option("maxFilesPerTrigger", MAX_FILES)
              .load(BRONZE_PATH)
              .withWatermark("event_ts", "10 minutes")
              .dropDuplicatesWithinWatermark(["transaction_id"]))

    writer = (stream.writeStream
              .foreachBatch(make_process_batch(spark))
              .option("checkpointLocation", CHECKPOINT))
    writer = writer.trigger(availableNow=True) if args.once else writer.trigger(processingTime="5 seconds")
    query = writer.start()
    print(f"Job 2 démarré : {BRONZE_PATH} -> {SILVER_PATH} ({'once' if args.once else 'continu'})",
          flush=True)
    query.awaitTermination()


if __name__ == "__main__":
    main()
