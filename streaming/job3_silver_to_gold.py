"""Job 3 : Silver -> scoring -> Gold (+ alertes dans fraud.alerts).

- Lit Silver en streaming, calcule les features (features.py), applique le modèle MLlib
  (chargé UNE fois au démarrage). Si le modèle est introuvable : fallback par règles.
- Écrit s3a://gold/scored_transactions (MERGE sur transaction_id : pas de doublon à la reprise).
- Publie dans le topic fraud.alerts les transactions SUSPECT (score >= 0,5) et CRITICAL (>= 0,85),
  avec la version du modèle. (Livraison au moins une fois : un batch rejoué peut renvoyer une alerte.)

Lancer en continu : python streaming/job3_silver_to_gold.py
Lancer une fois   : python streaming/job3_silver_to_gold.py --once
"""
import argparse
import os

from delta.tables import DeltaTable
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from features import add_features
from model_store import get_latest, model_path
from spark_session import get_spark

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "redpanda:9092")
SUFFIX = os.getenv("PATH_SUFFIX", "")
SILVER_PATH = "s3a://silver/transactions" + SUFFIX
GOLD_PATH = "s3a://gold/scored_transactions" + SUFFIX
CHECKPOINT = "s3a://checkpoints/job3_silver_to_gold" + SUFFIX
TOPIC_ALERTS = "fraud.alerts"
T_SUSPECT = float(os.getenv("THRESHOLD_SUSPECT", "0.5"))
T_CRITICAL = float(os.getenv("THRESHOLD_CRITICAL", "0.85"))
MAX_FILES = os.getenv("MAX_FILES_PER_TRIGGER", "50")


def load_model():
    try:
        version = get_latest()
        model = PipelineModel.load(model_path(version))
        print(f"Modèle chargé : {version}", flush=True)
        return model, version
    except Exception as e:
        print(f"!! Modèle indisponible ({type(e).__name__}) -> fallback par règles", flush=True)
        return None, "fallback-rules"


def score(df, model, version):
    feat = add_features(df)
    if model is not None:
        scored = model.transform(feat).withColumn("fraud_score", vector_to_array("probability")[1])
    else:
        risky = F.col("type").isin("TRANSFER", "CASH_OUT") & (F.col("orig_emptied") == 1)
        scored = feat.withColumn(
            "fraud_score",
            F.when(risky & (F.col("amount") >= 200000), F.lit(0.9))
             .when(risky, F.lit(0.6)).otherwise(F.lit(0.05)))
    return (scored
            .withColumn("alert_level",
                        F.when(F.col("fraud_score") >= T_CRITICAL, "CRITICAL")
                         .when(F.col("fraud_score") >= T_SUSPECT, "SUSPECT").otherwise("OK"))
            .withColumn("model_version", F.lit(version))
            .withColumn("scored_at", F.current_timestamp())
            .select("transaction_id", "event_ts", "event_date", "type", "amount",
                    "account_orig", "account_dest", "fraud_score", "alert_level",
                    "model_version", "scored_at"))


def make_process_batch(model, version):
    def process_batch(batch_df, batch_id):
        spark = batch_df.sparkSession
        scored = score(batch_df.dropDuplicates(["transaction_id"]), model, version).persist()

        n = scored.count()
        if n:
            if DeltaTable.isDeltaTable(spark, GOLD_PATH):
                (DeltaTable.forPath(spark, GOLD_PATH).alias("t")
                 .merge(scored.alias("s"),
                        "t.transaction_id = s.transaction_id AND t.event_date = s.event_date")
                 .whenNotMatchedInsertAll().execute())
            else:
                scored.write.format("delta").partitionBy("event_date").save(GOLD_PATH)

        alerts = scored.where(F.col("alert_level") != "OK")
        n_alerts = alerts.count()
        n_crit = alerts.where("alert_level = 'CRITICAL'").count()
        if n_alerts:
            (alerts.select(
                F.col("account_orig").alias("key"),
                F.to_json(F.struct(
                    "transaction_id",
                    F.date_format("event_ts", "yyyy-MM-dd'T'HH:mm:ss'Z'").alias("event_time"),
                    "type", "amount", "account_orig", "account_dest",
                    "fraud_score", "alert_level", "model_version")).alias("value"))
             .write.format("kafka")
             .option("kafka.bootstrap.servers", BOOTSTRAP)
             .option("topic", TOPIC_ALERTS)
             .save())

        print(f"[batch {batch_id}] scorées={n} alertes={n_alerts} (critiques={n_crit}) "
              f"modèle={version}", flush=True)
        scored.unpersist()
    return process_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="traite tout puis s'arrête")
    args = ap.parse_args()

    spark = get_spark("job3_silver_to_gold")
    spark.sparkContext.setLogLevel("WARN")
    model, version = load_model()

    stream = (spark.readStream.format("delta")
              .option("maxFilesPerTrigger", MAX_FILES)
              .option("skipChangeCommits", "true")
              .load(SILVER_PATH))
    writer = (stream.writeStream.foreachBatch(make_process_batch(model, version))
              .option("checkpointLocation", CHECKPOINT))
    writer = writer.trigger(availableNow=True) if args.once else writer.trigger(processingTime="5 seconds")
    query = writer.start()
    print(f"Job 3 démarré : {SILVER_PATH} -> {GOLD_PATH} + {TOPIC_ALERTS} "
          f"({'once' if args.once else 'continu'})", flush=True)
    query.awaitTermination()


if __name__ == "__main__":
    main()
