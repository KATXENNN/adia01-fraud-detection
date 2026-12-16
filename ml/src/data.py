"""Couche de données du modèle de scoring : tables Delta historiques + chargement.

Deux tables Delta séparées :
  - transactions historiques (train + val + test) : colonnes et types de Silver + colonne `split`,
    SANS is_fraud (comme le flux) ;
  - vérité terrain (transaction_id, is_fraud), construite depuis ground_truth.parquet (lu, jamais modifié).

Les chemins viennent de variables d'environnement : en local `data/delta/...`, plus tard `s3a://...`.
Reconstruire une table = l'écraser (nouvelle version Delta) : jamais de doublon, l'historique reste
lisible avec le time travel (`version=`).

  python -m ml.src.build_tables      # construit les deux tables
"""
import os

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

DATA_DIR = os.getenv("DATA_DIR", "data/processed")
TRANSACTIONS_PATH = os.getenv("TRANSACTIONS_PATH", "data/delta/transactions_history")
GROUND_TRUTH_PATH = os.getenv("GROUND_TRUTH_PATH", "data/delta/ground_truth")
SPLITS = ["train", "val", "test"]

# Colonnes de Silver (streaming/job2_bronze_to_silver.py) avec les types posés par le Job 1 / Job 2.
# Les colonnes techniques du flux (produced_at, bronze_ingested_at, status, silver_ingested_at)
# n'existent pas pour l'historique : elles ne sont pas reprises.
SILVER_TYPES = {
    "transaction_id": "string",
    "event_ts": "timestamp",
    "event_date": "date",
    "step": "int",
    "type": "string",
    "amount": "double",
    "account_orig": "string",
    "oldbalance_orig": "double",
    "newbalance_orig": "double",
    "account_dest": "string",
    "oldbalance_dest": "double",
    "newbalance_dest": "double",
    "is_flagged_fraud": "int",
}


def _full_path(path: str) -> str:
    """Chemin local -> absolu (Spark et Delta n'aiment pas les chemins relatifs). s3a:// inchangé."""
    return path if "://" in path else os.path.abspath(path)


def get_spark(app_name: str = "scoring-youssef", memory: str = "8g") -> SparkSession:
    """Spark local avec Delta, fuseau UTC, 8 Go (machine : 36 Go, 12 cœurs)."""
    builder = (SparkSession.builder.master("local[*]").appName(app_name)
               .config("spark.driver.memory", memory)
               # toPandas() de la table des features (~1,2 Go) dépasse la limite par défaut (1 Go)
               .config("spark.driver.maxResultSize", "4g")
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.driver.extraJavaOptions", "-Duser.timezone=UTC")
               .config("spark.sql.shuffle.partitions", "24")
               .config("spark.ui.showConsoleProgress", "false")
               .config("spark.sql.execution.arrow.pyspark.enabled", "true")
               # les parquets pandas stockent les dates en nanosecondes : Spark les lit en entier (long)
               .config("spark.sql.legacy.parquet.nanosAsLong", "true")
               .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
               .config("spark.sql.catalog.spark_catalog",
                       "org.apache.spark.sql.delta.catalog.DeltaCatalog"))
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read_split(spark, split: str, data_dir: str = DATA_DIR):
    """Lit un parquet (train, val ou test) et le met au format Silver, sans is_fraud."""
    df = spark.read.parquet(_full_path(f"{data_dir}/{split}.parquet"))
    # event_time = nanosecondes depuis 1970 (UTC). Division ENTIÈRE par 1000 -> microsecondes :
    # aucun arrondi possible (les valeurs sont des secondes entières).
    event_ts = F.timestamp_micros(F.expr("event_time div 1000"))
    out = (df.withColumn("event_ts", event_ts)
             .withColumn("event_date", F.to_date("event_ts"))
             # comme le Job 2 : is_flagged_fraud absent -> 0
             .withColumn("is_flagged_fraud", F.coalesce(F.col("is_flagged_fraud"), F.lit(0))))
    cols = [F.col(name).cast(typ).alias(name) for name, typ in SILVER_TYPES.items()]
    return out.select(*cols, F.lit(split).alias("split"))


def build_transactions_table(spark, data_dir: str = DATA_DIR, path: str = TRANSACTIONS_PATH):
    """Écrit train + val + test dans une table Delta (écrasée à chaque reconstruction)."""
    df = read_split(spark, SPLITS[0], data_dir)
    for split in SPLITS[1:]:
        df = df.unionByName(read_split(spark, split, data_dir))
    (df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
       .partitionBy("event_date").save(_full_path(path)))


def build_ground_truth_table(spark, data_dir: str = DATA_DIR, path: str = GROUND_TRUTH_PATH):
    """Écrit (transaction_id, is_fraud) dans une table Delta séparée. Le parquet n'est que lu."""
    df = spark.read.parquet(_full_path(f"{data_dir}/ground_truth.parquet"))
    (df.select(F.col("transaction_id").cast("string"), F.col("is_fraud").cast("int"))
       .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
       .save(_full_path(path)))


def load_transactions(spark, version=None, path: str = TRANSACTIONS_PATH):
    """Table des transactions ; `version` = numéro de version Delta (time travel), None = la dernière."""
    reader = spark.read.format("delta")
    if version is not None:
        reader = reader.option("versionAsOf", version)
    return reader.load(_full_path(path))


def load_labels(spark, path: str = GROUND_TRUTH_PATH):
    """Vérité terrain (dernière version)."""
    return spark.read.format("delta").load(_full_path(path))


def load_training_data(spark, split: str, version=None,
                       transactions_path: str = TRANSACTIONS_PATH,
                       ground_truth_path: str = GROUND_TRUTH_PATH):
    """Transactions d'un split + is_fraud (jointure sur transaction_id).
    `version` s'applique à la table des transactions ; les labels sont pris à leur dernière version."""
    tx = load_transactions(spark, version, transactions_path).where(F.col("split") == split)
    labels = load_labels(spark, ground_truth_path)
    return tx.join(labels, "transaction_id", "inner")
