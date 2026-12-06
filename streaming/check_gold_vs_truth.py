"""Compare Gold à la vérité terrain (ground_truth.parquet) : le pipeline détecte-t-il les vraies fraudes ?
Usage : python streaming/check_gold_vs_truth.py"""
import os
from spark_session import get_spark

SUFFIX = os.getenv("PATH_SUFFIX", "")
spark = get_spark("check_gold_vs_truth")
spark.sparkContext.setLogLevel("ERROR")
spark.conf.set("spark.sql.legacy.parquet.nanosAsLong", "true")

gold = spark.read.format("delta").load("s3a://gold/scored_transactions" + SUFFIX)
truth = spark.read.parquet("/app/data/processed/ground_truth.parquet")
j = gold.join(truth, "transaction_id", "left").cache()
n = j.count()
n_nomatch = j.where("is_fraud IS NULL").count()
n_fraud = j.where("is_fraud = 1").count()
print(f"Gold : {n} lignes ; sans vérité terrain : {n_nomatch}")
print(f"Vraies fraudes dans Gold : {n_fraud}")
for name, cond in [("SUSPECT ou CRITICAL (>=0,5)", "alert_level != 'OK'"),
                   ("CRITICAL (>=0,85)", "alert_level = 'CRITICAL'")]:
    tp = j.where(f"({cond}) AND is_fraud = 1").count()
    fp = j.where(f"({cond}) AND is_fraud = 0").count()
    fn = n_fraud - tp
    print(f"{name:30s} alertes={tp + fp:5d} tp={tp:5d} fp={fp:4d} fn={fn:4d} "
          f"précision={tp / max(tp + fp, 1):.3f} rappel={tp / max(n_fraud, 1):.3f}")
