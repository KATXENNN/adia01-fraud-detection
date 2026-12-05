"""Évalue le dernier modèle publié sur un parquet (ex. test.parquet) : AUC + tableau par seuil.
Usage : python streaming/eval_model.py --data /app/data/processed/test.parquet [--limit 300000]
"""
import argparse

from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from features import add_features
from model_store import get_latest, model_path
from spark_session import get_spark

THRESHOLDS = [0.3, 0.5, 0.7, 0.85, 0.95]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    spark = get_spark("eval_model")
    spark.sparkContext.setLogLevel("ERROR")
    spark.conf.set("spark.sql.legacy.parquet.nanosAsLong", "true")

    version = get_latest()
    model = PipelineModel.load(model_path(version))
    df = spark.read.parquet(args.data)
    if args.limit:
        df = df.limit(args.limit)
    feat = add_features(df).withColumn("label", F.col("is_fraud").cast("double"))
    pred = (model.transform(feat)
            .withColumn("score", vector_to_array("probability")[1])
            .select("label", "score", "rawPrediction").cache())

    auc_pr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR").evaluate(pred)
    auc_roc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC").evaluate(pred)

    aggs = [F.count("*").alias("n"), F.sum("label").alias("n_fraud")]
    for t in THRESHOLDS:
        k = round(t * 100)
        aggs += [F.sum(F.when((F.col("score") >= t) & (F.col("label") == 1), 1).otherwise(0)).alias(f"tp_{k}"),
                 F.sum(F.when((F.col("score") >= t) & (F.col("label") == 0), 1).otherwise(0)).alias(f"fp_{k}")]
    row = pred.agg(*aggs).first()
    n, n_fraud = int(row["n"]), int(row["n_fraud"])

    print(f"\nModèle : {version}")
    print(f"Données : {args.data} -> {n} lignes, {n_fraud} fraudes ({100 * n_fraud / n:.3f} %)")
    print(f"AUC-PR = {auc_pr:.4f} | AUC-ROC = {auc_roc:.4f}\n")
    print(f"{'seuil':>6} {'alertes':>9} {'tp':>6} {'fp':>7} {'fn':>6} {'précision':>10} {'rappel':>8}")
    for t in THRESHOLDS:
        k = round(t * 100)
        tp, fp = int(row[f"tp_{k}"]), int(row[f"fp_{k}"])
        fn = n_fraud - tp
        print(f"{t:>6.2f} {tp + fp:>9} {tp:>6} {fp:>7} {fn:>6} "
              f"{tp / max(tp + fp, 1):>10.3f} {tp / max(n_fraud, 1):>8.3f}")


if __name__ == "__main__":
    main()
