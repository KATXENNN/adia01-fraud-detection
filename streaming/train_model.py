"""Entraîne le modèle de scoring (Spark MLlib, GBT) et le publie dans MinIO.

  python streaming/train_model.py --synthetic                       # modèle de DÉMONSTRATION
  python streaming/train_model.py --data /app/data/train.parquet --val /app/data/val.parquet --sample 500000

Déséquilibre : poids de classe (la fraude pèse n_neg/n_pos, plafonné à 100).
Métriques : AUC-PR (jamais l'accuracy), précision et rappel au seuil 0,5.
Le modèle synthétique sert à faire tourner le pipeline ; il est à REMPLACER par un entraînement
sur PaySim (train.parquet de Hamza) pour obtenir de vraies performances.
"""
import argparse
import datetime as dt
import os

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from features import FEATURE_COLS, TX_TYPES, add_features
from model_store import model_path, set_latest
from spark_session import get_spark


def synthetic_df(spark, n: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = rng.choice(TX_TYPES, size=n, p=[0.35, 0.10, 0.35, 0.01, 0.19])
    old_o = rng.lognormal(9, 1.5, n)
    amount = old_o * rng.uniform(0.01, 0.8, n)
    new_o = old_o - amount
    old_d = np.where(rng.random(n) < 0.4, 0.0, rng.lognormal(9, 1.5, n))
    new_d = old_d + amount
    new_o = np.where(t == "CASH_IN", old_o + amount, new_o)
    fraud = (rng.random(n) < 0.02) & np.isin(t, ["TRANSFER", "CASH_OUT"])
    amt_f = rng.uniform(1e5, 1e6, n)
    amount = np.where(fraud, amt_f, amount)
    old_o = np.where(fraud, amt_f, old_o)
    new_o = np.where(fraud, 0.0, new_o)
    old_d = np.where(fraud, 0.0, old_d)
    new_d = np.where(fraud, np.where(t == "TRANSFER", 0.0, amt_f), new_d)
    pdf = pd.DataFrame({"type": t, "step": rng.integers(1, 744, n).astype("int32"),
                        "amount": amount, "oldbalance_orig": old_o, "newbalance_orig": new_o,
                        "oldbalance_dest": old_d, "newbalance_dest": new_d,
                        "is_flagged_fraud": 0, "is_fraud": fraud.astype("int32")})
    return spark.createDataFrame(pdf)


def prepare(df):
    return add_features(df).select(*FEATURE_COLS, F.col("is_fraud").cast("double").alias("label"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=100000, help="taille du jeu synthétique")
    ap.add_argument("--data", help="parquet d'entraînement (colonnes du contrat + is_fraud)")
    ap.add_argument("--val", help="parquet de validation (sinon découpage 80/20)")
    ap.add_argument("--sample", type=int, default=0, help="limite de lignes (0 = tout)")
    args = ap.parse_args()
    if not (args.synthetic or args.data):
        ap.error("donner --synthetic ou --data")

    spark = get_spark("train_model")
    spark.sparkContext.setLogLevel("ERROR")
    spark.conf.set("spark.sql.legacy.parquet.nanosAsLong", "true")  # parquets pandas : dates en nanosecondes

    if args.synthetic:
        df = prepare(synthetic_df(spark, args.n))
        train, val = df.randomSplit([0.8, 0.2], seed=42)
    else:
        raw = spark.read.parquet(args.data)
        if args.sample:
            frauds = raw.where("is_fraud = 1")
            normals = raw.where("is_fraud = 0")
            frac = min(1.0, args.sample / max(normals.count(), 1))
            raw = frauds.unionByName(normals.sample(False, frac, seed=42))
        train = prepare(raw)
        val = prepare(spark.read.parquet(args.val)) if args.val else None
        if val is None:
            train, val = train.randomSplit([0.8, 0.2], seed=42)

    train = train.cache()
    n_pos = train.where("label = 1").count()
    n_neg = train.where("label = 0").count()
    w_pos = min(n_neg / max(n_pos, 1), 100.0)
    print(f"train : {n_pos} fraudes / {n_neg} normales -> poids fraude = {w_pos:.1f}")
    train = train.withColumn("w", F.when(F.col("label") == 1, F.lit(w_pos)).otherwise(F.lit(1.0)))

    pipeline = Pipeline(stages=[
        VectorAssembler(inputCols=FEATURE_COLS, outputCol="features", handleInvalid="keep"),
        GBTClassifier(featuresCol="features", labelCol="label", weightCol="w",
                      maxIter=40, maxDepth=5, seed=42),
    ])
    model = pipeline.fit(train)

    pred = (model.transform(val)
            .withColumn("score", vector_to_array("probability")[1]).cache())
    auc_pr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR").evaluate(pred)
    auc_roc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC").evaluate(pred)
    tp = pred.where("score >= 0.5 AND label = 1").count()
    fp = pred.where("score >= 0.5 AND label = 0").count()
    fn = pred.where("score < 0.5 AND label = 1").count()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    print(f"VALIDATION : AUC-PR={auc_pr:.4f} AUC-ROC={auc_roc:.4f} "
          f"précision@0.5={precision:.3f} rappel@0.5={recall:.3f} (tp={tp} fp={fp} fn={fn})")

    source = "synth" if args.synthetic else "paysim"
    version = f"gbt-{source}-{dt.datetime.utcnow():%Y%m%d-%H%M%S}"
    model.write().overwrite().save(model_path(version))
    set_latest(version)
    print(f"Modèle publié : {version} -> {model_path(version)}")

    try:                                    # suivi MLflow optionnel (ne bloque jamais l'entraînement)
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
        import mlflow
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
        mlflow.set_experiment("fraud_model")
        with mlflow.start_run(run_name=version):
            mlflow.log_params({"source": source, "w_pos": round(w_pos, 2), "maxIter": 40,
                               "maxDepth": 5, "n_features": len(FEATURE_COLS), "version": version})
            mlflow.log_metrics({"auc_pr": auc_pr, "auc_roc": auc_roc,
                                "precision_05": precision, "recall_05": recall})
        print("Métriques envoyées à MLflow")
    except Exception as e:
        print(f"(MLflow ignoré : {type(e).__name__})")


if __name__ == "__main__":
    main()
