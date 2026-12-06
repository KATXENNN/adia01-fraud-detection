"""Benchmark d'inférence : Spark MLlib (modèle publié) vs scikit-learn, sur les MÊMES features.
Usage : python streaming/benchmark_inference.py

Mesure la latence (médiane de 5 passes) et le débit pour plusieurs tailles de micro-batch.
Le calcul des features est exclu des deux côtés : on mesure uniquement le scoring.
"""
import statistics
import time

import numpy as np
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F
from sklearn.ensemble import HistGradientBoostingClassifier

from features import FEATURE_COLS, add_features
from model_store import get_latest, model_path
from spark_session import get_spark

SIZES = [100, 1000, 10000, 50000]
REPEATS = 5
TRAIN = "/app/data/processed/train.parquet"
TEST = "/app/data/processed/test.parquet"


def main():
    spark = get_spark("benchmark_inference")
    spark.sparkContext.setLogLevel("ERROR")
    spark.conf.set("spark.sql.legacy.parquet.nanosAsLong", "true")

    version = get_latest()
    model = PipelineModel.load(model_path(version))
    print(f"Modèle MLlib : {version}")

    # --- modèle scikit-learn entraîné sur les mêmes features et le même échantillon ---
    raw = spark.read.parquet(TRAIN)
    frauds = raw.where("is_fraud = 1")
    normals = raw.where("is_fraud = 0")
    frac = min(1.0, 200000 / max(normals.count(), 1))
    sample = frauds.unionByName(normals.sample(False, frac, seed=42))
    pdf = (add_features(sample)
           .select(*FEATURE_COLS, F.col("is_fraud").cast("double").alias("label")).toPandas())
    X, y = pdf[FEATURE_COLS].to_numpy(), pdf["label"].to_numpy()
    w = np.where(y == 1, min((y == 0).sum() / max((y == 1).sum(), 1), 100.0), 1.0)
    t0 = time.perf_counter()
    clf = HistGradientBoostingClassifier(max_iter=100, max_depth=5, random_state=42)
    clf.fit(X, y, sample_weight=w)
    print(f"scikit-learn (HistGradientBoosting) entraîné en {time.perf_counter() - t0:.1f} s "
          f"sur {len(y)} lignes\n")

    # --- données de test : features calculées une seule fois ---
    test = (add_features(spark.read.parquet(TEST).limit(max(SIZES)))
            .select(*FEATURE_COLS).cache())
    test.count()
    X_test = test.toPandas().to_numpy()

    print(f"{'batch':>7} | {'MLlib ms':>9} {'tx/s':>9} | {'sklearn ms':>10} {'tx/s':>11} | {'rapport':>8}")
    for n in SIZES:
        sub = test.limit(n).cache()
        sub.count()

        def run_spark():
            t = time.perf_counter()
            model.transform(sub).select("probability").write.format("noop").mode("overwrite").save()
            return time.perf_counter() - t

        run_spark()                                   # passe de chauffe
        t_spark = statistics.median(run_spark() for _ in range(REPEATS))

        xs = X_test[:n]
        clf.predict_proba(xs)                         # passe de chauffe

        def run_sk():
            t = time.perf_counter()
            clf.predict_proba(xs)
            return time.perf_counter() - t

        t_sk = statistics.median(run_sk() for _ in range(REPEATS))
        print(f"{n:>7} | {t_spark * 1000:>9.0f} {n / t_spark:>9.0f} | "
              f"{t_sk * 1000:>10.1f} {n / t_sk:>11.0f} | {t_spark / t_sk:>7.0f}x")
        sub.unpersist()


if __name__ == "__main__":
    main()
