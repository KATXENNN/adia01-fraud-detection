"""Second format (plan B, option de secours) : modèle A en PipelineModel Spark, SANS réentraînement.

  python -m ml.src.export_spark

Le format principal est le JSON natif (ml/handoff/zakariya/, écrit par handoff.py). Ce PipelineModel est
construit à partir de ce même fichier JSON (188 arbres) :
  VectorAssembler(features de A -> "features") + modèle XGBoost Spark (colonne "probability").
Sauvegarde LOCALE uniquement (models/youssef/spark/A2_pipeline, hors git) : jamais MinIO, jamais LATEST.

ATTENTION (testé le 2026-12-16, ml/reports/compatibilite_xgboost_3_2_0.json) : un PipelineModel enregistré
avec xgboost 2.1.4 NE SE RECHARGE PAS avec xgboost 3.2.0 (version du conteneur Spark) : erreur
« 'SparkXGBClassifierModel' object has no attribute 'use_gpu' ». Pour le Job 3, utiliser le JSON natif.
Vérification sur tout val : add_features (streaming/features.py) -> PipelineModel.load -> transform ->
vector_to_array("probability")[1], exactement comme le Job 3, puis comparaison avec les scores du gel.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from pyspark.ml import PipelineModel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from xgboost.spark import SparkXGBClassifier

from ml.src import freeze as fr
from ml.src import frozen_model as fm
from ml.src import train as tr
from ml.src.data import get_spark
from ml.src.handoff import HANDOFF_DIR, MODEL_NAME
from ml.src.run_thresholds import clean

SPARK_DIR = Path("models/youssef/spark/A2_pipeline")
CHECK_PATH = Path("ml/reports/spark_export_check.json")


def to_spark_model(native_json_path):
    """Met un modèle XGBoost DÉJÀ entraîné (fichier natif JSON) dans un modèle Spark, sans réentraînement.

    xgboost.spark n'offre pas de fonction publique pour cela. On fait les deux appels que
    SparkXGBClassifier.fit() fait lui-même juste après l'entraînement (xgboost/spark/core.py, 2.1.4) :
      - _create_pyspark_model : place le modèle dans un SparkXGBClassifierModel ;
      - _copyValues : recopie les paramètres de l'estimateur (colonnes "features" et "probability").
    Ce sont des fonctions INTERNES : elles peuvent changer d'une version de xgboost à l'autre.
    """
    model = xgb.XGBClassifier()
    model.load_model(str(native_json_path))          # fonction publique : relit les 188 arbres
    estimator = SparkXGBClassifier(features_col="features", probability_col="probability")
    return estimator._copyValues(estimator._create_pyspark_model(model))


def build_pipeline(spark_model, features):
    """Même forme que le pipeline actuel du Job 3 : VectorAssembler puis le classifieur."""
    assembler = VectorAssembler(inputCols=list(features), outputCol="features", handleInvalid="keep")
    return PipelineModel(stages=[assembler, spark_model])


def score_like_job3(pipeline, silver_features):
    """Score exactement comme le Job 3 : transform puis vector_to_array("probability")[1]."""
    return (pipeline.transform(silver_features)
            .withColumn("fraud_score", vector_to_array("probability")[1])
            .select("transaction_id", "fraud_score"))


def main():
    entry = fm.load_frozen()["modeles"]["A"]
    features, t = entry["features"], fm.thresholds(entry)
    native_path = HANDOFF_DIR / MODEL_NAME
    metadata = json.loads((HANDOFF_DIR / "metadata.json").read_text())
    if fr.sha256_file(native_path) != metadata["sha256_modele"]:
        raise ValueError("le modèle natif ne correspond pas à metadata.json : relancer python -m ml.src.handoff")

    spark = get_spark("export_spark")
    build_pipeline(to_spark_model(native_path), features).write().overwrite().save(str(SPARK_DIR))
    reloaded = PipelineModel.load(str(SPARK_DIR))
    scored = score_like_job3(reloaded, fm.load_val_silver(spark, features)).toPandas()
    val = tr.load_dataset(spark, splits=("val",))
    spark.stop()

    meta, original = fr.load_candidate(Path(entry["dossier"]))
    frozen = pd.DataFrame({"transaction_id": val["transaction_id"], "expected": fr.score(meta, original, val)})
    both = scored.merge(frozen, on="transaction_id", how="inner", validate="one_to_one")
    changes = fm.level(both["fraud_score"], t["SUSPECT"], t["CRITICAL"]) != fm.level(both["expected"], t["SUSPECT"],
                                                                                     t["CRITICAL"])
    check = {"chemin": str(SPARK_DIR), "etapes": [type(s).__name__ for s in reloaded.stages],
             "arbres": reloaded.stages[1].get_booster().num_boosted_rounds(),
             "lignes_val": len(val), "lignes_comparees": len(both),
             "ecart_max": float(np.abs(both["fraud_score"] - both["expected"]).max()),
             "changements_de_niveau": int(changes.sum()), "xgboost_version": xgb.__version__}
    CHECK_PATH.write_text(json.dumps(clean(check), indent=1, ensure_ascii=False))
    print(json.dumps(clean(check), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
