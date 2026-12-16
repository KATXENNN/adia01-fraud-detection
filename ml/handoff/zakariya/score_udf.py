"""Exemple pour le Job 3 : score du modèle A (JSON natif XGBoost) avec une pandas UDF.

Dépend seulement de pyspark, pandas, numpy et xgboost (déjà dans l'image Spark) : rien du dossier ml/.
Entrée : la sortie de streaming/features.py add_features. Sortie : une colonne double (probabilité de fraude).

Utilisation (voir README.md) :
    spark.sparkContext.addPyFile(f"{MODEL_DIR}/score_udf.py")   # les workers Python peuvent importer ce module
    meta = load_metadata(MODEL_DIR)                              # vérifie l'empreinte SHA-256 du modèle
    scored = add_score(add_features(df), MODEL_DIR)              # ajoute la colonne fraud_score
"""
import hashlib
import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_metadata(model_dir: str):
    """Lit metadata.json et vérifie que le fichier du modèle a bien l'empreinte attendue.
    Lève ValueError sinon (le Job 3 passe alors sur son fallback par règles)."""
    with open(os.path.join(model_dir, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    path = os.path.join(model_dir, meta["fichier_modele"])
    if sha256_file(path) != meta["sha256_modele"]:
        raise ValueError(f"empreinte SHA-256 inattendue pour {path}")
    return meta


@lru_cache(maxsize=None)
def _booster(model_path: str):
    """Charge le modèle UNE fois par processus Python (worker), puis le garde en mémoire."""
    import xgboost as xgb
    booster = xgb.Booster()
    booster.load_model(model_path)
    booster.set_param({"nthread": 1})     # plusieurs workers tournent en parallèle : 1 thread chacun
    return booster


def add_score(features_df, model_dir: str, col: str = "fraud_score"):
    """Ajoute la colonne `col` (double) = probabilité de fraude du modèle A.
    Les features sont passées dans l'ordre de metadata.json, quel que soit l'ordre des colonnes de features_df."""
    meta = load_metadata(model_dir)
    features = meta["features"]
    model_path = os.path.join(model_dir, meta["fichier_modele"])

    @F.pandas_udf(DoubleType())
    def score(batch: pd.DataFrame) -> pd.Series:
        import xgboost as xgb
        X = batch[features].to_numpy(dtype=np.float32)
        p = _booster(model_path).predict(xgb.DMatrix(X, feature_names=features))
        return pd.Series(p.astype(np.float64))

    return features_df.withColumn(col, score(F.struct(*[F.col(c).cast("double").alias(c) for c in features])))
