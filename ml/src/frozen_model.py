"""Accès aux modèles GELÉS (ml/reports/frozen_selection.json) : rien n'est réentraîné ici.

Le fichier de chaque candidat contient plus d'arbres que la meilleure itération (A : 238 arbres dont
188 retenus ; B : 299 dont 249), car l'arrêt précoce attend 50 arbres sans progrès avant de s'arrêter.
load_selected_booster ne garde que les arbres retenus : les scores sont alors exactement ceux du gel.
"""
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from ml.src import freeze as fr

MODEL_VERSION_A = "xgb-paysim-A2-20261216-194846"    # même forme que gbt-paysim-AAAAMMJJ-HHMMSS (Job 3)
LEVELS = ("OK", "SUSPECT", "CRITICAL")                 # mêmes noms que le Job 3 et le contrat Gold


def load_frozen(path=fr.FROZEN_PATH):
    return json.loads(Path(path).read_text())


def model_file(entry) -> str:
    """Chemin du fichier .xgb.json d'un candidat gelé."""
    return next(p for p in entry["sha256"] if p.endswith(".xgb.json"))


def thresholds(entry):
    """Seuils gelés SUSPECT et CRITICAL d'un modèle."""
    return {"SUSPECT": entry["seuils"]["SUSPECT"], "CRITICAL": entry["seuils"]["CRITICAL"]}


def load_selected_booster(entry):
    """Vérifie l'empreinte SHA-256 du fichier gelé, puis renvoie un Booster limité aux arbres retenus."""
    path = model_file(entry)
    if fr.sha256_file(path) != entry["sha256"][path]:
        raise ValueError(f"empreinte SHA-256 différente du gel : {path}")
    booster = xgb.Booster()
    booster.load_model(path)
    selected = booster[: entry["best_iteration"]]     # arbres 0 .. best_iteration - 1
    selected.set_attr(best_iteration=None, best_score=None)   # plus d'arbres « en trop » à ignorer
    selected.feature_names = entry["features"]
    return selected


def predict_scores(booster, df, features):
    """Probabilité de fraude (score brut, celui du Job 3)."""
    X = df[features].to_numpy(dtype=np.float32)
    return booster.predict(xgb.DMatrix(X, feature_names=list(features)))


def predict_margin(booster, df, features):
    """Log-odds (avant la sigmoïde) : l'échelle dans laquelle SHAP est additif."""
    X = df[features].to_numpy(dtype=np.float32)
    return booster.predict(xgb.DMatrix(X, feature_names=list(features)), output_margin=True)


SILVER_COLS = ["transaction_id", "step", "type", "amount", "oldbalance_orig", "newbalance_orig",
               "oldbalance_dest", "newbalance_dest", "is_flagged_fraud"]   # colonnes Silver utilisées par add_features


def load_val_silver(spark, features):
    """val au format Silver (table transactions_history, sans is_fraud), puis les VRAIES features du Job 3
    (streaming/features.py add_features). Renvoie un DataFrame Spark : SILVER_COLS + features."""
    from pyspark.sql import functions as F
    from ml.src.data import load_transactions
    from streaming.features import add_features
    silver = load_transactions(spark).where(F.col("split") == "val").select(*SILVER_COLS)
    extra = [c for c in features if c not in SILVER_COLS]
    return add_features(silver).select(*SILVER_COLS, *extra)


def level(scores, suspect: float, critical: float):
    """Niveau d'alerte, même règle que le Job 3 : CRITICAL si score >= critical, SUSPECT si >= suspect, sinon OK."""
    s = np.asarray(scores, dtype=float)
    return np.where(s >= critical, "CRITICAL", np.where(s >= suspect, "SUSPECT", "OK"))
