"""Enregistrement MLflow des modèles gelés A et B (expérience scoring-youssef). A = candidat de déploiement.

  python -m ml.src.register                                   # MLflow local (dossier mlruns/)
  MLFLOW_TRACKING_URI=http://localhost:5000 python -m ml.src.register   # serveur de l'équipe (plus tard)
     (artefacts sur MinIO : définir aussi MLFLOW_S3_ENDPOINT_URL=http://localhost:9000,
      AWS_ACCESS_KEY_ID et AWS_SECRET_ACCESS_KEY)
  python -m ml.src.register --tracking-uri <uri>              # l'option a priorité sur la variable

Rien n'est réentraîné : on enregistre les Booster limités aux arbres retenus (A : 188, B : 249).
Les métriques val et test sont LUES dans ml/reports (test n'est jamais rechargé).
Preuve finale : le modèle enregistré est rechargé (models:/fraude-xgb-youssef/<version>) et redonne
les scores du gel sur tout val.
"""
import argparse
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

from ml.src import freeze as fr
from ml.src import frozen_model as fm
from ml.src import train as tr
from ml.src.data import get_spark
from ml.src.run_thresholds import clean

EXPERIMENT = "scoring-youssef"
REGISTERED_NAME = "fraude-xgb-youssef"
ALIAS = "candidat-deploiement"
TEST_RESULTS = Path("ml/reports/test_results.json")
CHECK_PATH = Path("ml/reports/mlflow_registration.json")


def tracking_uri(arg=None) -> str:
    """Option --tracking-uri, sinon variable MLFLOW_TRACKING_URI, sinon dossier local mlruns/."""
    return arg or os.getenv("MLFLOW_TRACKING_URI") or Path("mlruns").resolve().as_uri()


def flat_metrics(name: str, test_results) -> dict:
    """Métriques val et test d'un modèle, lues dans test_results.json, en noms plats pour MLflow."""
    a = test_results["auc_pr"][name]
    out = {"val_auc_pr": a["val"], "test_auc_pr": a["test"],
           "test_auc_pr_ic95_bas": a["ic95"][0], "test_auc_pr_ic95_haut": a["ic95"][1]}
    for t, v in test_results["par_type"][name].items():
        out[f"test_auc_pr_{t}"] = v
    for label, r in test_results["seuils"][name].items():
        for split in ("val", "test"):
            for k in ("precision", "rappel", "alertes_par_jour", "cout_C1000"):
                out[f"{split}_{label}_{k}"] = r[split][k]
    return out


def log_model(name, entry, example, test_results, frozen, register: bool):
    """Un run MLflow pour un modèle gelé : paramètres, tags, métriques, artefacts et le modèle.
    Si register : enregistre aussi le modèle sous REGISTERED_NAME. Renvoie le ModelInfo de MLflow."""
    booster = fm.load_selected_booster(entry)
    meta = json.loads((Path(entry["dossier"]) / "meta.json").read_text())
    X = example[entry["features"]].astype(np.float32)
    signature = infer_signature(X, fm.predict_scores(booster, X, entry["features"]))
    with mlflow.start_run(run_name=f"gel_{name}_{entry['essai']}"):
        mlflow.log_params({**meta["params"], "features": json.dumps(entry["features"]),
                           "arbres_retenus": entry["best_iteration"], "seed": meta["seed"],
                           "seuil_SUSPECT": entry["seuils"]["SUSPECT"],
                           "seuil_CRITICAL": entry["seuils"]["CRITICAL"]})
        model_path = fm.model_file(entry)
        mlflow.set_tags({"role": "candidat de déploiement" if name == "A" else "comparaison (avec fenêtres)",
                         "essai": entry["essai"], "source_version": frozen["donnees"]["source_version"],
                         "commit_gel": frozen["commit"], "commit_enregistrement": fr.git_commit(),
                         "sha256_fichier_gele": entry["sha256"][model_path],
                         "model_version": fm.MODEL_VERSION_A if name == "A" else ""})
        mlflow.log_metrics(flat_metrics(name, test_results))
        mlflow.log_artifact(str(fr.FROZEN_PATH))
        mlflow.log_artifact(str(TEST_RESULTS))
        return mlflow.xgboost.log_model(booster, artifact_path="model", signature=signature,
                                        input_example=X.head(5), model_format="json",
                                        registered_model_name=REGISTERED_NAME if register else None)


def check_reload(model_uri: str, df, features, expected, suspect: float, critical: float) -> dict:
    """Recharge le modèle depuis MLflow (pyfunc) et compare ses scores aux scores attendus."""
    scores = mlflow.pyfunc.load_model(model_uri).predict(df[features].astype(np.float32))
    scores = np.asarray(scores, dtype=float)
    return {"lignes": len(df), "ecart_max": float(np.abs(scores - expected).max()),
            "changements_de_niveau": int((fm.level(scores, suspect, critical)
                                          != fm.level(expected, suspect, critical)).sum())}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracking-uri", default=None)
    args = parser.parse_args(argv)
    uri = tracking_uri(args.tracking_uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)

    frozen = fm.load_frozen()
    test_results = json.loads(TEST_RESULTS.read_text())
    spark = get_spark("register")
    val = tr.load_dataset(spark, splits=("val",))            # val seulement
    spark.stop()

    infos = {name: log_model(name, entry, val, test_results, frozen, register=(name == "A"))
             for name, entry in frozen["modeles"].items()}
    version = infos["A"].registered_model_version
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(REGISTERED_NAME, ALIAS, version)
    client.set_model_version_tag(REGISTERED_NAME, version, "model_version", fm.MODEL_VERSION_A)

    entry = frozen["modeles"]["A"]
    meta, original = fr.load_candidate(Path(entry["dossier"]))
    t = fm.thresholds(entry)
    reload = check_reload(f"models:/{REGISTERED_NAME}/{version}", val, entry["features"],
                          fr.score(meta, original, val).astype(float), t["SUSPECT"], t["CRITICAL"])
    result = {"tracking_uri_type": uri.split(":")[0], "experience": EXPERIMENT, "modele_enregistre": REGISTERED_NAME,
              "version": version, "alias": ALIAS, "model_version": fm.MODEL_VERSION_A,
              "runs": {n: i.run_id for n, i in infos.items()}, "rechargement_A_sur_val": reload}
    CHECK_PATH.write_text(json.dumps(clean(result), indent=1, ensure_ascii=False))
    print(json.dumps(clean(result), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
