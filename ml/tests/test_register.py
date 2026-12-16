"""Tests MLflow : choix de l'URI, métriques plates, enregistrement puis rechargement (magasin temporaire)."""
import mlflow
import numpy as np
import xgboost as xgb

from ml.src import register as rg
from ml.tests.test_explain import FEATURES, make_data


def test_tracking_uri_priority(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://serveur:5000")
    assert rg.tracking_uri("file:/tmp/x") == "file:/tmp/x"            # l'option d'abord
    assert rg.tracking_uri() == "http://serveur:5000"                  # puis la variable
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    assert rg.tracking_uri().startswith("file:") and rg.tracking_uri().endswith("/mlruns")   # sinon local


def test_flat_metrics():
    r = {"val": {"precision": 0.9, "rappel": 0.2, "alertes_par_jour": 60.0, "cout_C1000": 1.0},
         "test": {"precision": 0.8, "rappel": 0.25, "alertes_par_jour": 80.0, "cout_C1000": 2.0}}
    res = {"auc_pr": {"A": {"val": 0.3, "test": 0.4, "ic95": [0.38, 0.42]}},
           "par_type": {"A": {"TRANSFER": 0.2, "CASH_OUT": 0.5}}, "seuils": {"A": {"CRITICAL": r}}}
    m = rg.flat_metrics("A", res)
    assert m["test_auc_pr"] == 0.4 and m["test_auc_pr_TRANSFER"] == 0.2
    assert m["val_CRITICAL_precision"] == 0.9 and m["test_CRITICAL_rappel"] == 0.25


def test_log_register_reload(tmp_path):
    df = make_data(n=400, seed=2)
    X = df[FEATURES].astype(np.float32)
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 2, "seed": 0},
                        xgb.DMatrix(X, label=df["is_fraud"], feature_names=FEATURES), num_boost_round=10)
    expected = booster.predict(xgb.DMatrix(X, feature_names=FEATURES)).astype(float)
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())            # magasin temporaire, pas mlruns/
    mlflow.set_experiment("test")
    with mlflow.start_run():
        info = mlflow.xgboost.log_model(booster, artifact_path="model", model_format="json",
                                        signature=mlflow.models.infer_signature(X, expected),
                                        input_example=X.head(3), registered_model_name="modele-test")
    r = rg.check_reload(f"models:/modele-test/{info.registered_model_version}", df, FEATURES, expected, 0.5, 0.9)
    assert r == {"lignes": 400, "ecart_max": 0.0, "changements_de_niveau": 0}
