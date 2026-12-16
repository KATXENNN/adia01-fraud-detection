"""Tests SHAP, format JSON et niveaux (petit modèle synthétique entraîné dans le test, pas le modèle du projet)."""
import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from ml.src import explain as ex
from ml.src import frozen_model as fm

FEATURES = ["amount", "hour_of_day"] + ex.TYPE_COLS


def make_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    types = rng.choice(ex.TX_TYPES, n)
    df = pd.DataFrame({"transaction_id": [f"TX{i:08d}" for i in range(n)], "type": types,
                       "amount": rng.exponential(1e5, n), "hour_of_day": rng.integers(0, 24, n).astype(float)})
    for t in ex.TX_TYPES:
        df[f"type_{t}"] = (types == t).astype(float)
    risky = np.isin(types, ["TRANSFER", "CASH_OUT"]) & (df["amount"] > 1e5)
    df["is_fraud"] = (risky & (rng.random(n) < 0.6)).astype(int)
    return df


@pytest.fixture(scope="module")
def model():
    df = make_data()
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 3, "seed": 0},
                        xgb.DMatrix(df[FEATURES].astype(np.float32), label=df["is_fraud"], feature_names=FEATURES),
                        num_boost_round=20)
    return booster, df


def test_shap_additivity_and_grouping(model):
    booster, df = model
    shap_df, base = ex.shap_values(booster, df, FEATURES)
    margin = fm.predict_margin(booster, df, FEATURES)
    scores = fm.predict_scores(booster, df, FEATURES)
    gaps = ex.check_additivity(shap_df, base, margin, scores)
    assert gaps["ecart_max_logodds"] < 1e-4 and gaps["ecart_max_score"] < 1e-5
    grouped = ex.group_types(shap_df)
    assert list(grouped.columns) == ["amount", "hour_of_day", "type"]          # A : 3 features
    assert np.allclose(grouped.sum(axis=1), shap_df.sum(axis=1), atol=1e-6)    # le regroupement ne change rien


def test_additivity_failure_is_detected(model):
    booster, df = model
    shap_df, base = ex.shap_values(booster, df, FEATURES)
    with pytest.raises(AssertionError):
        ex.check_additivity(shap_df, base + 0.1, fm.predict_margin(booster, df, FEATURES),
                            fm.predict_scores(booster, df, FEATURES))


def test_levels_at_exact_thresholds():
    scores = [0.939, 0.9389999, 0.645, 0.6449999, 1.0, 0.0]
    assert list(fm.level(scores, 0.645, 0.939)) == ["CRITICAL", "SUSPECT", "SUSPECT", "OK", "CRITICAL", "OK"]


def test_explain_transaction_json_format(model):
    booster, df = model
    row = df.iloc[[3]]
    out = ex.explain_transaction(row, booster, FEATURES, 0.645, 0.939, "xgb-test")
    assert set(out) == {"transaction_id", "score", "level", "model_version", "top_features"}
    assert out["level"] in fm.LEVELS and out["model_version"] == "xgb-test"
    assert 1 <= len(out["top_features"]) <= ex.TOP_K
    shaps = [f["shap_value"] for f in out["top_features"]]
    assert shaps == sorted(shaps, key=abs, reverse=True)                        # trié par |SHAP|
    for f in out["top_features"]:
        assert set(f) == {"feature", "value", "shap_value", "direction"}
        assert (f["direction"] == "augmente le risque") == (f["shap_value"] > 0)
        if f["feature"] == "type":
            assert f["value"] == row["type"].iloc[0]                            # type lisible
    json.dumps(out)                                                             # sérialisable
    assert out["score"] == pytest.approx(float(fm.predict_scores(booster, row, FEATURES)[0]))


def test_sample_and_examples(model):
    _, df = model
    sample = ex.sample_val(df, n_normal=100)
    assert sample["is_fraud"].sum() == df["is_fraud"].sum() and (sample["is_fraud"] == 0).sum() == 100
    levels = np.where(df["amount"] > 2e5, "SUSPECT", "OK")
    picked = ex.pick_examples(df, levels)
    assert set(picked) == {"fraude_detectee", "fausse_alerte", "fraude_manquee"}
    row = df.set_index("transaction_id").loc[picked["fraude_manquee"]]
    assert row["is_fraud"] == 1 and row["amount"] <= 2e5
