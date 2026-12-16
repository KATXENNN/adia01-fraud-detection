"""Tests des exports : arbres retenus, JSON natif, échantillon, check_model.py, PipelineModel Spark."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from ml.src import export_spark as es
from ml.src import freeze as fr
from ml.src import frozen_model as fm
from ml.src import handoff as ho
from ml.tests.test_explain import FEATURES, make_data

CHECK_MODEL = Path(__file__).resolve().parents[1] / "handoff" / "zakariya" / "check_model.py"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Modèle de 30 arbres dont seuls les 20 premiers sont « retenus » (comme l'arrêt précoce)."""
    df = make_data(n=800, seed=1)
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 3, "seed": 0},
                        xgb.DMatrix(df[FEATURES].astype(np.float32), label=df["is_fraud"], feature_names=FEATURES),
                        num_boost_round=30)
    path = tmp_path_factory.mktemp("gel") / "essai.xgb.json"
    booster.save_model(str(path))
    entry = {"sha256": {str(path): fr.sha256_file(path)}, "best_iteration": 20, "features": FEATURES}
    return df, booster, entry, path


def test_selected_trees_only(trained):
    df, booster, entry, _ = trained
    selected = fm.load_selected_booster(entry)
    assert selected.num_boosted_rounds() == 20
    expected = booster.predict(xgb.DMatrix(df[FEATURES].astype(np.float32)), iteration_range=(0, 20))
    assert np.abs(fm.predict_scores(selected, df, FEATURES) - expected).max() == 0.0


def test_hash_mismatch_refused(trained, tmp_path):
    _, booster, entry, path = trained
    bad = {**entry, "sha256": {str(path): "0" * 64}}
    with pytest.raises(ValueError, match="SHA-256"):
        fm.load_selected_booster(bad)


def test_native_export_roundtrip(trained, tmp_path):
    df, _, entry, _ = trained
    selected = fm.load_selected_booster(entry)
    reloaded = ho.export_native(selected, tmp_path / "modele.json")
    assert reloaded.num_boosted_rounds() == 20
    assert np.abs(fm.predict_scores(reloaded, df, FEATURES) - fm.predict_scores(selected, df, FEATURES)).max() == 0.0


def scored_frame(trained):
    df, _, entry, _ = trained
    out = df.copy()
    out["expected_score"] = fm.predict_scores(fm.load_selected_booster(entry), df, FEATURES).astype(float)
    s, c = np.quantile(out["expected_score"], [0.80, 0.95])
    out["expected_level"] = fm.level(out["expected_score"], s, c)
    return out, s, c


def test_select_sample(trained):
    df, s, c = scored_frame(trained)
    sample = ho.select_sample(df, s, c)
    assert len(sample) == 50 and sample["transaction_id"].is_unique
    assert set(sample["expected_level"]) == set(fm.LEVELS) and set(sample["type"]) == set(ho.TX_TYPES)
    below = df[df["expected_score"] < c]["expected_score"].max()               # plus proche sous CRITICAL
    above = df[df["expected_score"] >= c]["expected_score"].min()              # plus proche au-dessus
    assert below in set(sample["expected_score"]) and above in set(sample["expected_score"])


def load_check_model():
    """Importe check_model.py depuis son chemin, sans écrire de __pycache__ dans le dossier de livraison."""
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("check_model", CHECK_MODEL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = False
    return module


def make_handoff(trained, folder: Path):
    """Petit dossier de livraison au même format que ml/handoff/zakariya."""
    df, s, c = scored_frame(trained)
    _, _, entry, _ = trained
    ho.export_native(fm.load_selected_booster(entry), folder / "m.json")
    ho.select_sample(df, s, c).drop(columns=["is_fraud"]).to_parquet(folder / "sample_50.parquet", index=False)
    (folder / "metadata.json").write_text(json.dumps({
        "fichier_modele": "m.json", "features": FEATURES, "nombre_arbres": 20,
        "seuils": {"SUSPECT": s, "CRITICAL": c}, "sha256_modele": fr.sha256_file(folder / "m.json")}))


def test_check_model_ok_and_failures(trained, tmp_path):
    cm = load_check_model()
    make_handoff(trained, tmp_path)
    assert cm.check(tmp_path)["ok"]
    sample = pd.read_parquet(tmp_path / "sample_50.parquet")
    sample.loc[0, "expected_score"] += 1e-3                                     # écart > 1e-5
    sample.to_parquet(tmp_path / "sample_50.parquet", index=False)
    r = cm.check(tmp_path)
    assert not r["ok"] and r["ecart_max"] > 1e-5
    meta = json.loads((tmp_path / "metadata.json").read_text())
    meta["sha256_modele"] = "0" * 64                                            # empreinte fausse
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    assert not cm.check(tmp_path)["empreinte_ok"]


def test_check_model_is_standalone():
    imports = [l for l in CHECK_MODEL.read_text().splitlines() if l.startswith(("import ", "from "))]
    allowed = {"hashlib", "json", "sys", "pathlib", "numpy", "pandas", "xgboost"}
    assert {l.split()[1].split(".")[0] for l in imports} <= allowed


def test_spark_pipeline_same_scores(spark, trained, tmp_path):
    df, _, entry, _ = trained
    native = tmp_path / "m.json"
    ho.export_native(fm.load_selected_booster(entry), native)
    es.build_pipeline(es.to_spark_model(native), FEATURES).write().overwrite().save(str(tmp_path / "pm"))
    from pyspark.ml import PipelineModel
    reloaded = PipelineModel.load(str(tmp_path / "pm"))
    assert reloaded.stages[1].get_booster().num_boosted_rounds() == 20
    sdf = spark.createDataFrame(df[["transaction_id"] + FEATURES])
    got = es.score_like_job3(reloaded, sdf).toPandas().set_index("transaction_id")["fraud_score"]
    expected = pd.Series(fm.predict_scores(fm.load_selected_booster(entry), df, FEATURES), index=df["transaction_id"])
    assert np.abs(got.loc[expected.index].to_numpy() - expected.to_numpy()).max() == 0.0
