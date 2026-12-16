"""Tests de l'exemple pour le Job 3 (ml/handoff/zakariya/score_udf.py) sur un petit modèle synthétique."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.src import frozen_model as fm
from ml.tests.test_explain import FEATURES
from ml.tests.test_export import make_handoff, trained  # noqa: F401  (fixture réutilisée)

FOLDER = Path(__file__).resolve().parents[1] / "handoff" / "zakariya"


@pytest.fixture(scope="module")
def score_udf(spark):
    """Import comme dans le Job 3 : dossier dans sys.path + addPyFile, sans __pycache__."""
    sys.path.insert(0, str(FOLDER))
    spark.sparkContext.addPyFile(str(FOLDER / "score_udf.py"))
    sys.dont_write_bytecode = True
    import score_udf as module
    sys.dont_write_bytecode = False
    return module


def test_udf_scores_equal_model_any_column_order(spark, score_udf, trained, tmp_path):  # noqa: F811
    df, _, entry, _ = trained
    make_handoff(trained, tmp_path)
    shuffled = df[["transaction_id"] + FEATURES[::-1]]              # ordre des colonnes inversé
    out = score_udf.add_score(spark.createDataFrame(shuffled), str(tmp_path)).toPandas()
    assert str(out["fraud_score"].dtype) == "float64"
    expected = pd.Series(fm.predict_scores(fm.load_selected_booster(entry), df, FEATURES), index=df["transaction_id"])
    got = out.set_index("transaction_id")["fraud_score"].loc[expected.index]
    assert np.abs(got.to_numpy() - expected.to_numpy()).max() == 0.0


def test_udf_refuses_wrong_hash(score_udf, trained, tmp_path):  # noqa: F811
    make_handoff(trained, tmp_path)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    meta["sha256_modele"] = "0" * 64
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="SHA-256"):
        score_udf.load_metadata(str(tmp_path))


def test_udf_module_is_standalone():
    imports = [l for l in (FOLDER / "score_udf.py").read_text().splitlines() if l.startswith(("import ", "from "))]
    allowed = {"hashlib", "json", "os", "functools", "numpy", "pandas", "pyspark"}
    assert {l.split()[1].split(".")[0] for l in imports} <= allowed               # pas de ml/
