"""Vérifie l'exemple pour le Job 3 (ml/handoff/zakariya/score_udf.py) sur TOUT val (jamais test).

  python -m ml.src.check_score_udf

Chemin identique au Job 3 modifié : colonnes Silver -> streaming/features.py add_features -> pandas UDF.
Comparaison avec les scores du gel : écart maximal et nombre de transactions qui changent de niveau.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ml.src import freeze as fr
from ml.src import frozen_model as fm
from ml.src import train as tr
from ml.src.data import get_spark
from ml.src.run_thresholds import clean

HANDOFF_DIR = Path("ml/handoff/zakariya").resolve()
CHECK_PATH = Path("ml/reports/score_udf_check.json")


def import_score_udf(spark, folder: Path = HANDOFF_DIR):
    """Importe score_udf.py comme le Job 3 le ferait : dossier dans sys.path + addPyFile pour les workers."""
    sys.path.insert(0, str(folder))
    spark.sparkContext.addPyFile(str(folder / "score_udf.py"))
    sys.dont_write_bytecode = True           # pas de __pycache__ dans le dossier de livraison
    import score_udf
    sys.dont_write_bytecode = False
    return score_udf


def main():
    entry = fm.load_frozen()["modeles"]["A"]
    t = fm.thresholds(entry)
    spark = get_spark("check_score_udf")
    su = import_score_udf(spark)
    scored = su.add_score(fm.load_val_silver(spark, entry["features"]), str(HANDOFF_DIR))
    got = scored.select("transaction_id", "fraud_score").toPandas()
    val = tr.load_dataset(spark, splits=("val",))
    spark.stop()

    meta, original = fr.load_candidate(Path(entry["dossier"]))
    expected = pd.DataFrame({"transaction_id": val["transaction_id"], "expected": fr.score(meta, original, val)})
    both = got.merge(expected, on="transaction_id", how="inner", validate="one_to_one")
    changes = fm.level(both["fraud_score"], t["SUSPECT"], t["CRITICAL"]) != fm.level(both["expected"], t["SUSPECT"],
                                                                                     t["CRITICAL"])
    check = {"lignes_val": len(val), "lignes_comparees": len(both), "type_colonne": str(got["fraud_score"].dtype),
             "ecart_max": float(np.abs(both["fraud_score"] - both["expected"]).max()),
             "changements_de_niveau": int(changes.sum())}
    report = json.loads(CHECK_PATH.read_text()) if CHECK_PATH.exists() else {}
    report["xgboost_2_1_4_venv_projet"] = check     # garde le résultat 3.2.0 noté à côté (venv temporaire)
    CHECK_PATH.write_text(json.dumps(clean(report), indent=1, ensure_ascii=False))
    print(json.dumps(clean(check), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
