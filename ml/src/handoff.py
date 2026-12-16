"""Livraison du modèle A à Zakariya au format natif XGBoost JSON (format principal du Job 3).

  python -m ml.src.handoff

Écrit dans ml/handoff/zakariya/ : le modèle (188 arbres retenus seulement), metadata.json et
sample_50.parquet (50 lignes de VAL, jamais de test, sans is_fraud). check_model.py et README.md
sont des fichiers écrits à la main dans le même dossier.
Vérifie aussi, sur TOUT val, que le modèle exporté redonne exactement les scores du gel.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from ml.src import freeze as fr
from ml.src import frozen_model as fm
from ml.src import train as tr
from ml.src.data import get_spark
from ml.src.run_thresholds import clean

HANDOFF_DIR = Path("ml/handoff/zakariya")
MODEL_NAME = f"{fm.MODEL_VERSION_A}.json"
CHECK_PATH = Path("ml/reports/handoff_native_check.json")
TX_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
N_SAMPLE = 50
N_NEAR = 4             # lignes juste sous et juste au-dessus de chaque seuil
N_PER_TYPE = 3         # lignes au hasard par type de transaction
N_PER_LEVEL = 4        # lignes au hasard par niveau
SEED = 42


def export_native(booster, path: Path):
    """Enregistre le Booster (déjà limité aux arbres retenus) au format natif JSON, relit le fichier et
    vérifie le nombre d'arbres."""
    booster.save_model(str(path))
    reloaded = xgb.Booster()
    reloaded.load_model(str(path))
    if reloaded.num_boosted_rounds() != booster.num_boosted_rounds():
        raise AssertionError("nombre d'arbres différent après relecture")
    return reloaded


def select_sample(df, suspect: float, critical: float, n: int = N_SAMPLE, seed: int = SEED):
    """Choisit n lignes : les plus proches de chaque seuil (dessous et dessus), quelques lignes de chaque
    type et de chaque niveau, puis complète au hasard. Ordre fixe, graine fixe."""
    picked = []
    for t in (suspect, critical):
        picked += list(df[df["expected_score"] < t].nlargest(N_NEAR, "expected_score").index)
        picked += list(df[df["expected_score"] >= t].nsmallest(N_NEAR, "expected_score").index)
    for t in TX_TYPES:
        picked += list(df[df["type"] == t].sample(n=N_PER_TYPE, random_state=seed).index)
    for lv in fm.LEVELS:
        picked += list(df[df["expected_level"] == lv].sample(n=N_PER_LEVEL, random_state=seed).index)
    picked = list(dict.fromkeys(picked))                 # sans doublon, ordre conservé
    rest = df.drop(index=picked).sample(n=max(0, n - len(picked)), random_state=seed).index
    return df.loc[picked[:n] + list(rest)].reset_index(drop=True)


def main():
    entry = fm.load_frozen()["modeles"]["A"]
    features, t = entry["features"], fm.thresholds(entry)
    HANDOFF_DIR.mkdir(parents=True, exist_ok=True)
    model_path = HANDOFF_DIR / MODEL_NAME
    native = export_native(fm.load_selected_booster(entry), model_path)

    spark = get_spark("handoff")
    val = tr.load_dataset(spark, splits=("val",))                       # chemin du gel (val seulement)
    silver = fm.load_val_silver(spark, features).toPandas()             # chemin du Job 3 (add_features)
    spark.stop()

    # 1. scores du gel (fichier d'origine, 238 arbres, iteration_range) vs modèle natif exporté, sur tout val
    meta, original = fr.load_candidate(Path(entry["dossier"]))
    frozen_scores = fr.score(meta, original, val)
    native_scores = fm.predict_scores(native, val, features)
    # 2. même modèle natif, mais sur les features recalculées par add_features (comme le Job 3)
    silver = silver.merge(pd.DataFrame({"transaction_id": val["transaction_id"], "expected_score": frozen_scores}),
                          on="transaction_id", how="inner", validate="one_to_one")
    silver_scores = fm.predict_scores(native, silver, features)
    silver["expected_score"] = silver["expected_score"].astype(np.float64)
    silver["expected_level"] = fm.level(silver["expected_score"], t["SUSPECT"], t["CRITICAL"])
    check = {"lignes_val": len(val), "lignes_silver_jointes": len(silver), "arbres": native.num_boosted_rounds(),
             "ecart_max_natif_vs_gel": float(np.abs(native_scores - frozen_scores).max()),
             "ecart_max_add_features_vs_gel": float(np.abs(silver_scores - silver["expected_score"]).max()),
             "changements_de_niveau": int((fm.level(silver_scores, t["SUSPECT"], t["CRITICAL"])
                                           != silver["expected_level"]).sum()),
             "xgboost_version": xgb.__version__}

    sample = select_sample(silver, t["SUSPECT"], t["CRITICAL"])
    cols = fm.SILVER_COLS + [c for c in features if c not in fm.SILVER_COLS] + ["expected_score", "expected_level"]
    sample = sample[cols]
    if set(sample["expected_level"]) != set(fm.LEVELS) or set(sample["type"]) != set(TX_TYPES):
        raise AssertionError("l'échantillon ne couvre pas tous les niveaux et tous les types")
    sample.to_parquet(HANDOFF_DIR / "sample_50.parquet", index=False)

    original_path = fm.model_file(entry)
    metadata = {
        "model_version": fm.MODEL_VERSION_A, "fichier_modele": MODEL_NAME, "format": "XGBoost natif JSON",
        "features": features, "nombre_arbres": native.num_boosted_rounds(),
        "seuils": {"SUSPECT": t["SUSPECT"], "CRITICAL": t["CRITICAL"]},
        "regle_niveau": "CRITICAL si score >= 0.939, SUSPECT si score >= 0.645, sinon OK",
        "score": "probabilité de fraude = Booster.predict(DMatrix(features dans cet ordre, float32))",
        "features_calculees_par": "streaming/features.py add_features (amount = colonne Silver amount)",
        "xgboost_version_export": xgb.__version__,
        "sha256_modele": fr.sha256_file(model_path),
        "modele_gele_origine": {"fichier": original_path, "sha256": fr.sha256_file(original_path),
                                "arbres_dans_le_fichier": original.get_booster().num_boosted_rounds(),
                                "arbres_retenus": entry["best_iteration"]},
        "echantillon": {"fichier": "sample_50.parquet", "source": "val (jamais test), sans is_fraud",
                        "lignes": len(sample), "tolerance_score": 1e-5},
    }
    (HANDOFF_DIR / "metadata.json").write_text(json.dumps(clean(metadata), indent=1, ensure_ascii=False))
    CHECK_PATH.write_text(json.dumps(clean(check), indent=1, ensure_ascii=False))
    print(json.dumps(clean(check), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
