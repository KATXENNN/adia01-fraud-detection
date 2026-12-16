"""Vérification autonome du modèle A (format natif XGBoost JSON) sur 50 transactions de val.

  python check_model.py              # depuis ce dossier, ou avec le chemin complet du fichier

Dépendances : xgboost, pandas, numpy, pyarrow (rien du dépôt n'est importé).
Étapes : 1) empreinte SHA-256 du modèle = celle de metadata.json ; 2) score des 50 lignes de
sample_50.parquet avec les features dans l'ordre de metadata.json ; 3) comparaison avec expected_score
et expected_level. Réussite = empreinte identique, écart maximal <= 1e-5 et 0 changement de niveau.
Code de sortie : 0 si OK, 1 si ECHEC.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-5


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def level(scores, suspect: float, critical: float):
    """Même règle que le Job 3 : CRITICAL si score >= critical, SUSPECT si score >= suspect, sinon OK."""
    s = np.asarray(scores, dtype=float)
    return np.where(s >= critical, "CRITICAL", np.where(s >= suspect, "SUSPECT", "OK"))


def check(folder: Path = HERE):
    """Renvoie un dict avec toutes les mesures et ok = True / False."""
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    model_path = folder / meta["fichier_modele"]
    hash_ok = sha256_file(model_path) == meta["sha256_modele"]

    booster = xgb.Booster()
    booster.load_model(str(model_path))
    sample = pd.read_parquet(folder / "sample_50.parquet")
    X = sample[meta["features"]].to_numpy(dtype=np.float32)
    scores = booster.predict(xgb.DMatrix(X, feature_names=meta["features"]))

    max_diff = float(np.abs(scores.astype(float) - sample["expected_score"].to_numpy()).max())
    changes = int((level(scores, meta["seuils"]["SUSPECT"], meta["seuils"]["CRITICAL"])
                   != sample["expected_level"].to_numpy()).sum())
    trees_ok = booster.num_boosted_rounds() == meta["nombre_arbres"]
    return {"xgboost_version": xgb.__version__, "empreinte_ok": hash_ok, "arbres": booster.num_boosted_rounds(),
            "arbres_ok": trees_ok, "lignes": len(sample), "ecart_max": max_diff,
            "changements_de_niveau": changes,
            "ok": hash_ok and trees_ok and max_diff <= TOLERANCE and changes == 0}


def main():
    r = check()
    print(f"xgboost {r['xgboost_version']}")
    print(f"empreinte SHA-256 : {'identique' if r['empreinte_ok'] else 'DIFFÉRENTE'}")
    print(f"arbres : {r['arbres']} ({'attendu' if r['arbres_ok'] else 'NON attendu'})")
    print(f"lignes comparées : {r['lignes']}")
    print(f"écart maximal des scores : {r['ecart_max']:.3e} (tolérance {TOLERANCE:.0e})")
    print(f"changements de niveau : {r['changements_de_niveau']}")
    print("OK" if r["ok"] else "ECHEC")
    sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
