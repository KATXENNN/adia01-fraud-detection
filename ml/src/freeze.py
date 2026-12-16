"""Gel des modèles et des seuils AVANT l'évaluation sur test (val uniquement, test jamais chargé).

  python -m ml.src.freeze                       # écrit ml/reports/frozen_selection.json
  python -m ml.src.freeze --out <fichier>       # répétition dans un dossier temporaire

Ce script :
  1. recharge val et les deux candidats depuis leur dossier models/youssef/candidates/ ;
  2. recalcule les métriques val aux seuils EXACTS choisis ci-dessous et vérifie les règles ;
  3. calcule l'empreinte SHA-256 de chaque fichier de modèle (vérifiée avant le test) ;
  4. note le commit git et si l'arbre de travail était propre.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xgboost as xgb

from ml.src import thresholds as th
from ml.src import train as tr
from ml.src.build_features import FEATURES_PATH
from ml.src.data import get_spark
from ml.src.run_thresholds import clean

MODELS_DIR = Path("models/youssef/candidates")
FROZEN_PATH = Path("ml/reports/frozen_selection.json")
CANDIDATES = {"A": "A2_sans_fenetres", "B": "B_avec_fenetres"}
# Seuils décidés après la phase 1 (sur val). B sert seulement de comparaison.
THRESHOLDS = {
    "A": {"CRITICAL": 0.939, "SUSPECT": 0.645, "equipe_0.5": 0.5, "equipe_0.85": 0.85},
    "B": {"CRITICAL": 0.676, "SUSPECT": 0.184, "equipe_0.5": 0.5, "equipe_0.85": 0.85},
}
CRITICAL_PRECISION = 0.90       # CRITICAL : précision >= 90 % sur val, au moins 50 alertes
SUSPECT_PER_DAY = 250           # SUSPECT : au plus 250 alertes par jour simulé (CRITICAL comprises)
RULES = {
    "CRITICAL": f"rappel maximal avec précision >= {CRITICAL_PRECISION:.0%} sur val et >= {th.MIN_ALERTS} alertes",
    "SUSPECT": f"rappel maximal avec au plus {SUSPECT_PER_DAY} alertes par jour simulé sur val "
               "(alertes CRITICAL comprises)",
    "arrondi": "seuils arrondis à 3 décimales, métriques recalculées aux valeurs arrondies",
    "alerte": "alerte si score brut >= seuil (même règle que le Job 3)",
}


def sha256_file(path) -> str:
    """Empreinte SHA-256 d'un fichier (lu par blocs de 1 Mo)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def git_tree_clean() -> bool:
    """Vrai si `git status --porcelain` ne liste rien (ni modification, ni fichier non suivi)."""
    out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    return out.strip() == ""


def candidate_files(folder: Path):
    """Fichiers d'un candidat dont l'empreinte est gelée : meta.json et le modèle."""
    meta = json.loads((folder / "meta.json").read_text())
    return meta, [folder / "meta.json", folder / f"{meta['name']}.xgb.json"]


def load_candidate(folder: Path):
    """Charge le modèle XGBoost d'un candidat (les deux candidats sont des XGBoost)."""
    meta, files = candidate_files(folder)
    if meta["kind"] != "xgb":
        raise ValueError(f"candidat inattendu (pas XGBoost) : {meta['name']}")
    model = xgb.XGBClassifier()
    model.load_model(files[1])
    return meta, model


def score(meta, model, df):
    """Score brut avec exactement best_iteration arbres."""
    X, _ = tr.to_matrix(df, meta["features"])
    return tr.predict("xgb", model, X, meta["best_iteration"])


def metrics(y, scores, amounts, threshold, days):
    """metrics_at + vrais négatifs + taux de faux positifs (sert à corriger l'effet du taux de fraude)."""
    m = th.metrics_at(y, scores, amounts, threshold, days)
    negatives = int((np.asarray(y) == 0).sum())
    m["vrais_negatifs"] = negatives - m["faux_positifs"]
    m["taux_faux_positifs"] = m["faux_positifs"] / negatives
    return m


def check_rules(m_critical, m_suspect):
    """Liste des règles non respectées (vide = tout va bien)."""
    problems = []
    if not m_critical["precision"] >= CRITICAL_PRECISION:
        problems.append(f"CRITICAL : précision {m_critical['precision']:.4f} < {CRITICAL_PRECISION}")
    if m_critical["alertes"] < th.MIN_ALERTS:
        problems.append(f"CRITICAL : {m_critical['alertes']} alertes < {th.MIN_ALERTS}")
    if m_suspect["alertes_par_jour"] > SUSPECT_PER_DAY:
        problems.append(f"SUSPECT : {m_suspect['alertes_par_jour']:.1f} alertes/jour > {SUSPECT_PER_DAY}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(FROZEN_PATH))
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"Refus : {out} existe déjà (le gel ne s'écrase pas).")
    clean_tree, commit = git_tree_clean(), git_commit()      # mesurés AVANT d'écrire quoi que ce soit

    spark = get_spark("freeze")
    val = tr.load_dataset(spark, splits=("val",))            # val seulement
    spark.stop()
    days = (val["event_sec"].max() - val["event_sec"].min()) / 86400
    y, amounts = val["is_fraud"].to_numpy(), val["amount"].to_numpy()

    frozen = {"cree_le": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "commit": commit, "arbre_propre": clean_tree, "regles": RULES,
              "donnees": {"features_path": FEATURES_PATH,
                          "source_version": int(val["source_version"].iloc[0]),
                          "jours_simules_val": days, "lignes_val": len(val), "fraudes_val": int(y.sum()),
                          "taux_fraude_val": float(y.mean())},
              "modeles": {}}
    for name, folder_name in CANDIDATES.items():
        folder = MODELS_DIR / folder_name
        meta, model = load_candidate(folder)
        _, files = candidate_files(folder)
        s = score(meta, model, val)
        val_metrics = {label: metrics(y, s, amounts, t, days) for label, t in THRESHOLDS[name].items()}
        problems = check_rules(val_metrics["CRITICAL"], val_metrics["SUSPECT"])
        if problems:
            raise SystemExit(f"Refus, règle non respectée pour {name} : {problems}")
        frozen["modeles"][name] = {
            "dossier": str(folder), "essai": meta["name"], "kind": meta["kind"],
            "features": meta["features"], "best_iteration": meta["best_iteration"],
            "sha256": {str(f): sha256_file(f) for f in files},
            "seuils": THRESHOLDS[name], "val_auc_pr": tr.auc_pr(y, s), "val": val_metrics}
        print(f"{name} : règles respectées sur val", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean(frozen), indent=1, ensure_ascii=False, allow_nan=False))
    print("Gel écrit :", out, "| commit", commit[:7], "| arbre propre :", clean_tree)


if __name__ == "__main__":
    main()
