"""Évaluation finale sur test : UNE seule fois, avec les modèles et les seuils gelés par freeze.py.

  python -m ml.src.evaluate_test --final-test
  python -m ml.src.evaluate_test --repetition-val --frozen <gel> --out-dir <dossier hors du dépôt>

Verrou du mode --final-test (refus si une condition n'est pas remplie) :
  - l'option --final-test est obligatoire pour charger test ;
  - le fichier de résultats unique ml/reports/test_results.json ne doit pas exister ;
  - l'arbre git doit être propre, et le gel doit avoir été fait sur un arbre propre ;
  - chaque empreinte SHA-256 des fichiers de modèle doit correspondre au gel.
Ordre : vérifications -> scores bruts écrits hors git (models/youssef/test_scores.parquet) -> calculs
-> PNG -> JSON en dernier. Si un calcul échoue, la relance réutilise les scores : test n'est pas rescoré.

Le mode --repetition-val joue tout le script avec val comme faux test, dans un dossier hors du dépôt.
Ses chiffres ne sont PAS des résultats.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.src import evaluate as ev
from ml.src import freeze as fr
from ml.src import thresholds as th
from ml.src import train as tr
from ml.src.data import get_spark
from ml.src.run_thresholds import clean

REPORTS_DIR = Path("ml/reports")
RESULTS_NAME = "test_results.json"                         # nom UNIQUE du fichier de résultats
SCORES_PATH = Path("models/youssef/test_scores.parquet")   # hors git
N_BOOT = 1000
COLORS = {"A": "#257de0", "B": "#f47230"}
SOURCE_COLORS = {"val": "#257de0", "attendue": "#f47230", "test": "#00b894"}
# Recopié de docs/baseline_results.md (Hamza) : features no_balance, train = échantillon de 1 M lignes,
# seuil = meilleur F1 sur val. La dernière colonne de son tableau (« Recall test @P>=0,9 ») est reprise telle quelle.
HAMZA_TEST = {
    "rf_undersample_no_balance": {"auc_pr_val": 0.337, "auc_pr_test": 0.389, "precision_test": 0.638,
                                  "rappel_test": 0.341, "f1_test": 0.444, "rappel_test_precision_0.9": 0.106},
    "rf_none_no_balance": {"auc_pr_val": 0.278, "auc_pr_test": 0.390, "precision_test": 0.687,
                           "rappel_test": 0.321, "f1_test": 0.437, "rappel_test_precision_0.9": 0.207},
    "rf_class_weight_no_balance": {"auc_pr_val": 0.255, "auc_pr_test": 0.369, "precision_test": 0.727,
                                   "rappel_test": 0.302, "f1_test": 0.427, "rappel_test_precision_0.9": 0.202},
    "rf_smote_no_balance": {"auc_pr_val": 0.212, "auc_pr_test": 0.339, "precision_test": 0.817,
                            "rappel_test": 0.217, "f1_test": 0.343, "rappel_test_precision_0.9": 0.131},
}


# ---------- verrou ----------

def lock_problems(frozen, results_path: Path, final: bool, tree_clean: bool):
    """Liste des raisons de refuser (vide = on peut continuer)."""
    problems = []
    if results_path.exists():
        problems.append(f"{results_path} existe déjà : l'évaluation a déjà été faite")
    if final and not tree_clean:
        problems.append("l'arbre git n'est pas propre (git status --porcelain non vide)")
    if final and not frozen["arbre_propre"]:
        problems.append("le gel n'a pas été fait sur un arbre git propre")
    for name, model in frozen["modeles"].items():
        for path, expected in model["sha256"].items():
            if not Path(path).exists():
                problems.append(f"{name} : fichier gelé absent : {path}")
            elif fr.sha256_file(path) != expected:
                problems.append(f"{name} : empreinte SHA-256 différente du gel : {path}")
    return problems


# ---------- scores ----------

def score_split(frozen, split: str):
    """Charge UN split, le score avec les deux modèles gelés. Seul endroit où test peut être chargé."""
    spark = get_spark("evaluate_test")
    df = tr.load_dataset(spark, splits=(split,), allow_test=(split == "test"))
    spark.stop()
    if set(df["split"].unique()) != {split}:
        raise RuntimeError(f"lignes inattendues : {set(df['split'].unique())}")
    if set(df["source_version"].unique()) != {frozen["donnees"]["source_version"]}:
        raise RuntimeError("version des données différente de celle du gel")
    out = df[["transaction_id", "type", "amount", "is_fraud", "event_sec"]].copy()
    for name, model in frozen["modeles"].items():
        meta, xgb_model = fr.load_candidate(Path(model["dossier"]))
        out[f"score_{name}"] = fr.score(meta, xgb_model, df)
    return out


# ---------- calculs ----------

def expected_precision(recall_val: float, fpr_val: float, fraud_rate: float) -> float:
    """Précision attendue si seul le taux de fraude change (rappel et taux de faux positifs de val gardés) :
    P = taux x rappel / (taux x rappel + (1 - taux) x taux_faux_positifs)."""
    tp = fraud_rate * recall_val
    fp = (1 - fraud_rate) * fpr_val
    return tp / (tp + fp) if tp + fp > 0 else float("nan")


def recall_at_precision(y, scores, min_precision: float = 0.90) -> float:
    """Rappel maximal avec précision >= min_precision, lu sur la courbe PR (même définition que la colonne
    de Hamza ; seuil choisi a posteriori, comparaison seulement)."""
    precision, recall = ev.pr_curve(y, scores)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def compute_results(scores, frozen, n_boot: int = N_BOOT):
    y, amounts = scores["is_fraud"].to_numpy(), scores["amount"].to_numpy()
    days = (scores["event_sec"].max() - scores["event_sec"].min()) / 86400
    rate = float(y.mean())
    names = list(frozen["modeles"])
    model_scores = {n: scores[f"score_{n}"].to_numpy() for n in names}
    boot = ev.bootstrap(y, model_scores, n_boot)          # mêmes tirages pour A et B (comparaison appariée)

    res = {"donnees": {"lignes": len(y), "fraudes": int(y.sum()), "taux_fraude": rate, "jours_simules": days,
                       "montant_fraude": float(amounts[y == 1].sum())},
           "donnees_val": frozen["donnees"], "auc_pr_hasard": rate, "n_bootstrap": n_boot,
           "auc_pr": {}, "par_type": {}, "rappel_a_precision_0.9": {}, "seuils": {}}
    for n in names:
        s = model_scores[n]
        res["auc_pr"][n] = {"test": tr.auc_pr(y, s), "ic95": list(ev.interval(boot[n])),
                            "val": frozen["modeles"][n]["val_auc_pr"]}
        res["par_type"][n] = ev.auc_pr_by_type(scores, f"score_{n}")
        res["rappel_a_precision_0.9"][n] = recall_at_precision(y, s)
        rows = {}
        for label, t in frozen["modeles"][n]["seuils"].items():
            val_m = frozen["modeles"][n]["val"][label]
            rows[label] = {"seuil": t, "val": val_m, "test": fr.metrics(y, s, amounts, t, days),
                           "precision_attendue": expected_precision(val_m["rappel"], val_m["taux_faux_positifs"],
                                                                    rate),
                           "test_ic95": th.bootstrap_precision_recall(y, s, t, n_boot)}
        res["seuils"][n] = rows
    res["difference_A_moins_B"] = ev.paired_difference(boot["A"], boot["B"])
    res["hamza_test"] = HAMZA_TEST
    return res


# ---------- figures ----------

def make_figures(scores, res, out_dir: Path, title_note: str = ""):
    """Deux PNG : courbes PR sur le jeu évalué, et précision / rappel val vs test aux seuils gelés."""
    y = scores["is_fraud"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 5))
    for n, color in COLORS.items():
        precision, recall = ev.pr_curve(y, scores[f"score_{n}"])
        ax.plot(recall, precision, color=color, lw=2, label=f"{n} (AUC-PR {res['auc_pr'][n]['test']:.3f})")
        for label, marker in [("CRITICAL", "s"), ("SUSPECT", "o")]:
            m = res["seuils"][n][label]["test"]
            ax.plot(m["rappel"], m["precision"], marker, color=color, ms=9, mec="white", mew=2)
    h = HAMZA_TEST["rf_undersample_no_balance"]
    ax.plot(h["rappel_test"], h["precision_test"], "D", color="#666666", ms=8, label="Hamza rf_undersample (son seuil)")
    ax.axhline(res["auc_pr_hasard"], color="#666666", lw=1, ls="--", label="hasard (taux de fraude)")
    ax.set_xlabel("rappel"); ax.set_ylabel("précision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title(f"Courbes précision-rappel{title_note}\ncarré = CRITICAL, rond = SUSPECT")
    ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "pr_test.png", dpi=120); plt.close(fig)

    labels, rows = [], []
    for n in res["seuils"]:
        for label, r in res["seuils"][n].items():
            labels.append(f"{n} {label} ({r['seuil']})")
            rows.append(r)
    pos = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    style = {"val": dict(marker="o", ms=11, mfc="none", mew=2), "test": dict(marker="o", ms=6)}
    for i, metric in enumerate(["precision", "rappel"]):
        for source in ["val", "test"]:
            axes[i].plot([r[source][metric] for r in rows], pos, ls="none", color=SOURCE_COLORS[source],
                         label=source, **style[source])
    axes[0].plot([r["precision_attendue"] for r in rows], pos, ls="none", marker="D", ms=6,
                 color=SOURCE_COLORS["attendue"], label="test attendue (val corrigée du taux de fraude)")
    axes[0].set_yticks(pos, labels); axes[0].invert_yaxis()
    axes[0].set_xlabel("précision"); axes[1].set_xlabel("rappel")
    for ax in axes:
        ax.set_xlim(0, 1.02); ax.grid(alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9)
    fig.suptitle(f"Seuils gelés : val et test{title_note}")
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out_dir / "seuils_val_test.png", dpi=120); plt.close(fig)


# ---------- programme ----------

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true", help="évaluation unique sur test")
    parser.add_argument("--repetition-val", action="store_true", help="répétition avec val comme faux test")
    parser.add_argument("--frozen", help="gel à utiliser (répétition seulement)")
    parser.add_argument("--out-dir", help="dossier de sortie hors du dépôt (répétition seulement)")
    args = parser.parse_args(argv)
    if args.final_test == args.repetition_val:
        raise SystemExit("Refus : choisir exactement un mode : --final-test ou --repetition-val.")
    if args.final_test:
        if args.frozen or args.out_dir:
            raise SystemExit("Refus : en mode --final-test, les chemins sont fixes.")
        frozen_path, out_dir, scores_path, split = fr.FROZEN_PATH, REPORTS_DIR, SCORES_PATH, "test"
    else:
        if not (args.frozen and args.out_dir):
            raise SystemExit("Refus : --repetition-val demande --frozen et --out-dir.")
        out_dir = Path(args.out_dir)
        if out_dir.resolve().is_relative_to(Path.cwd().resolve()):
            raise SystemExit("Refus : la répétition doit écrire hors du dépôt.")
        frozen_path, scores_path, split = Path(args.frozen), out_dir / "scores_repetition.parquet", "val"

    if not frozen_path.exists():
        raise SystemExit(f"Refus : gel absent ({frozen_path}) : lancer d'abord python -m ml.src.freeze.")
    frozen = json.loads(frozen_path.read_text())
    results_path = out_dir / RESULTS_NAME
    tree_clean = fr.git_tree_clean() if args.final_test else True
    problems = lock_problems(frozen, results_path, args.final_test, tree_clean)
    if problems:
        raise SystemExit("Refus :\n- " + "\n- ".join(problems))

    if scores_path.exists():
        print("Scores bruts déjà présents : réutilisés (le jeu n'est ni rechargé ni rescoré) :", scores_path)
        scores = pd.read_parquet(scores_path)
    else:
        scores = score_split(frozen, split)
        scores_path.parent.mkdir(parents=True, exist_ok=True)
        scores.to_parquet(scores_path, index=False)        # écrit AVANT tout calcul
        print("Scores bruts écrits :", scores_path, flush=True)

    res = compute_results(scores, frozen)
    res.update({"split_evalue": split, "commit": fr.git_commit(), "gel": str(frozen_path),
                "gel_sha256": fr.sha256_file(frozen_path), "scores_sha256": fr.sha256_file(scores_path)})
    note = ""
    if args.repetition_val:
        res["avertissement"] = "RÉPÉTITION avec val comme faux test : ces chiffres ne sont PAS des résultats."
        note = " — RÉPÉTITION (val), pas un résultat"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_figures(scores, res, out_dir, note)
    results_path.write_text(json.dumps(clean(res), indent=1, ensure_ascii=False, allow_nan=False))  # en dernier
    print("Terminé :", results_path)


if __name__ == "__main__":
    main()
