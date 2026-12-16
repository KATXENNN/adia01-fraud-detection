"""Explications SHAP des modèles gelés A et B (val uniquement : test n'est jamais chargé).

  python -m ml.src.explain      # figures + résultats + 3 exemples JSON dans ml/reports/

ÉCHANTILLON NON REPRÉSENTATIF : toutes les fraudes de val (561) + 5 000 transactions normales tirées au
hasard (graine 42), soit environ 10 % de fraude contre 0,059 % en réalité. Les importances globales donnent
donc plus de poids à ce qui compte pour les fraudes qu'elles n'en auraient sur le flux réel.

Les valeurs SHAP sont en log-odds : valeur de base + somme des SHAP = log-odds du modèle, et
score = sigmoïde(log-odds). SHAP décrit le MODÈLE (comment il calcule son score), pas la cause d'une fraude.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from ml.src import frozen_model as fm
from ml.src import train as tr
from ml.src.data import get_spark
from ml.src.run_thresholds import clean

REPORTS_DIR = Path("ml/reports")
TX_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
TYPE_COLS = [f"type_{t}" for t in TX_TYPES]
N_NORMAL = 5000
SEED = 42
TOP_K = 5
ADDITIVITY_TOL = 1e-4          # log-odds ; le modèle calcule en float32 (précision ~1e-6)


# ---------- échantillon et valeurs SHAP ----------

def sample_val(val, n_normal: int = N_NORMAL, seed: int = SEED):
    """Toutes les fraudes + n_normal transactions normales au hasard. NON représentatif du taux de fraude."""
    frauds = val[val["is_fraud"] == 1]
    normals = val[val["is_fraud"] == 0].sample(n=n_normal, random_state=seed)
    return pd.concat([frauds, normals]).reset_index(drop=True)


def shap_values(booster, df, features):
    """Valeurs SHAP exactes (TreeSHAP) en log-odds. Renvoie (DataFrame des SHAP, valeur de base)."""
    explainer = shap.TreeExplainer(booster)
    values = explainer.shap_values(df[features].astype(np.float32))
    return pd.DataFrame(values, columns=features, index=df.index), float(explainer.expected_value)


def group_types(shap_df):
    """Remplace les colonnes type_* par une seule colonne « type » (somme de leurs SHAP), à la place
    de la première d'entre elles. La somme totale ne change pas."""
    cols = list(shap_df.columns)
    present = [c for c in cols if c in TYPE_COLS]
    out = shap_df.drop(columns=present)
    out.insert(cols.index(present[0]), "type", shap_df[present].sum(axis=1))
    return out


def check_additivity(shap_df, base: float, margin, scores):
    """Vérifie : base + somme des SHAP = log-odds du modèle, et sigmoïde(log-odds) = score."""
    rebuilt = base + shap_df.sum(axis=1).to_numpy()
    gap_logodds = float(np.abs(rebuilt - margin).max())
    gap_score = float(np.abs(1 / (1 + np.exp(-rebuilt)) - scores).max())
    if gap_logodds > ADDITIVITY_TOL:
        raise AssertionError(f"SHAP non additif : écart {gap_logodds}")
    return {"ecart_max_logodds": gap_logodds, "ecart_max_score": gap_score}


def global_importance(grouped):
    """Importance globale = moyenne de |SHAP| par feature (sur l'échantillon), triée."""
    return grouped.abs().mean().sort_values(ascending=False)


# ---------- explication d'une transaction ----------

def explain_transaction(row, booster, features, suspect: float, critical: float, model_version: str,
                        top_k: int = TOP_K):
    """Explication d'UNE transaction (DataFrame d'une ligne avec transaction_id, type et les features).
    Renvoie un dict prêt pour JSON : score, niveau (OK / SUSPECT / CRITICAL) et les top_k features
    triées par |SHAP|, avec leur valeur, leur SHAP (log-odds) et leur sens."""
    shap_df, _ = shap_values(booster, row, features)
    contrib = group_types(shap_df).iloc[0]
    score = float(fm.predict_scores(booster, row, features)[0])
    top = contrib.abs().sort_values(ascending=False).head(top_k).index
    top_features = []
    for f in top:
        value = str(row["type"].iloc[0]) if f == "type" else float(row[f].iloc[0])
        s = float(contrib[f])
        direction = "augmente le risque" if s > 0 else ("diminue le risque" if s < 0 else "sans effet")
        top_features.append({"feature": f, "value": value, "shap_value": s, "direction": direction})
    return {"transaction_id": str(row["transaction_id"].iloc[0]), "score": score,
            "level": str(fm.level([score], suspect, critical)[0]), "model_version": model_version,
            "top_features": top_features}


def pick_examples(val, levels, seed: int = SEED):
    """Une transaction tirée au hasard (graine fixe) dans chaque cas : fraude détectée, fausse alerte,
    fraude manquée. Renvoie {cas: transaction_id}."""
    alert = levels != "OK"
    cases = {"fraude_detectee": (val["is_fraud"] == 1) & alert,
             "fausse_alerte": (val["is_fraud"] == 0) & alert,
             "fraude_manquee": (val["is_fraud"] == 1) & ~alert}
    return {name: val.loc[mask, "transaction_id"].sample(n=1, random_state=seed).iloc[0]
            for name, mask in cases.items()}


# ---------- figures ----------

def display_values(df, grouped_cols):
    """Valeurs des features pour la couleur du graphique : le type est codé 0..4 (PAYMENT, TRANSFER,
    CASH_OUT, DEBIT, CASH_IN), la couleur de « type » n'est donc qu'un code."""
    out = pd.DataFrame(index=df.index)
    for c in grouped_cols:
        out[c] = df["type"].map({t: i for i, t in enumerate(TX_TYPES)}) if c == "type" else df[c]
    return out


def plot_importance(importance, name: str, path: Path):
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(importance) + 1.5))
    ax.barh(importance.index[::-1], importance.to_numpy()[::-1], color="#257de0")
    ax.set_xlabel("moyenne de |SHAP| (log-odds)")
    ax.set_title(f"Importance globale — modèle {name}\néchantillon val NON représentatif (~10 % de fraude)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_summary(grouped, values, name: str, path: Path):
    shap.summary_plot(grouped.to_numpy(), values.to_numpy(), feature_names=list(grouped.columns),
                      show=False, max_display=len(grouped.columns),
                      plot_size=(9, 0.45 * len(grouped.columns) + 2.5))
    fig = plt.gcf()
    fig.suptitle(f"SHAP — modèle {name} (couleur de « type » = code du type)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_amount_by_type(grouped, sample, path: Path):
    """SHAP du montant selon le montant, une couleur par type (modèle A)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
    for t, color in zip(TX_TYPES, colors):
        m = sample["type"] == t
        ax.scatter(sample.loc[m, "amount"], grouped.loc[m, "amount"], s=8, alpha=0.6, color=color, label=t)
    ax.set_xscale("symlog", linthresh=1000)
    ax.axhline(0, color="#666666", lw=1)
    ax.set_xlabel("montant"); ax.set_ylabel("SHAP du montant (log-odds)")
    ax.set_title("Modèle A : effet du montant selon le type (échantillon val non représentatif)")
    ax.legend(markerscale=2); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ---------- programme ----------

def explain_model(name, entry, val, out_dir: Path):
    """SHAP sur l'échantillon pour un modèle : additivité, importance, figures. Renvoie le résumé."""
    booster = fm.load_selected_booster(entry)
    features = entry["features"]
    sample = sample_val(val)
    shap_df, base = shap_values(booster, sample, features)
    margin = fm.predict_margin(booster, sample, features)
    scores = fm.predict_scores(booster, sample, features)
    additivity = check_additivity(shap_df, base, margin, scores)
    grouped = group_types(shap_df)
    additivity["ecart_max_apres_regroupement"] = float(np.abs(grouped.sum(axis=1) - shap_df.sum(axis=1)).max())
    importance = global_importance(grouped)
    plot_importance(importance, name, out_dir / f"shap_importance_{name}.png")
    plot_summary(grouped, display_values(sample, grouped.columns), name, out_dir / f"shap_resume_{name}.png")
    if name == "A":
        plot_amount_by_type(grouped, sample, out_dir / "shap_montant_par_type_A.png")
    type_effect = grouped.groupby(sample["type"])["type"].mean()
    return {"valeur_base_logodds": base, "additivite": additivity, "importance": importance.to_dict(),
            "shap_moyen_de_type_par_type": type_effect.to_dict(),
            "echantillon": {"lignes": len(sample), "fraudes": int(sample["is_fraud"].sum()),
                            "part_fraude": float(sample["is_fraud"].mean())}}


def main():
    frozen = fm.load_frozen()
    spark = get_spark("explain")
    val = tr.load_dataset(spark, splits=("val",))            # val seulement
    spark.stop()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {"note": __doc__, "graine": SEED, "normales_tirees": N_NORMAL, "modeles": {}}
    for name, entry in frozen["modeles"].items():
        # contrôle : le modèle limité aux arbres retenus redonne l'AUC-PR val du gel
        booster = fm.load_selected_booster(entry)
        auc = tr.auc_pr(val["is_fraud"], fm.predict_scores(booster, val, entry["features"]))
        if abs(auc - entry["val_auc_pr"]) > 1e-12:
            raise AssertionError(f"{name} : AUC-PR val {auc} différente du gel {entry['val_auc_pr']}")
        results["modeles"][name] = explain_model(name, entry, val, REPORTS_DIR)
        print(f"{name} : SHAP terminé", flush=True)

    entry = frozen["modeles"]["A"]
    booster = fm.load_selected_booster(entry)
    t = fm.thresholds(entry)
    levels = fm.level(fm.predict_scores(booster, val, entry["features"]), t["SUSPECT"], t["CRITICAL"])
    examples = {}
    for case, tx_id in pick_examples(val, levels).items():
        row = val[val["transaction_id"] == tx_id]
        examples[case] = {"is_fraud": int(row["is_fraud"].iloc[0]),
                          **explain_transaction(row, booster, entry["features"], t["SUSPECT"], t["CRITICAL"],
                                                fm.MODEL_VERSION_A)}
    (REPORTS_DIR / "shap_exemples_A.json").write_text(json.dumps(clean(examples), indent=1, ensure_ascii=False))
    (REPORTS_DIR / "shap_resultats.json").write_text(json.dumps(clean(results), indent=1, ensure_ascii=False))
    print("Terminé : ml/reports/shap_resultats.json, ml/reports/shap_exemples_A.json")


if __name__ == "__main__":
    main()
