"""Évaluation sur val : AUC-PR (globale et par type), intervalles bootstrap, comparaison appariée.

val ne compte que 561 fraudes : une différence d'AUC-PR n'est crédible que si son intervalle
bootstrap ne contient pas 0.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

FRAUD_TYPES = ["TRANSFER", "CASH_OUT"]


def auc_pr_by_type(df, score_col: str, types=FRAUD_TYPES):
    """AUC-PR d'un score, calculée séparément pour chaque type (TRANSFER, CASH_OUT)."""
    out = {}
    for t in types:
        d = df[df["type"] == t]
        out[t] = float(average_precision_score(d["is_fraud"], d[score_col]))
    return out


def bootstrap(y, scores: dict, n_boot: int, seed: int = 42):
    """Rééchantillonne val (avec remise) n_boot fois et recalcule l'AUC-PR de CHAQUE modèle sur les
    MÊMES tirages (indispensable pour comparer deux modèles de façon appariée).
    scores = {nom: tableau de scores}. Renvoie {nom: tableau de n_boot AUC-PR}."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    out = {name: np.empty(n_boot) for name in scores}
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for name, s in scores.items():
            out[name][b] = average_precision_score(y[idx], np.asarray(s)[idx])
    return out


def interval(values, level: float = 0.95):
    """Intervalle percentile (ex. 2,5 % - 97,5 %)."""
    a = (1 - level) / 2
    return float(np.quantile(values, a)), float(np.quantile(values, 1 - a))


def paired_difference(boot_a, boot_b, level: float = 0.95):
    """Différence appariée a - b sur les mêmes tirages : moyenne, intervalle, part des tirages où a > b."""
    diff = np.asarray(boot_a) - np.asarray(boot_b)
    low, high = interval(diff, level)
    return {"diff_moyenne": float(diff.mean()), "ic_bas": low, "ic_haut": high,
            "part_a_meilleur": float((diff > 0).mean())}


def pr_curve(y, scores):
    """Points de la courbe précision-rappel."""
    precision, recall, _ = precision_recall_curve(y, scores)
    return precision, recall


def comparison_table(results):
    """Tableau de comparaison (results.json de run_training) : un modèle par ligne."""
    t = pd.DataFrame(results["table"]).set_index("modele")
    cols = ["type_modele", "jeu", "tune_auc_pr", "val_auc_pr", "ic95_bas", "ic95_haut",
            "val_TRANSFER", "val_CASH_OUT", "best_iteration", "spw"]
    return t[[c for c in cols if c in t.columns]]


def tuned_table(results):
    """Modèles réglés : meilleurs paramètres, scale_pos_weight, meilleure itération, tune vs val,
    paramètres au bord de leur plage."""
    rows = []
    for r in results["table"]:
        if "params" not in r:
            continue
        p = dict(r["params"])
        rows.append({"modele": r["modele"], "spw": f"{r['spw']} ({p.pop('scale_pos_weight'):.1f})",
                     "best_iteration": r["best_iteration"], "tune_auc_pr": round(r["tune_auc_pr"], 4),
                     "val_auc_pr": round(r["val_auc_pr"], 4),
                     "ecart_val_moins_tune": round(r["val_auc_pr"] - r["tune_auc_pr"], 4),
                     "params": {k: round(v, 4) if isinstance(v, float) else v for k, v in p.items()},
                     "au_bord": r["bords"]})
    return pd.DataFrame(rows).set_index("modele")


def score_summary(scores, y=None):
    """Forme des scores : min, médiane, 99e et 99,9e centiles, max, nombre de valeurs distinctes,
    et nombre de transactions qui atteignent 0,5 et 0,85 (seuils actuels du Job 3).
    Si y (is_fraud) est fourni : nombre de vraies fraudes parmi elles."""
    s = np.asarray(scores, dtype=float)
    out = {"min": float(s.min()), "mediane": float(np.median(s)),
           "p99": float(np.quantile(s, 0.99)), "p99_9": float(np.quantile(s, 0.999)),
           "max": float(s.max()), "valeurs_distinctes": int(len(np.unique(s))),
           "n_ge_0_5": int((s >= 0.5).sum()), "n_ge_0_85": int((s >= 0.85).sum())}
    if y is not None:
        y = np.asarray(y)
        out["fraudes_ge_0_5"] = int(y[s >= 0.5].sum())
        out["fraudes_ge_0_85"] = int(y[s >= 0.85].sum())
    return out
