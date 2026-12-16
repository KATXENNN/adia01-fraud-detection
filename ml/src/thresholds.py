"""Choix des seuils sur les scores BRUTS (ceux que le Job 3 utilisera). Jamais l'accuracy.

Une alerte = score >= seuil. Coût métier (hypothèses, en unités PaySim) :
  coût = somme des montants des fraudes NON détectées + C x nombre d'alertes
  - une fraude détectée est supposée entièrement récupérée ;
  - chaque alerte coûte C (temps de vérification), qu'elle soit une fraude ou non.
Niveaux du Job 3 : CRITICAL si score >= seuil CRITICAL ; SUSPECT si seuil SUSPECT <= score < seuil CRITICAL.
Les limites de charge comptent TOUTES les alertes (score >= seuil SUSPECT), CRITICAL comprises.
"""
import math

import numpy as np
import pandas as pd

MIN_ALERTS = 50
REVIEW_COSTS = (100, 1000, 10000)


def threshold_table(y, scores, amounts):
    """Une ligne par seuil possible (chaque score distinct, du plus haut au plus bas) + une ligne
    « aucune alerte » (seuil infini). Colonnes : seuil, alertes, fraudes détectées, précision, rappel,
    F1, montant de fraude détecté."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=float)
    a = np.asarray(amounts, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    s, y, fraud_amount = s[order], y[order], (a * y)[order]
    last = np.r_[s[1:] != s[:-1], True]              # dernière ligne de chaque groupe de scores égaux
    alerts = np.arange(1, len(s) + 1)[last]
    tp = np.cumsum(y)[last]
    t = pd.DataFrame({"seuil": s[last], "alertes": alerts, "fraudes_detectees": tp,
                      "montant_detecte": np.cumsum(fraud_amount)[last]})
    t = pd.concat([pd.DataFrame({"seuil": [np.inf], "alertes": [0], "fraudes_detectees": [0],
                                 "montant_detecte": [0.0]}), t], ignore_index=True)
    t["precision"] = t["fraudes_detectees"] / t["alertes"].replace(0, np.nan)
    t["rappel"] = t["fraudes_detectees"] / y.sum()
    t["f1"] = (2 * t["precision"] * t["rappel"] / (t["precision"] + t["rappel"])).fillna(0.0)
    return t


def add_cost(table, total_fraud_amount: float, review_cost: float):
    """Ajoute la colonne de coût pour un coût de vérification C."""
    t = table.copy()
    t["cout"] = (total_fraud_amount - t["montant_detecte"]) + review_cost * t["alertes"]
    return t


def _best(rows, col, highest=True):
    """Meilleure ligne selon `col` ; à égalité, celle qui a le moins d'alertes."""
    if rows.empty:
        return None
    key = rows[col] if highest else -rows[col]
    best = rows[key == key.max()]
    return float(best.sort_values("alertes").iloc[0]["seuil"])


def pick_recall_at_precision(table, min_precision: float, min_alerts: int = MIN_ALERTS):
    """Meilleur rappel avec précision >= min_precision et au moins min_alerts alertes (None sinon)."""
    ok = table[(table["precision"] >= min_precision) & (table["alertes"] >= min_alerts)]
    return _best(ok, "rappel")


def pick_best_f1(table):
    return _best(table, "f1")


def pick_within_workload(table, max_alerts: float):
    """Meilleur rappel sans dépasser max_alerts alertes au total."""
    return _best(table[table["alertes"] <= max_alerts], "rappel")


def pick_min_cost(table, total_fraud_amount: float, review_cost: float):
    """Seuil de coût minimal (peut être « aucune alerte » = seuil infini)."""
    return _best(add_cost(table, total_fraud_amount, review_cost), "cout", highest=False)


def metrics_at(y, scores, amounts, threshold: float, days: float, review_costs=REVIEW_COSTS):
    """Toutes les mesures pour UN seuil (alerte = score >= seuil), avec le coût pour chaque C."""
    y = np.asarray(y, dtype=int)
    a = np.asarray(amounts, dtype=float)
    alert = np.asarray(scores, dtype=float) >= threshold
    tp, fp = int((alert & (y == 1)).sum()), int((alert & (y == 0)).sum())
    fn = int(y.sum()) - tp
    caught = float(a[alert & (y == 1)].sum())
    missed = float(a[y == 1].sum()) - caught
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    out = {"seuil": threshold, "alertes": tp + fp, "alertes_par_jour": (tp + fp) / days,
           "vrais_positifs": tp, "faux_positifs": fp, "fraudes_manquees": fn,
           "precision": precision, "rappel": recall, "f1": f1,
           "montant_detecte": caught, "montant_manque": missed}
    for c in review_costs:
        out[f"cout_C{int(c)}"] = missed + c * (tp + fp)
    return out


def baseline_costs(y, amounts, types, review_cost: float, fraud_types=("TRANSFER", "CASH_OUT")):
    """Coût des deux références : aucune alerte / une alerte sur chaque TRANSFER et CASH_OUT."""
    y = np.asarray(y, dtype=int)
    a = np.asarray(amounts, dtype=float)
    in_types = np.isin(np.asarray(types), fraud_types)
    return {"aucune_alerte": float(a[y == 1].sum()),
            "alerte_tous_TRANSFER_CASH_OUT": float(review_cost * in_types.sum() + a[(y == 1) & ~in_types].sum()),
            "alertes_tous_TRANSFER_CASH_OUT": int(in_types.sum())}


def round_threshold(threshold: float, rule_ok, decimals: int = 3):
    """Arrondi pratique pour le Job 3. Si l'arrondi casse la règle (rule_ok(seuil) faux), on arrondit
    au-dessus (seuil plus haut = moins d'alertes). Renvoie (seuil arrondi, mode)."""
    r = round(threshold, decimals)
    if rule_ok(r):
        return r, "arrondi"
    up = math.ceil(threshold * 10 ** decimals) / 10 ** decimals
    if rule_ok(up):
        return up, "arrondi au-dessus"
    return threshold, "non arrondi (aucun arrondi ne respecte la règle)"


def bootstrap_precision_recall(y, scores, threshold: float, n_boot: int = 1000, seed: int = 42):
    """Intervalles 95 % de la précision et du rappel à seuil FIXÉ (val rééchantillonné)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    alert = (np.asarray(scores, dtype=float) >= threshold).astype(int)
    prec, rec = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb, ab = y[idx], alert[idx]
        tp = (yb & ab).sum()
        prec[b] = tp / ab.sum() if ab.sum() else np.nan
        rec[b] = tp / yb.sum()
    return {"precision_ic95": [float(np.nanquantile(prec, 0.025)), float(np.nanquantile(prec, 0.975))],
            "rappel_ic95": [float(np.quantile(rec, 0.025)), float(np.quantile(rec, 0.975))]}
