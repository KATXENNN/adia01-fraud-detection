"""Tests du choix des seuils et du coût métier (ml/src/thresholds.py), petits exemples faits à la main."""
import numpy as np
import pytest

from ml.src import thresholds as th

# 10 transactions : scores, fraude, montant
S = np.array([0.95, 0.90, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20])
Y = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0])
A = np.array([1000, 500, 10, 200, 10, 10, 300, 10, 10, 10], dtype=float)
TOTAL = float(A[Y == 1].sum())                          # 2000


def test_threshold_table_ties_and_counts():
    t = th.threshold_table(Y, S, A)
    assert np.isinf(t.loc[0, "seuil"]) and t.loc[0, "alertes"] == 0    # ligne « aucune alerte »
    row = t[t["seuil"] == 0.90].iloc[0]                  # les deux 0,90 sont alertés ensemble
    assert (row["alertes"], row["fraudes_detectees"], row["montant_detecte"]) == (3, 2, 1500)
    assert row["precision"] == pytest.approx(2 / 3) and row["rappel"] == pytest.approx(0.5)
    assert len(t) == 1 + len(np.unique(S))


def test_metrics_at_matches_table_and_cost():
    m = th.metrics_at(Y, S, A, 0.80, days=2.0, review_costs=(100,))
    assert (m["alertes"], m["vrais_positifs"], m["faux_positifs"], m["fraudes_manquees"]) == (4, 3, 1, 1)
    assert m["alertes_par_jour"] == 2.0
    assert m["montant_detecte"] == 1700 and m["montant_manque"] == 300
    assert m["cout_C100"] == 300 + 100 * 4               # fraudes manquées + C x alertes


def test_pick_recall_at_precision_with_min_alerts():
    t = th.threshold_table(Y, S, A)
    # précision >= 0,75 : seuil 0,80 (3/4, rappel 0,75) ; 0,95 a précision 1 mais rappel plus faible
    assert th.pick_recall_at_precision(t, 0.75, min_alerts=1) == 0.80
    assert th.pick_recall_at_precision(t, 0.75, min_alerts=5) is None     # trop peu d'alertes
    assert th.pick_recall_at_precision(t, 0.99, min_alerts=1) == 0.95


def test_pick_best_f1_and_workload():
    t = th.threshold_table(Y, S, A)
    assert th.pick_best_f1(t) == 0.80                    # F1 = 0,75 (le plus haut)
    assert th.pick_within_workload(t, 3) == 0.90         # au plus 3 alertes
    assert th.pick_within_workload(t, 2) == 0.95         # 0,90 donnerait 3 alertes (égalité)


def test_min_cost_and_baselines():
    t = th.threshold_table(Y, S, A)
    assert th.pick_min_cost(t, TOTAL, 1.0) == 0.50        # alerte peu chère : on attrape tout
    assert np.isinf(th.pick_min_cost(t, TOTAL, 10_000.0))  # alerte trop chère : aucune alerte
    types = np.array(["TRANSFER", "CASH_OUT", "PAYMENT", "TRANSFER", "PAYMENT",
                      "CASH_IN", "CASH_OUT", "PAYMENT", "DEBIT", "PAYMENT"])
    b = th.baseline_costs(Y, A, types, 100.0)
    assert b["aucune_alerte"] == TOTAL
    assert b["alertes_tous_TRANSFER_CASH_OUT"] == 4
    assert b["alerte_tous_TRANSFER_CASH_OUT"] == 100 * 4 + 0    # toutes les fraudes sont dans ces types


def test_round_threshold_respects_rule():
    assert th.round_threshold(0.12344, lambda t: True) == (0.123, "arrondi")
    # l'arrondi normal (0,123) casse la règle « seuil >= 0,1234 » -> arrondi au-dessus
    assert th.round_threshold(0.12344, lambda t: t >= 0.1234) == (0.124, "arrondi au-dessus")


def test_bootstrap_precision_recall_contains_point():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.05).astype(int)
    s = y * 0.5 + rng.random(20000) * 0.6
    ci = th.bootstrap_precision_recall(y, s, 0.55, n_boot=100)
    m = th.metrics_at(y, s, np.ones(len(y)), 0.55, days=1.0)
    assert ci["precision_ic95"][0] <= m["precision"] <= ci["precision_ic95"][1]
    assert ci["rappel_ic95"][0] <= m["rappel"] <= ci["rappel_ic95"][1]
