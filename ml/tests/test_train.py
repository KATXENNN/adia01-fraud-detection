"""Tests de l'entraînement (ml/src/train.py) et de l'évaluation (ml/src/evaluate.py), sans Spark."""
import numpy as np
import pandas as pd
import pytest

from ml.src import evaluate as ev
from ml.src import train as tr


def fake_train(n=4000, seed=0):
    """Petit jeu au format de load_dataset : secondes croissantes avec des égalités, ~5 % de fraude."""
    rng = np.random.default_rng(seed)
    sec = np.sort(rng.integers(0, 200_000, n))
    y = (rng.random(n) < 0.05).astype(int)
    return pd.DataFrame({"transaction_id": [f"TX{i:08d}" for i in range(n)], "event_sec": sec,
                         "split": "train", "type": "TRANSFER", "source_version": 1,
                         "amount": rng.lognormal(10, 1, n) * (1 + 2 * y),
                         "hour_of_day": rng.integers(0, 24, n).astype(float),
                         "dest_count_24h": rng.poisson(1, n) * (1 - y), "is_fraud": y})


COLS = ["amount", "hour_of_day", "dest_count_24h"]


def test_split_fit_tune_in_time_order():
    df = fake_train().sample(frac=1, random_state=1)            # mélangé : la fonction doit trier
    fit, tune, cut = tr.split_fit_tune(df)
    assert fit["event_sec"].max() < cut <= tune["event_sec"].min()
    assert not set(fit["event_sec"]) & set(tune["event_sec"])      # aucune seconde partagée
    assert len(fit) + len(tune) == len(df)
    assert 0.80 < len(fit) / len(df) <= 0.85


def test_test_split_is_blocked():
    with pytest.raises(ValueError, match="test"):
        tr.check_no_test(["train", "test"])
    with pytest.raises(ValueError, match="test"):
        tr.load_dataset(spark=None, splits=["val", "test"])      # refusé avant toute lecture


def test_matrix_has_no_label_or_id():
    X, y = tr.to_matrix(fake_train(), COLS)
    assert list(X.columns) == COLS
    assert len(y) == len(X)
    for bad in ["is_fraud", "transaction_id", "split", "type", "event_sec"]:
        with pytest.raises(ValueError):
            tr.to_matrix(fake_train(), COLS + [bad])


def test_spw_options():
    y = np.array([1] * 10 + [0] * 990)
    spw = tr.spw_options(y)
    assert spw == {"1": 1.0, "sqrt": pytest.approx(np.sqrt(99)), "ratio": pytest.approx(99.0)}


@pytest.mark.parametrize("kind", ["xgb", "lgb"])
def test_same_seed_same_result(kind):
    fit, tune, _ = tr.split_fit_tune(fake_train())
    Xf, yf = tr.to_matrix(fit, COLS)
    Xt, yt = tr.to_matrix(tune, COLS)
    trainer = tr.train_xgb if kind == "xgb" else tr.train_lgb
    params = {"subsample": 0.8, "colsample_bytree": 0.8}
    if kind == "lgb":
        params["subsample_freq"] = 1
    m1, n1 = trainer(Xf, yf, Xt, yt, params)
    m2, n2 = trainer(Xf, yf, Xt, yt, params)
    assert n1 == n2
    assert np.array_equal(tr.predict(kind, m1, Xt, n1), tr.predict(kind, m2, Xt, n2))


@pytest.mark.parametrize("kind", ["xgb", "lgb"])
def test_early_stopping_uses_best_iteration(kind):
    fit, tune, _ = tr.split_fit_tune(fake_train())
    Xf, yf = tr.to_matrix(fit, COLS)
    Xt, yt = tr.to_matrix(tune, COLS)
    trainer = tr.train_xgb if kind == "xgb" else tr.train_lgb
    model, n_trees = trainer(Xf, yf, Xt, yt, {"learning_rate": 0.3})
    # nombre de tours évalués sur tune : l'entraînement a continué EARLY_STOP tours après le meilleur
    history = (model.evals_result()["validation_0"]["aucpr"] if kind == "xgb"
               else model.evals_result_["valid_0"]["average_precision"])
    assert len(history) == n_trees + tr.EARLY_STOP < tr.MAX_TREES
    assert history[n_trees - 1] == max(history)               # n_trees = meilleur tour
    if kind == "lgb":
        assert list(model.evals_result_["valid_0"]) == ["average_precision"]   # pas de logloss
        # LightGBM ne garde que les arbres jusqu'au meilleur tour
        assert model.booster_.current_iteration() == n_trees
    # la prédiction utilise exactement n_trees arbres
    p = tr.predict(kind, model, Xt, n_trees)
    assert np.isclose(tr.auc_pr(yt, p), history[n_trees - 1], atol=0.05)


def test_make_trials_reproducible_and_in_range():
    spw = {"1": 1.0, "sqrt": 10.0, "ratio": 100.0}
    for kind in ["xgb", "lgb"]:
        a, b = tr.make_trials(kind, 20, spw), tr.make_trials(kind, 20, spw)
        assert a == b
        for spw_name, p in a:
            assert p["scale_pos_weight"] == spw[spw_name]
            assert 0.02 <= p["learning_rate"] <= 0.3 and 0.6 <= p["subsample"] <= 1.0


def test_edge_flags():
    assert tr.edge_flags("xgb", {"max_depth": 10, "learning_rate": 0.1, "min_child_weight": 5,
                                 "subsample": 0.8, "colsample_bytree": 0.75, "reg_lambda": 1.0}) \
        == ["max_depth=10 (bord de [3, 10])"]


def test_bootstrap_and_paired_difference():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    good = y + rng.normal(0, 0.5, 5000)
    bad = y + rng.normal(0, 3.0, 5000)
    boot = ev.bootstrap(y, {"good": good, "bad": bad}, n_boot=50)
    low, high = ev.interval(boot["good"])
    assert low <= tr.auc_pr(y, good) <= high
    d = ev.paired_difference(boot["good"], boot["bad"])
    assert d["ic_bas"] > 0 and d["part_a_meilleur"] == 1.0


def test_trials_v2_fixed_spw_and_ranges():
    a = tr.make_trials("xgb_v2", 30, {"1": 1.0})
    assert a == tr.make_trials("xgb_v2", 30, {"1": 1.0}) and len(a) == 30
    for spw_name, p in a:
        assert spw_name == "1" and p["scale_pos_weight"] == 1.0
        assert 2 <= p["max_depth"] <= 6 and 0.01 <= p["learning_rate"] <= 0.1
        assert 1 <= p["min_child_weight"] <= 500 and 0.1 <= p["reg_lambda"] <= 50
        assert 0.6 <= p["subsample"] <= 1 and 0.6 <= p["colsample_bytree"] <= 1


def test_train_xgb_respects_tree_options():
    fit, tune, _ = tr.split_fit_tune(fake_train())
    Xf, yf = tr.to_matrix(fit, COLS)
    Xt, yt = tr.to_matrix(tune, COLS)
    model, n_trees = tr.train_xgb(Xf, yf, Xt, yt, {"learning_rate": 0.3}, max_trees=30, early_stop=5)
    rounds = len(model.evals_result()["validation_0"]["aucpr"])
    assert rounds <= 30 and (rounds == 30 or rounds == n_trees + 5)


def test_select_candidate_rule():
    recs = [{"name": "a", "tune_auc_pr": 0.40, "best_iteration": 2},      # meilleur mais 2 arbres
            {"name": "b", "tune_auc_pr": 0.395, "best_iteration": 120},   # dans la tolérance
            {"name": "c", "tune_auc_pr": 0.392, "best_iteration": 300},   # dans la tolérance, moins bon
            {"name": "d", "tune_auc_pr": 0.38, "best_iteration": 800}]    # hors tolérance
    chosen, ok = tr.select_candidate(recs, tol=0.01, min_trees=50)
    assert chosen["name"] == "b" and [r["name"] for r in ok] == ["b", "c"]
    chosen, ok = tr.select_candidate(recs[:1] + recs[3:], tol=0.01, min_trees=50)
    assert chosen is None and ok == []


def test_score_summary():
    s = ev.score_summary(np.array([0.1, 0.1, 0.5, 0.9]))
    assert s["valeurs_distinctes"] == 3 and s["n_ge_0_5"] == 2 and s["n_ge_0_85"] == 1
    assert s["min"] == 0.1 and s["max"] == 0.9 and s["mediane"] == 0.3


def test_score_summary_counts_frauds():
    s = ev.score_summary(np.array([0.1, 0.6, 0.9, 0.95]), y=np.array([1, 0, 1, 0]))
    assert s["fraudes_ge_0_5"] == 1 and s["fraudes_ge_0_85"] == 1
