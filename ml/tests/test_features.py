"""Tests des features de fenêtre (ml/src/features.py). Petits jeux construits à la main."""
import math
import random

from pyspark.sql import functions as F

from ml.baseline.features import NO_BALANCE_COLS
from ml.src.features import (FULL, NO_BALANCE, NO_BALANCE_NO_FLAG, NO_BALANCE_WINDOWS,
                             WINDOW_COLS, add_all_features, add_window_features)
from streaming.features import FEATURE_COLS

T0 = 1_768_000_000            # instant de départ (secondes depuis 1970)


def tx_df(spark, rows):
    """rows = [(id, secondes depuis T0, montant, émetteur, destinataire)] -> DataFrame au format Silver.
    Les dates sont créées depuis des secondes (pas de datetime Python : pas de fuseau local)."""
    data = [(i, T0 + s, float(a), o, d) for i, s, a, o, d in rows]
    df = spark.createDataFrame(data, "transaction_id string, sec long, amount double, "
                                     "account_orig string, account_dest string")
    return (df.withColumn("event_ts", F.timestamp_seconds("sec")).drop("sec")
              .withColumn("type", F.lit("TRANSFER")).withColumn("step", F.lit(1))
              .withColumn("is_flagged_fraud", F.lit(0))
              .withColumn("oldbalance_orig", F.lit(0.0)).withColumn("newbalance_orig", F.lit(0.0))
              .withColumn("oldbalance_dest", F.lit(0.0)).withColumn("newbalance_dest", F.lit(0.0)))


def by_id(df):
    return {r["transaction_id"]: r.asDict() for r in df.collect()}


def windows_only(spark, rows):
    df = tx_df(spark, rows)
    return by_id(add_window_features(df, df.limit(0)))


def test_hand_computed_1h_and_24h_limits(spark):
    # un destinataire R, émetteurs tous différents
    rows = [("A", 0, 100, "o1", "R"), ("B", 3599, 200, "o2", "R"), ("C", 3600, 300, "o3", "R"),
            ("D", 3601, 400, "o4", "R"), ("E", 86400, 50, "o5", "R"), ("F", 86401, 10, "o6", "R")]
    f = windows_only(spark, rows)
    assert f["A"]["dest_count_1h"] == 0 and f["A"]["dest_sum_24h"] == 0
    # B : fenêtre 1 h [-1, 3598] -> A
    assert (f["B"]["dest_count_1h"], f["B"]["dest_sum_1h"], f["B"]["dest_avg_1h"]) == (1, 100, 100)
    # C : [0, 3599] -> A (pile à 3600 s, inclus) et B
    assert (f["C"]["dest_count_1h"], f["C"]["dest_sum_1h"], f["C"]["dest_avg_1h"]) == (2, 300, 150)
    # D : [1, 3600] -> B et C ; A (3601 s avant) est exclu
    assert (f["D"]["dest_count_1h"], f["D"]["dest_sum_1h"], f["D"]["dest_avg_1h"]) == (2, 500, 250)
    assert (f["D"]["dest_count_24h"], f["D"]["dest_sum_24h"], f["D"]["dest_avg_24h"]) == (3, 600, 200)
    assert f["D"]["dest_amount_ratio_24h"] == 2.0
    # E : 24 h [0, 86399] -> A (pile à 86400 s, inclus), B, C, D ; rien dans la dernière heure
    assert (f["E"]["dest_count_24h"], f["E"]["dest_sum_24h"], f["E"]["dest_avg_24h"]) == (4, 1000, 250)
    assert f["E"]["dest_count_1h"] == 0 and f["E"]["dest_amount_ratio_24h"] == 0.2
    # F : 24 h [1, 86400] -> B, C, D, E ; A (86401 s avant) est exclu ; 1 h -> E
    assert (f["F"]["dest_count_24h"], f["F"]["dest_sum_24h"]) == (4, 950)
    assert f["F"]["dest_avg_24h"] == 237.5
    assert (f["F"]["dest_count_1h"], f["F"]["dest_sum_1h"]) == (1, 50)
    # émetteurs tous différents -> aucune fenêtre émetteur
    assert all(f[i]["orig_count_24h"] == 0 and f[i]["orig_avg_24h"] == 0 for i in f)


def test_sender_windows(spark):
    rows = [("A", 0, 100, "S", "d1"), ("B", 10, 300, "S", "d2"), ("C", 3610, 50, "S", "d3")]
    f = windows_only(spark, rows)
    assert (f["B"]["orig_count_1h"], f["B"]["orig_avg_1h"]) == (1, 100)
    assert (f["C"]["orig_count_1h"], f["C"]["orig_avg_1h"]) == (1, 300)     # A est à 3610 s : exclu
    assert (f["C"]["orig_count_24h"], f["C"]["orig_avg_24h"]) == (2, 200)


def test_same_second_not_history(spark):
    rows = [("A", 100, 10, "o1", "R"), ("B", 100, 20, "o2", "R"), ("C", 100, 30, "S", "d1"),
            ("D", 100, 40, "S", "d2")]
    f = windows_only(spark, rows)
    for i in f:
        assert all(f[i][c] == 0 for c in WINDOW_COLS), i


def test_no_history_all_zero_and_no_label_needed(spark):
    df = tx_df(spark, [("A", 0, 100, "o1", "R")])
    assert "is_fraud" not in df.columns
    out = add_all_features(df, df.limit(0)).first().asDict()
    assert all(out[c] == 0.0 for c in WINDOW_COLS)
    assert all(c in out for c in FULL)


def test_future_change_does_not_change_past(spark):
    rows = [(f"T{i}", i * 600, 100 + i, f"o{i % 3}", f"d{i % 2}") for i in range(20)]
    cutoff = 10 * 600
    before = windows_only(spark, rows)
    changed = [(i, s + 777 if s >= cutoff else s, a * 10 if s >= cutoff else a, o, d)
               for i, s, a, o, d in rows]
    after = windows_only(spark, changed)
    past = [i for i, s, *_ in rows if s < cutoff]
    assert len(past) == 10
    for i in past:
        assert before[i] == after[i]


def test_retry_counted_once(spark):
    hist = tx_df(spark, [("A", 0, 100, "o1", "R"), ("X", 60, 500, "o2", "R")])
    new = tx_df(spark, [("X", 60, 500, "o2", "R")])
    out = add_window_features(new, hist).collect()
    assert len(out) == 1
    assert out[0]["dest_count_1h"] == 1 and out[0]["dest_sum_1h"] == 100   # A seulement, X pas compté 2 fois


def _random_rows(n=400, seed=7):
    rnd = random.Random(seed)
    rows = []
    for k in range(n):
        s = rnd.randint(0, 3 * 86400)
        if k % 25 == 0 and rows:                 # quelques transactions dans la même seconde
            s = rows[-1][1]
        rows.append((f"T{k:04d}", s, round(rnd.uniform(1, 5e6), 2),
                     f"o{rnd.randint(0, 30)}", f"d{rnd.randint(0, 15)}"))
    return sorted(rows, key=lambda r: (r[1], r[0]))


def test_micro_batches_equal_full_run(spark):
    rows = _random_rows()
    full = windows_only(spark, rows)

    # coupures : dont une AU MILIEU d'une seconde (deux transactions de la même seconde séparées)
    same_sec = next(k for k in range(1, len(rows)) if rows[k][1] == rows[k - 1][1])
    cuts = sorted({0, 100, same_sec, 300, len(rows)})
    assert rows[same_sec][1] == rows[same_sec - 1][1]
    batched = {}
    for a, b in zip(cuts, cuts[1:]):
        new = tx_df(spark, rows[a:b])
        hist = tx_df(spark, rows[:a]) if a else new.limit(0)
        batched.update(by_id(add_window_features(new, hist)))

    assert batched.keys() == full.keys()
    for i in full:
        for c in WINDOW_COLS:
            assert math.isclose(batched[i][c], full[i][c], rel_tol=1e-9, abs_tol=0.0), (i, c)
    assert sum(full[i]["dest_count_24h"] > 0 for i in full) > 100   # le test exerce bien les fenêtres


def test_feature_lists():
    assert NO_BALANCE == NO_BALANCE_COLS                      # même ordre que la baseline de Hamza
    assert NO_BALANCE_NO_FLAG == [c for c in NO_BALANCE_COLS if c != "is_flagged_fraud"]
    assert NO_BALANCE_WINDOWS == NO_BALANCE_NO_FLAG + WINDOW_COLS
    assert FULL == FEATURE_COLS and len(FULL) == 16
    assert len(WINDOW_COLS) == 11 and len(set(NO_BALANCE_WINDOWS)) == len(NO_BALANCE_WINDOWS)
