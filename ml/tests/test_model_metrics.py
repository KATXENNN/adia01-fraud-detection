"""Tests de l'évaluation différée (petites tables Delta temporaires, aucune donnée réelle)."""
import pandas as pd
import pytest

from ml.src import model_metrics as mm

T0 = pd.Timestamp("2026-01-14 00:00:00")
GOLD_COLS = ["transaction_id", "event_ts", "event_date", "type", "amount", "account_orig", "account_dest",
             "fraud_score", "alert_level", "model_version", "scored_at"]


def gold_row(tx, minutes, level, version="xgb-test", scored_offset_s=0):
    ts = T0 + pd.Timedelta(minutes=minutes)
    score = {"OK": 0.1, "SUSPECT": 0.7, "CRITICAL": 0.95}[level]
    return (tx, ts, ts.date(), "TRANSFER", 100.0, "C1", "M1", score, level, version,
            pd.Timestamp("2026-12-16 12:00:00") + pd.Timedelta(seconds=scored_offset_s))


def write_gold(spark, rows, path):
    pdf = pd.DataFrame(rows, columns=GOLD_COLS)
    (spark.createDataFrame(pdf).write.format("delta").mode("overwrite").save(str(path)))


def write_labels(spark, labels: dict, path):
    pdf = pd.DataFrame({"transaction_id": list(labels), "is_fraud": list(labels.values())})
    spark.createDataFrame(pdf).write.format("delta").mode("overwrite").save(str(path))


@pytest.fixture
def paths(tmp_path):
    return {"scored": tmp_path / "gold", "metrics": tmp_path / "metrics", "gt": tmp_path / "gt",
            "inj": tmp_path / "injected_fraud_ids.txt"}


def run(spark, p, window_hours=1, delay=24, as_of=None):
    return mm.run(spark, str(p["scored"]), str(p["metrics"]), str(p["gt"]), str(p["inj"]), window_hours, delay, as_of)


def table(spark, p):
    return spark.read.format("delta").load(str(p["metrics"])).toPandas()


def pick(t, **kw):
    for k, v in kw.items():
        t = t[t[k] == v]
    return t


def test_late_labels_limit(spark, paths):
    # référence = 2026-01-15 00:00:00 ; délai 24 h -> label connu si event_ts <= 2026-01-14 00:00:00
    write_gold(spark, [gold_row("TX1", 0, "CRITICAL"), gold_row("TX2", 1, "CRITICAL")], paths["scored"])
    write_labels(spark, {"TX1": 1, "TX2": 1}, paths["gt"])
    run(spark, paths, window_hours=24, as_of="2026-01-15 00:00:00")
    row = pick(table(spark, paths), niveau="CRITICAL").iloc[0]
    assert row["transactions_etiquetees"] == 1 and row["en_attente_label"] == 1      # TX2 : 1 min trop tard
    assert row["vrais_positifs"] == 1 and row["precision"] == 1.0


def test_both_levels_critical_in_suspect_and_null_precision(spark, paths):
    rows = [gold_row("TX1", 0, "CRITICAL"), gold_row("TX2", 5, "SUSPECT"), gold_row("TX3", 10, "OK"),
            gold_row("TX4", 70, "OK"),                       # fenêtre 01:00-02:00 : aucune alerte
            gold_row("TX5", 24 * 60 + 30, "CRITICAL")]       # fenêtre du lendemain : label pas encore arrivé
    write_gold(spark, rows, paths["scored"])
    write_labels(spark, {"TX1": 1, "TX2": 0, "TX3": 1, "TX4": 0, "TX5": 1}, paths["gt"])
    run(spark, paths, as_of="2026-01-15 01:00:00")
    t = table(spark, paths)
    assert len(t) == 3 * 2                                   # 3 fenêtres x (SUSPECT, CRITICAL)
    first = t[t["fenetre_debut"] == T0]
    s, c = pick(first, niveau="SUSPECT").iloc[0], pick(first, niveau="CRITICAL").iloc[0]
    assert (s["alertes"], s["vrais_positifs"], s["faux_positifs"], s["faux_negatifs"]) == (2, 1, 1, 1)
    assert (c["alertes"], c["vrais_positifs"], c["faux_positifs"], c["faux_negatifs"]) == (1, 1, 0, 1)
    empty = t[t["fenetre_debut"] == T0 + pd.Timedelta(hours=1)]
    assert set(empty["niveau"]) == {"SUSPECT", "CRITICAL"}
    assert (empty["alertes"] == 0).all() and empty["precision"].isna().all()           # vide, pas 0
    waiting = t[t["fenetre_debut"] == T0 + pd.Timedelta(hours=24)]
    assert (waiting["en_attente_label"] == 1).all() and waiting["precision"].isna().all() and waiting["rappel"].isna().all()


def test_rerun_no_duplicates_and_update(spark, paths):
    write_gold(spark, [gold_row("TX1", 0, "CRITICAL"), gold_row("TX2", 24 * 60, "SUSPECT")], paths["scored"])
    write_labels(spark, {"TX1": 1, "TX2": 0}, paths["gt"])
    run(spark, paths)
    first = table(spark, paths)
    run(spark, paths)
    second = table(spark, paths)
    assert len(second) == len(first) and not second.duplicated(mm.KEY).any()
    run(spark, paths, as_of="2026-01-16 00:00:00")           # plus tard : le label de TX2 est arrivé
    later = table(spark, paths)
    assert len(later) == len(first)
    assert pick(later, niveau="SUSPECT", fenetre_debut=T0 + pd.Timedelta(hours=24)).iloc[0]["en_attente_label"] == 0


def test_injected_and_outdated_rows_same_duration_only(spark, paths):
    write_gold(spark, [gold_row("TX1", 0, "OK"), gold_row("INJ0000000", 0, "CRITICAL")], paths["scored"])
    write_labels(spark, {"TX1": 0}, paths["gt"])
    run(spark, paths, window_hours=24, as_of="2026-01-20 00:00:00")    # fichier absent : INJ -> inconnue
    run(spark, paths, window_hours=1, as_of="2026-01-20 00:00:00")
    t = table(spark, paths)
    assert set(pick(t, duree_fenetre_h=1)["origine"]) == {"flux", "inconnue"}
    day_before = pick(t, duree_fenetre_h=24).sort_values(mm.KEY).reset_index(drop=True)
    unknown = pick(t, duree_fenetre_h=1, origine="inconnue", niveau="CRITICAL").iloc[0]
    assert unknown["sans_verite_terrain"] == 1 and unknown["en_attente_label"] == 0 and pd.isna(unknown["precision"])

    paths["inj"].write_text("INJ0000000\n")                  # le producer a écrit le fichier
    run(spark, paths, window_hours=1, as_of="2026-01-20 00:00:00")
    t = table(spark, paths)
    one_hour = pick(t, duree_fenetre_h=1)
    assert set(one_hour["origine"]) == {"flux", "injectee"}  # l'ancienne ligne « inconnue » a disparu
    inj = pick(one_hour, origine="injectee", niveau="CRITICAL").iloc[0]
    assert inj["vrais_positifs"] == 1 and inj["precision"] == 1.0
    day_after = pick(t, duree_fenetre_h=24).sort_values(mm.KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(day_after, day_before)     # les lignes 24 h ne sont pas touchées


def test_gold_duplicates_counted_once_and_fallback_separate(spark, paths):
    rows = [gold_row("TX1", 0, "OK", scored_offset_s=0), gold_row("TX1", 0, "CRITICAL", scored_offset_s=5),
            gold_row("TX2", 1, "SUSPECT", version=mm.FALLBACK_VERSION)]
    write_gold(spark, rows, paths["scored"])
    write_labels(spark, {"TX1": 1, "TX2": 1}, paths["gt"])
    summary = run(spark, paths, as_of="2026-01-20 00:00:00")
    assert summary["doublons_ignores"] == 1
    t = table(spark, paths)
    model = pick(t, model_version="xgb-test", niveau="CRITICAL").iloc[0]
    assert model["transactions"] == 1 and model["vrais_positifs"] == 1                 # la ligne la plus récente
    assert not model["est_fallback"] and pick(t, model_version=mm.FALLBACK_VERSION)["est_fallback"].all()


def test_no_label_leaves_the_computation(spark, paths):
    from delta.tables import DeltaTable
    write_gold(spark, [gold_row("TX1", 0, "CRITICAL")], paths["scored"])
    write_labels(spark, {"TX1": 1}, paths["gt"])
    gold = DeltaTable.forPath(spark, str(paths["scored"]))
    version_before, cols_before = gold.history().first()["version"], spark.read.format("delta").load(str(paths["scored"])).columns
    run(spark, paths)
    assert gold.history().first()["version"] == version_before                          # Gold non modifié
    assert spark.read.format("delta").load(str(paths["scored"])).columns == cols_before
    assert "is_fraud" not in cols_before
    cols = set(table(spark, paths).columns)
    assert not cols & {"is_fraud", "label", "label_connu", "transaction_id"}             # agrégats seulement
