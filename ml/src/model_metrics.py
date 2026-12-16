"""Évaluation différée du modèle : Gold (scored_transactions) + vérité terrain -> gold/model_metrics.

  python -m ml.src.model_metrics --window-hours 1     # fenêtres de 1 h (défaut)
  python -m ml.src.model_metrics --window-hours 24    # fenêtres de 24 h, dans la même table
  options : --scored, --metrics, --ground-truth, --injected, --label-delay-hours (défaut 24), --as-of

Règles :
- Le label ne quitte jamais ce calcul : on LIT Gold, la vérité terrain et la liste des fraudes injectées, et
  on n'écrit QUE des agrégats (ni transaction_id, ni is_fraud) dans model_metrics. Silver, Gold et les alertes
  ne sont jamais modifiés.
- Labels en retard : un label n'est connu que si event_ts + délai <= date de référence. Temps SIMULÉ :
  la date de référence est par défaut le plus grand event_ts de Gold (jamais now()).
- Niveau : celui écrit par le Job 3 dans Gold (alert_level), jamais recalculé : on mesure ce que le système a fait.
  Ligne SUSPECT = alerte si niveau >= SUSPECT (CRITICAL compris) ; ligne CRITICAL = niveau CRITICAL.
  Les deux lignes sont toujours écrites, même avec 0 alerte.
- origine : flux (label = vérité terrain), injectee (ID dans injected_fraud_ids.txt : fraude connue),
  inconnue (ni l'un ni l'autre : jamais de label). fallback-rules reste séparé (est_fallback = vrai).
- Un transaction_id présent plusieurs fois dans Gold est compté une fois (scored_at le plus récent).
- MERGE sur (fenetre_debut, duree_fenetre_h, model_version, origine, niveau) : relancer ne crée pas de doublon ;
  les lignes absentes du nouveau calcul sont supprimées, POUR LA MÊME DURÉE DE FENÊTRE SEULEMENT.
"""
import argparse
import json
import os
from pathlib import Path

from delta.tables import DeltaTable
from pyspark.sql import Window
from pyspark.sql import functions as F

from ml.src.data import GROUND_TRUTH_PATH, _full_path, get_spark, load_labels

SCORED_PATH = os.getenv("GOLD_SCORED_PATH", "data/delta/gold/scored_transactions")
METRICS_PATH = os.getenv("MODEL_METRICS_PATH", "data/delta/gold/model_metrics")
INJECTED_IDS_PATH = os.getenv("INJECTED_IDS_PATH", "data/processed/injected_fraud_ids.txt")
FALLBACK_VERSION = "fallback-rules"
KEY = ["fenetre_debut", "duree_fenetre_h", "model_version", "origine", "niveau"]
THRESHOLD_LEVELS = [("SUSPECT", 1), ("CRITICAL", 2)]          # alerte si rang du niveau >= rang minimal


def level_rank():
    """Rang du niveau écrit par le Job 3 : OK = 0, SUSPECT = 1, CRITICAL = 2."""
    return F.when(F.col("alert_level") == "CRITICAL", 2).when(F.col("alert_level") == "SUSPECT", 1).otherwise(0)


def read_injected_ids(spark, path: str):
    """IDs des fraudes injectées par le producer (un par ligne). Fichier absent -> aucun ID."""
    p = Path(path)
    ids = [line.strip() for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    return spark.createDataFrame([(i,) for i in ids], "transaction_id string")


def dedupe_gold(scored):
    """Une ligne par transaction_id (scored_at le plus récent). Renvoie (DataFrame, nombre de doublons)."""
    w = Window.partitionBy("transaction_id").orderBy(F.col("scored_at").desc(), F.col("model_version"))
    out = scored.withColumn("_rang", F.row_number().over(w)).where("_rang = 1").drop("_rang").cache()
    return out, scored.count() - out.count()


def as_of_seconds(gold, as_of=None) -> int:
    """Date de référence en secondes epoch (calculée dans Spark, en UTC) : --as-of ou le plus grand event_ts."""
    if as_of is None:
        return int(gold.agg(F.max(F.unix_timestamp("event_ts"))).first()[0])
    return int(gold.sparkSession.range(1).select(F.unix_timestamp(F.to_timestamp(F.lit(as_of)))).first()[0])


def label_transactions(gold, labels, injected, as_of_sec: int, delay_hours: float):
    """Ajoute origine, label_connu (label disponible à la date de référence) et label (0 / 1, ou null)."""
    df = (gold.join(labels.select("transaction_id", "is_fraud"), "transaction_id", "left")
              .join(injected.withColumn("_injectee", F.lit(True)), "transaction_id", "left"))
    df = df.withColumn("origine", F.when(F.col("_injectee"), "injectee")
                                   .when(F.col("is_fraud").isNotNull(), "flux").otherwise("inconnue"))
    arrived = F.unix_timestamp("event_ts") + F.lit(int(delay_hours * 3600)) <= F.lit(as_of_sec)
    df = df.withColumn("label_connu", (F.col("origine") != "inconnue") & arrived)
    label = F.when(F.col("origine") == "injectee", 1).otherwise(F.col("is_fraud"))
    return df.withColumn("label", F.when(F.col("label_connu"), label)).drop("is_fraud", "_injectee")


def compute_metrics(labelled, window_hours: int, as_of_sec: int, delay_hours: float):
    """Agrégats par fenêtre, model_version, origine et niveau (SUSPECT et CRITICAL toujours présents)."""
    levels = labelled.sparkSession.createDataFrame(THRESHOLD_LEVELS, "niveau string, rang_min int")
    d = (labelled.withColumn("fenetre", F.window("event_ts", f"{window_hours} hours"))
                 .withColumn("alerte", level_rank())
                 .crossJoin(F.broadcast(levels))
                 .withColumn("alerte", F.col("alerte") >= F.col("rang_min")))

    def n(cond):
        return F.sum(F.when(cond, 1).otherwise(0))

    known, fraud, alert = F.col("label_connu"), F.col("label") == 1, F.col("alerte")
    m = (d.groupBy(F.col("fenetre.start").alias("fenetre_debut"), F.col("fenetre.end").alias("fenetre_fin"),
                   "model_version", "origine", "niveau")
          .agg(F.count("*").alias("transactions"),
               n(known).alias("transactions_etiquetees"),
               n(~known & (F.col("origine") != "inconnue")).alias("en_attente_label"),
               n(F.col("origine") == "inconnue").alias("sans_verite_terrain"),
               n(known & fraud).alias("fraudes_etiquetees"),
               n(alert).alias("alertes"),
               n(alert & known).alias("alertes_etiquetees"),
               n(alert & known & fraud).alias("vrais_positifs"),
               n(alert & known & ~fraud).alias("faux_positifs"),
               n(~alert & known & fraud).alias("faux_negatifs")))
    vp, fp, fn = F.col("vrais_positifs"), F.col("faux_positifs"), F.col("faux_negatifs")
    return (m.withColumn("precision", F.when(vp + fp > 0, vp / (vp + fp)))        # null si aucune alerte étiquetée
             .withColumn("rappel", F.when(vp + fn > 0, vp / (vp + fn)))           # null si aucune fraude étiquetée
             .withColumn("duree_fenetre_h", F.lit(int(window_hours)))
             .withColumn("est_fallback", F.col("model_version") == FALLBACK_VERSION)
             .withColumn("date_reference", F.timestamp_seconds(F.lit(as_of_sec)))
             .withColumn("delai_label_h", F.lit(float(delay_hours)))
             .withColumn("calcule_le", F.current_timestamp()))


def write_metrics(spark, metrics, path: str, window_hours: int):
    """MERGE sur KEY : met à jour, insère, et supprime les lignes de la MÊME durée absentes du nouveau calcul."""
    full = _full_path(path)
    if not DeltaTable.isDeltaTable(spark, full):
        metrics.write.format("delta").save(full)
        return
    condition = " AND ".join(f"t.{k} = s.{k}" for k in KEY)
    (DeltaTable.forPath(spark, full).alias("t")
     .merge(metrics.alias("s"), condition)
     .whenMatchedUpdateAll()
     .whenNotMatchedInsertAll()
     .whenNotMatchedBySourceDelete(condition=f"t.duree_fenetre_h = {int(window_hours)}")
     .execute())


def run(spark, scored_path=SCORED_PATH, metrics_path=METRICS_PATH, ground_truth_path=GROUND_TRUTH_PATH,
        injected_path=INJECTED_IDS_PATH, window_hours: int = 1, delay_hours: float = 24, as_of=None):
    """Calcul complet pour une durée de fenêtre. Renvoie un résumé (dict)."""
    raw = spark.read.format("delta").load(_full_path(scored_path))
    gold, n_duplicates = dedupe_gold(raw)
    summary = {"lignes_gold": raw.count(), "doublons_ignores": n_duplicates, "duree_fenetre_h": int(window_hours),
               "delai_label_h": float(delay_hours)}
    if gold.count() == 0:
        return {**summary, "lignes_ecrites": 0, "note": "Gold vide : rien à calculer"}
    as_of_sec = as_of_seconds(gold, as_of)
    labelled = label_transactions(gold, spark.read.format("delta").load(_full_path(ground_truth_path)),
                                  read_injected_ids(spark, injected_path), as_of_sec, delay_hours)
    metrics = compute_metrics(labelled, window_hours, as_of_sec, delay_hours).cache()
    write_metrics(spark, metrics, metrics_path, window_hours)
    reference = spark.range(1).select(F.date_format(F.timestamp_seconds(F.lit(as_of_sec)),
                                                     "yyyy-MM-dd HH:mm:ss")).first()[0]
    return {**summary, "date_reference_utc": reference, "lignes_ecrites": metrics.count()}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scored", default=SCORED_PATH)
    p.add_argument("--metrics", default=METRICS_PATH)
    p.add_argument("--ground-truth", default=GROUND_TRUTH_PATH)
    p.add_argument("--injected", default=INJECTED_IDS_PATH)
    p.add_argument("--window-hours", type=int, default=1)
    p.add_argument("--label-delay-hours", type=float, default=24)
    p.add_argument("--as-of", default=None, help="date de référence UTC 'AAAA-MM-JJ HH:MM:SS' (défaut : max event_ts)")
    a = p.parse_args(argv)
    spark = get_spark("model_metrics")
    summary = run(spark, a.scored, a.metrics, a.ground_truth, a.injected, a.window_hours, a.label_delay_hours, a.as_of)
    spark.stop()
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
