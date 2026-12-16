"""Gold SIMULÉ à partir de val (jamais test) pour tester model_metrics sans Docker.

  python -m ml.src.simulate_gold

Écrit sous data/delta/simulation/ (hors git) :
- gold/scored_transactions, au format du Job 3 et SANS label :
    * 6 premières heures simulées : fallback par règles, calculé par la fonction score() du Job 3 lui-même
      (streaming/job3_silver_to_gold.py est importé et lu, jamais modifié), donc avec ses seuils ACTUELS
      0,5 / 0,85 ;
    * ensuite : modèle A par ml/handoff/zakariya/score_udf.py, niveaux 0.645 / 0.939, comme le Job 3 modifié
      selon le README de Zakariya ;
    * 20 fraudes de val recopiées avec un ID INJ... (comme producer/replay.py --inject-fraud-every) ;
    * 10 lignes en double (même transaction_id, scored_at plus tard) pour tester le dédoublonnage.
- injected_fraud_ids.txt : les 20 IDs INJ (le fichier du producer, data/processed, n'est pas touché).
Puis model_metrics pour des fenêtres de 1 h et de 24 h, deux fois chacune ; résumé et table 24 h dans
ml/reports/model_metrics_simulation.json.
"""
import json
import sys
from pathlib import Path

from pyspark.sql import functions as F

from ml.src import model_metrics as mm
from ml.src.check_score_udf import HANDOFF_DIR, import_score_udf
from ml.src.data import _full_path, get_spark, load_labels, load_transactions
from ml.src.run_thresholds import clean

SIM_DIR = Path("data/delta/simulation")
SCORED = SIM_DIR / "gold" / "scored_transactions"
METRICS = SIM_DIR / "gold" / "model_metrics"
INJECTED_FILE = SIM_DIR / "injected_fraud_ids.txt"
REPORT = Path("ml/reports/model_metrics_simulation.json")
GOLD_COLS = ["transaction_id", "event_ts", "event_date", "type", "amount", "account_orig", "account_dest",
             "fraud_score", "alert_level", "model_version", "scored_at"]       # colonnes écrites par le Job 3
FALLBACK_HOURS = 6
N_INJECTED = 20
N_DUPLICATES = 10
SEED = 42
DURATIONS = [1, 24]


def import_job3():
    """Importe le Job 3 tel quel (lecture seule), avec streaming/ dans sys.path comme dans le conteneur."""
    sys.path.insert(0, str(Path("streaming").resolve()))
    sys.dont_write_bytecode = True
    import job3_silver_to_gold as job3
    sys.dont_write_bytecode = False
    return job3


def score_model_like_patched_job3(silver, job3, score_udf, meta):
    """Ce que fait le Job 3 après les modifications proposées dans le README : add_features, pandas UDF,
    niveaux avec les seuils du modèle A, model_version lue dans metadata.json."""
    s, c = meta["seuils"]["SUSPECT"], meta["seuils"]["CRITICAL"]
    scored = score_udf.add_score(job3.add_features(silver), str(HANDOFF_DIR))
    return (scored.withColumn("alert_level", F.when(F.col("fraud_score") >= c, "CRITICAL")
                                              .when(F.col("fraud_score") >= s, "SUSPECT").otherwise("OK"))
                  .withColumn("model_version", F.lit(meta["model_version"]))
                  .withColumn("scored_at", F.current_timestamp())
                  .select(*GOLD_COLS))


def build_simulated_gold(spark):
    job3, score_udf = import_job3(), import_score_udf(spark)
    meta = score_udf.load_metadata(str(HANDOFF_DIR))
    silver = load_transactions(spark).where(F.col("split") == "val").drop("split")    # pas de label
    start = silver.agg(F.min(F.unix_timestamp("event_ts"))).first()[0]
    early = F.unix_timestamp("event_ts") < start + FALLBACK_HOURS * 3600

    # fraudes injectées : le label sert seulement à CHOISIR des fraudes, comme le producer (fraud_pool)
    fraud_ids = (silver.join(load_labels(spark), "transaction_id").where("is_fraud = 1")
                       .select("transaction_id").toPandas()["transaction_id"])
    chosen = fraud_ids.sort_values().sample(n=N_INJECTED, random_state=SEED).tolist()
    mapping = spark.createDataFrame([(old, f"INJ{i:07d}") for i, old in enumerate(chosen)], "transaction_id string, new_id string")
    injected = (silver.join(mapping, "transaction_id").drop("transaction_id")
                      .withColumnRenamed("new_id", "transaction_id").select(*silver.columns))
    INJECTED_FILE.parent.mkdir(parents=True, exist_ok=True)
    INJECTED_FILE.write_text("\n".join(f"INJ{i:07d}" for i in range(N_INJECTED)))

    fallback = job3.score(silver.where(early), None, mm.FALLBACK_VERSION).select(*GOLD_COLS)
    model = score_model_like_patched_job3(silver.where(~early).unionByName(injected), job3, score_udf, meta)
    duplicates = (model.where(~F.col("transaction_id").startswith("INJ")).orderBy("transaction_id").limit(N_DUPLICATES)
                       .withColumn("scored_at", F.col("scored_at") + F.expr("INTERVAL 1 SECOND")))
    gold = fallback.unionByName(model).unionByName(duplicates)
    gold.write.format("delta").mode("overwrite").partitionBy("event_date").save(_full_path(str(SCORED)))
    g = spark.read.format("delta").load(_full_path(str(SCORED)))
    return {"lignes_gold": g.count(), "transactions_distinctes": g.select("transaction_id").distinct().count(),
            "lignes_fallback": g.where(F.col("model_version") == mm.FALLBACK_VERSION).count(),
            "lignes_injectees": g.where(F.col("transaction_id").startswith("INJ")).count(),
            "doublons_ajoutes": N_DUPLICATES, "model_version": meta["model_version"],
            "niveaux": {r["alert_level"]: r["count"] for r in g.groupBy("alert_level").count().collect()}}


def table_for(spark, hours: int):
    """Table model_metrics pour une durée, dates converties en texte dans Spark (UTC), triée."""
    t = (spark.read.format("delta").load(_full_path(str(METRICS))).where(F.col("duree_fenetre_h") == hours)
              .withColumn("fenetre_debut", F.date_format("fenetre_debut", "yyyy-MM-dd HH:mm"))
              .withColumn("fenetre_fin", F.date_format("fenetre_fin", "yyyy-MM-dd HH:mm"))
              .withColumn("date_reference", F.date_format("date_reference", "yyyy-MM-dd HH:mm:ss"))
              .drop("calcule_le"))
    return t.toPandas().sort_values(["fenetre_debut", "model_version", "origine", "niveau"]).reset_index(drop=True)


def main():
    spark = get_spark("simulate_gold")
    result = {"gold": build_simulated_gold(spark), "executions": {}}
    for hours in DURATIONS:
        runs = []
        for _ in range(2):                                    # deux fois : pas de doublon attendu
            summary = mm.run(spark, str(SCORED), str(METRICS), injected_path=str(INJECTED_FILE), window_hours=hours)
            t = table_for(spark, hours)
            runs.append({**summary, "lignes_table": len(t), "cles_en_double": int(t.duplicated(mm.KEY).sum())})
        result["executions"][f"{hours}h"] = runs
    result["lignes_par_duree"] = {f"{h}h": len(table_for(spark, h)) for h in DURATIONS}
    result["table_24h"] = table_for(spark, 24).to_dict(orient="records")
    spark.stop()
    REPORT.write_text(json.dumps(clean(result), indent=1, ensure_ascii=False))
    print(json.dumps(clean({k: v for k, v in result.items() if k != "table_24h"}), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
