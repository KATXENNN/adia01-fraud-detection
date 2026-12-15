"""Contrôles des tables Delta (utilisés par notebooks/02_features.ipynb). Chaque fonction renvoie
un petit DataFrame pandas à afficher.

Règle d'historique (la même que pour les futures features de fenêtre) :
une transaction a de l'historique sur 1 h si le même compte a une transaction STRICTEMENT antérieure
dans [t - 3600 s, t - 1 s]. Deux transactions du même compte dans la même seconde ne comptent pas
l'une pour l'autre.
"""
import pandas as pd
import pyarrow.parquet as pq
from pyspark.sql import Window
from pyspark.sql import functions as F

from ml.src.data import DATA_DIR, SPLITS

TS_TXT = "yyyy-MM-dd HH:mm:ss"


def timestamp_proof(tx, data_dir: str = DATA_DIR):
    """Compare event_ts de Delta à event_time des parquets d'origine (lus avec pyarrow, sans Spark),
    pour TOUTES les lignes, par jointure sur transaction_id. Tout est comparé en entiers (secondes et
    jours depuis 1970) : aucun fuseau horaire n'intervient."""
    delta = (tx.select("transaction_id", "split",
                       F.unix_timestamp("event_ts").alias("delta_sec"),
                       F.datediff("event_date", F.lit("1970-01-01")).alias("delta_day"))
               .toPandas())
    parts = []
    for split in SPLITS:
        t = pq.read_table(f"{data_dir}/{split}.parquet", columns=["transaction_id", "event_time"])
        df = t.to_pandas()
        ns = df["event_time"].astype("int64")
        parts.append(pd.DataFrame({"transaction_id": df["transaction_id"],
                                   "orig_sec": ns // 1_000_000_000,
                                   "orig_day": ns // (86_400 * 1_000_000_000)}))
    orig = pd.concat(parts, ignore_index=True)
    j = delta.merge(orig, on="transaction_id", how="outer", indicator=True)
    both = j[j["_merge"] == "both"]
    summary = pd.DataFrame([{
        "lignes Delta": len(delta), "lignes parquet": len(orig),
        "absentes de Delta": int((j["_merge"] == "right_only").sum()),
        "absentes du parquet": int((j["_merge"] == "left_only").sum()),
        "event_ts différents": int((both["delta_sec"] != both["orig_sec"]).sum()),
        "event_date différentes": int((both["delta_day"] != both["orig_day"]).sum()),
    }])
    minmax = (both.groupby("split")
              .agg(delta_min=("delta_sec", "min"), orig_min=("orig_sec", "min"),
                   delta_max=("delta_sec", "max"), orig_max=("orig_sec", "max"))
              .reindex(SPLITS))
    for c in minmax.columns:
        minmax[c] = pd.to_datetime(minmax[c], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
    return summary, minmax


def sample_rows(tx, ids, data_dir: str = DATA_DIR):
    """Quelques lignes côte à côte : texte du parquet d'origine vs texte de Delta (UTC)."""
    delta = (tx.where(F.col("transaction_id").isin(ids))
               .select("transaction_id", "split",
                       F.date_format("event_ts", TS_TXT).alias("delta_event_ts"),
                       F.col("event_date").cast("string").alias("delta_event_date"))
               .toPandas())
    orig = pd.concat([pq.read_table(f"{data_dir}/{s}.parquet",
                                    columns=["transaction_id", "event_time"]).to_pandas()
                      for s in SPLITS])
    orig = orig[orig["transaction_id"].isin(ids)]
    orig["parquet_event_time"] = orig["event_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return delta.merge(orig[["transaction_id", "parquet_event_time"]], on="transaction_id") \
                .sort_values("transaction_id").reset_index(drop=True)


def step_matches_hour(tx, start: str = "2026-01-01 00:00:00"):
    """step doit être l'heure de event_ts : step = (event_ts - start) // 3600 + 1."""
    hour = F.floor((F.unix_timestamp("event_ts") - F.unix_timestamp(F.lit(start))) / 3600) + 1
    return tx.where(hour != F.col("step")).count()


def split_summary(tx, labels):
    """Par split : lignes, fraudes, taux, première et dernière date."""
    df = (tx.join(labels, "transaction_id")
            .groupBy("split")
            .agg(F.count("*").alias("lignes"), F.sum("is_fraud").alias("fraudes"),
                 F.date_format(F.min("event_ts"), TS_TXT).alias("debut"),
                 F.date_format(F.max("event_ts"), TS_TXT).alias("fin"))
            .toPandas().set_index("split").reindex(SPLITS))
    df["taux_%"] = (100 * df["fraudes"] / df["lignes"]).round(3)
    return df[["lignes", "fraudes", "taux_%", "debut", "fin"]]


def split_overlap(tx):
    """Entre deux splits consécutifs : lignes qui se chevauchent (strictement) et lignes à égalité
    sur la seconde frontière."""
    rows = []
    for a, b in zip(SPLITS, SPLITS[1:]):
        ta, tb = tx.where(F.col("split") == a), tx.where(F.col("split") == b)
        max_a = ta.agg(F.max("event_ts")).first()[0]
        min_b = tb.agg(F.min("event_ts")).first()[0]
        rows.append({
            "frontiere": f"{a} -> {b}",
            "fin de A": ta.agg(F.date_format(F.max("event_ts"), TS_TXT)).first()[0],
            "debut de B": tb.agg(F.date_format(F.min("event_ts"), TS_TXT)).first()[0],
            "lignes de B avant la fin de A": tb.where(F.col("event_ts") < F.lit(max_a)).count(),
            "lignes de A apres le debut de B": ta.where(F.col("event_ts") > F.lit(min_b)).count(),
            "lignes de A sur la seconde frontiere": ta.where(F.col("event_ts") == F.lit(min_b)).count(),
            "lignes de B sur la seconde frontiere": tb.where(F.col("event_ts") == F.lit(max_a)).count(),
        })
    return pd.DataFrame(rows).set_index("frontiere")


def nulls_and_duplicates(tx, labels):
    """Valeurs nulles par colonne, doublons d'identifiant, labels sans transaction (et inversement)."""
    nulls = tx.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in tx.columns]).toPandas()
    n_tx, n_lab = tx.count(), labels.count()
    checks = pd.DataFrame([{
        "transactions": n_tx,
        "transaction_id en double": n_tx - tx.select("transaction_id").distinct().count(),
        "labels": n_lab,
        "labels en double": n_lab - labels.select("transaction_id").distinct().count(),
        "labels sans transaction": labels.join(tx, "transaction_id", "left_anti").count(),
        "transactions sans label": tx.join(labels, "transaction_id", "left_anti").count(),
        "is_fraud nul": labels.where(F.col("is_fraud").isNull()).count(),
    }])
    return nulls.T.rename(columns={0: "nuls"}), checks


def account_activity(tx, account_col: str):
    """Pour une colonne de compte (account_orig ou account_dest) :
    - nombre de comptes, % de comptes vus une seule fois ;
    - % de transactions avec une transaction STRICTEMENT antérieure du même compte dans 1 h et 24 h ;
    - transactions qui partagent le même compte et la même seconde.
    Calculé sur toute la chronologie (train + val + test), puis résumé par split."""
    sec = F.unix_timestamp("event_ts")
    by_time = Window.partitionBy(account_col).orderBy("sec")
    # rangeBetween(-3600, -1) : de t-3600 s à t-1 s ; la seconde t elle-même est exclue.
    # (une fenêtre par plage de valeurs ne dépend pas de l'ordre entre égalités : pas besoin de
    #  transaction_id ici ; il sert seulement à rendre un tri stable si on trie des lignes)
    df = (tx.select(account_col, "split", "transaction_id", sec.alias("sec"))
            .withColumn("prev_1h", F.count("*").over(by_time.rangeBetween(-3600, -1)))
            .withColumn("prev_24h", F.count("*").over(by_time.rangeBetween(-86400, -1)))
            .withColumn("same_sec", F.count("*").over(Window.partitionBy(account_col, "sec")))
            .cache())

    per_account = df.groupBy(account_col).count()
    accounts = per_account.count()
    once = per_account.where("count = 1").count()

    def summarize(d, label):
        r = d.agg(F.count("*").alias("n"),
                  F.avg((F.col("prev_1h") > 0).cast("double")).alias("h1"),
                  F.avg((F.col("prev_24h") > 0).cast("double")).alias("h24"),
                  F.sum((F.col("same_sec") > 1).cast("int")).alias("same")).first()
        return {"perimetre": label, "transactions": r.n,
                "% avec historique 1 h": round(100 * r.h1, 3),
                "% avec historique 24 h": round(100 * r.h24, 3),
                "transactions même compte + même seconde": r.same}

    rows = [summarize(df, "tous")] + [summarize(df.where(F.col("split") == s), s) for s in SPLITS]
    groups = df.where("same_sec > 1").select(account_col, "sec").distinct().count()
    df.unpersist()
    head = pd.DataFrame([{"comptes": accounts, "comptes vus une seule fois": once,
                          "% vus une seule fois": round(100 * once / accounts, 3),
                          "groupes (compte, seconde) avec > 1 transaction": groups}])
    return head, pd.DataFrame(rows).set_index("perimetre")


def fraud_by_type(tx, labels):
    """Fraudes par type de transaction, pour chaque split et au total."""
    df = (tx.join(labels, "transaction_id")
            .groupBy("type").pivot("split", SPLITS).agg(F.sum("is_fraud"))
            .toPandas().set_index("type").fillna(0).astype(int))
    df["total"] = df.sum(axis=1)
    n = tx.groupBy("type").count().toPandas().set_index("type")["count"]
    df["transactions"] = n
    df["taux_%"] = (100 * df["total"] / df["transactions"]).round(3)
    return df.sort_values("total", ascending=False)
