"""Features partagées entraînement / streaming (même code = pas de décalage train/serving).

Entrée : un DataFrame Spark avec les colonnes du contrat (type, step, amount, soldes, is_flagged_fraud).
Sortie : le même DataFrame + les colonnes de FEATURE_COLS.
Les features sont sans état (calculées ligne par ligne) : pas de fenêtre glissante ici.
"""
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

TX_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
NUMERIC = ["amount", "oldbalance_orig", "newbalance_orig", "oldbalance_dest", "newbalance_dest"]

FEATURE_COLS = (
    NUMERIC
    + ["error_balance_orig", "error_balance_dest", "hour_of_day", "is_flagged_fraud",
       "orig_emptied", "dest_was_empty"]
    + [f"type_{t}" for t in TX_TYPES]
)


def add_features(df: DataFrame) -> DataFrame:
    c = F.col
    out = df
    for n in NUMERIC:
        out = out.withColumn(n, F.coalesce(c(n).cast("double"), F.lit(0.0)))
    out = (out
           .withColumn("is_flagged_fraud", F.coalesce(c("is_flagged_fraud").cast("double"), F.lit(0.0)))
           # incohérences de solde : très discriminantes sur PaySim
           .withColumn("error_balance_orig", c("newbalance_orig") + c("amount") - c("oldbalance_orig"))
           .withColumn("error_balance_dest", c("oldbalance_dest") + c("amount") - c("newbalance_dest"))
           # step = heure simulée (1..743)
           .withColumn("hour_of_day", (F.coalesce(c("step").cast("double"), F.lit(1.0)) - 1) % 24)
           # compte source vidé d'un coup (schéma typique de fraude)
           .withColumn("orig_emptied",
                       F.when((c("newbalance_orig") == 0) & (c("oldbalance_orig") > 0), 1.0).otherwise(0.0))
           .withColumn("dest_was_empty",
                       F.when((c("oldbalance_dest") == 0) & (c("newbalance_dest") == 0), 1.0).otherwise(0.0)))
    for t in TX_TYPES:                      # one-hot manuel : identique en entraînement et en streaming
        out = out.withColumn(f"type_{t}", F.when(c("type") == t, 1.0).otherwise(0.0))
    return out
