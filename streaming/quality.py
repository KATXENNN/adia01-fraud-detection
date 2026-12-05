"""Règles de qualité du Job 2 (Bronze -> Silver).

split_valid_rejected(df) renvoie (valides, rejetées) ; les rejetées ont une colonne reject_reason.
Les règles de schéma de base (JSON, types, champs obligatoires) sont déjà faites par le Job 1.
Ici : règles métier. Les montants à 0 sont CONSERVÉS (ils peuvent être des fraudes).
"""
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

TX_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
ID_REGEX = r"^(TX|INJ)[0-9]+$"          # TX00000001 ou INJ0000001 (contrat de Hamza)
BALANCES = ["oldbalance_orig", "newbalance_orig", "oldbalance_dest", "newbalance_dest"]


def _reason():
    c = F.col
    negative_balance = F.lit(False)
    for b in BALANCES:
        negative_balance = negative_balance | (c(b) < 0) | c(b).isNull()
    return (F.when(~c("transaction_id").rlike(ID_REGEX), F.lit("id_format_invalide"))
             .when(c("event_ts").isNull(), F.lit("event_time_invalide"))
             .when(~c("type").isin(TX_TYPES), F.lit("type_inconnu"))
             .when(c("amount").isNull() | F.isnan(c("amount")) | (c("amount") < 0),
                   F.lit("montant_invalide"))
             .when(negative_balance, F.lit("solde_invalide"))
             .when(c("step").isNull() | (c("step") < 1), F.lit("step_invalide"))
             .when(c("account_orig").isNull() | (F.trim(c("account_orig")) == "")
                   | c("account_dest").isNull() | (F.trim(c("account_dest")) == ""),
                   F.lit("compte_vide")))


def split_valid_rejected(df: DataFrame):
    tagged = df.withColumn("reject_reason", _reason())
    valid = tagged.where(F.col("reject_reason").isNull()).drop("reject_reason")
    rejected = tagged.where(F.col("reject_reason").isNotNull())
    return valid, rejected
