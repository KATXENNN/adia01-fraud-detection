"""Features du modèle de scoring : features simples (reprises de streaming/features.py) + fenêtres.

Utilisable à l'entraînement ET dans le Job 3 (foreachBatch) : les fonctions ne lisent aucune table,
elles ne travaillent que sur les DataFrames reçus, et n'utilisent jamais is_fraud.

Règle d'historique : pour une transaction à l'instant t, une fenêtre de W secondes contient les
transactions du même compte avec event_ts dans [t - W, t - 1 s]. Les transactions de la même seconde
ne comptent donc pas l'une pour l'autre.
"""
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

# Features simples : on réutilise le code de Zakariya (pas de troisième copie).
from streaming.features import FEATURE_COLS, TX_TYPES, add_features

WINDOWS = {"1h": 3600, "24h": 86400}          # nom -> durée en secondes

# Destinataire : nombre, somme, moyenne sur 1 h et 24 h + montant / moyenne 24 h
DEST_WINDOW_COLS = ["dest_count_1h", "dest_sum_1h", "dest_avg_1h",
                    "dest_count_24h", "dest_sum_24h", "dest_avg_24h",
                    "dest_amount_ratio_24h"]
# Émetteur : nombre et moyenne sur 1 h et 24 h
ORIG_WINDOW_COLS = ["orig_count_1h", "orig_avg_1h", "orig_count_24h", "orig_avg_24h"]
WINDOW_COLS = DEST_WINDOW_COLS + ORIG_WINDOW_COLS

# Jeux de features à comparer (listes ordonnées)
TYPE_COLS = [f"type_{t}" for t in TX_TYPES]
NO_BALANCE = ["amount", "hour_of_day", "is_flagged_fraud"] + TYPE_COLS   # = baseline de Hamza
NO_BALANCE_NO_FLAG = [c for c in NO_BALANCE if c != "is_flagged_fraud"]
NO_BALANCE_WINDOWS = NO_BALANCE_NO_FLAG + WINDOW_COLS
FULL = list(FEATURE_COLS)                      # 16 colonnes : analyse de fuite uniquement
FEATURE_SETS = {"no_balance": NO_BALANCE, "no_balance_no_flag": NO_BALANCE_NO_FLAG,
                "no_balance_windows": NO_BALANCE_WINDOWS, "full": FULL}

KEY_COLS = ["transaction_id", "event_ts", "amount", "account_orig", "account_dest"]


def _window(account_col: str, seconds: int):
    """Même compte, de t - seconds à t - 1 s (strictement avant, la seconde t est exclue)."""
    return Window.partitionBy(account_col).orderBy("_sec").rangeBetween(-seconds, -1)


def add_window_features(new_tx: DataFrame, history: DataFrame) -> DataFrame:
    """Ajoute les features de fenêtre (WINDOW_COLS) aux lignes de new_tx.

    new_tx  : transactions à enrichir (ex. le micro-batch du Job 3).
    history : transactions déjà vues (peut être vide).
    Les deux doivent avoir au moins : transaction_id, event_ts, amount, account_orig, account_dest.

    IMPORTANT : l'appelant doit fournir dans `history` AU MOINS les 24 dernières heures avant la
    plus ancienne transaction de new_tx. La fonction ne peut pas le vérifier : si l'historique est
    incomplet, les fenêtres sont simplement sous-estimées, sans erreur.

    - Un transaction_id présent dans les deux entrées n'est compté qu'une fois (reprise du Job 3).
    - Sans historique, toutes les features de fenêtre valent 0 (un nombre à 0 signale ce cas).
    - Renvoie uniquement les lignes de new_tx (toutes leurs colonnes + WINDOW_COLS).
    """
    new = new_tx.dropDuplicates(["transaction_id"])
    old = (history.select(*KEY_COLS)
                  .join(new.select("transaction_id"), "transaction_id", "left_anti"))
    rows = (new.select(*KEY_COLS).withColumn("_is_new", F.lit(True))
               .unionByName(old.withColumn("_is_new", F.lit(False)))
               .withColumn("_sec", F.unix_timestamp("event_ts")))

    for name, seconds in WINDOWS.items():
        w_dest, w_orig = _window("account_dest", seconds), _window("account_orig", seconds)
        rows = (rows
                .withColumn(f"dest_count_{name}", F.count("transaction_id").over(w_dest))
                .withColumn(f"dest_sum_{name}", F.coalesce(F.sum("amount").over(w_dest), F.lit(0.0)))
                .withColumn(f"dest_avg_{name}", F.coalesce(F.avg("amount").over(w_dest), F.lit(0.0)))
                .withColumn(f"orig_count_{name}", F.count("transaction_id").over(w_orig))
                .withColumn(f"orig_avg_{name}", F.coalesce(F.avg("amount").over(w_orig), F.lit(0.0))))

    # montant / moyenne 24 h du destinataire ; 0 si pas d'historique ou moyenne nulle
    rows = rows.withColumn("dest_amount_ratio_24h",
                           F.when(F.col("dest_avg_24h") > 0, F.col("amount") / F.col("dest_avg_24h"))
                            .otherwise(F.lit(0.0)))

    windows = rows.where("_is_new").select("transaction_id", *WINDOW_COLS)
    for c in WINDOW_COLS:                                    # tout en double, comme les autres features
        windows = windows.withColumn(c, F.col(c).cast("double"))
    return new.join(windows, "transaction_id", "inner")


def add_all_features(new_tx: DataFrame, history: DataFrame) -> DataFrame:
    """Fenêtres (ci-dessus) + features simples de streaming/features.py (FULL)."""
    return add_features(add_window_features(new_tx, history))
