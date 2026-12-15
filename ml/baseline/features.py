"""Features de la baseline (pandas).

Réplique EXACTE, en pandas, de `streaming/features.py` (version Spark utilisée par le Job 3),
pour que la baseline scikit-learn soit comparable au modèle MLlib et au modèle de Youssef.
Le test `tests/test_baseline_features.py` vérifie que les deux listes de colonnes restent identiques.
"""
import numpy as np
import pandas as pd

TX_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
NUMERIC = ["amount", "oldbalance_orig", "newbalance_orig", "oldbalance_dest", "newbalance_dest"]

FEATURE_COLS = (
    NUMERIC
    + ["error_balance_orig", "error_balance_dest", "hour_of_day", "is_flagged_fraud",
       "orig_emptied", "dest_was_empty"]
    + [f"type_{t}" for t in TX_TYPES]
)

# Jeu « sans soldes » : sur PaySim, les soldes (et surtout error_balance_*) rendent la fraude
# presque triviale (AUC-PR ~ 1). Ce jeu mesure ce que l'on obtient sans eux.
NO_BALANCE_COLS = ["amount", "hour_of_day", "is_flagged_fraud"] + [f"type_{t}" for t in TX_TYPES]
FEATURE_SETS = {"full": FEATURE_COLS, "no_balance": NO_BALANCE_COLS}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for n in NUMERIC:
        out[n] = pd.to_numeric(out[n], errors="coerce").fillna(0.0).astype("float64")
    out["is_flagged_fraud"] = pd.to_numeric(out["is_flagged_fraud"], errors="coerce").fillna(0.0)
    out["error_balance_orig"] = out.newbalance_orig + out.amount - out.oldbalance_orig
    out["error_balance_dest"] = out.oldbalance_dest + out.amount - out.newbalance_dest
    out["hour_of_day"] = (pd.to_numeric(out["step"], errors="coerce").fillna(1.0) - 1) % 24
    out["orig_emptied"] = ((out.newbalance_orig == 0) & (out.oldbalance_orig > 0)).astype("float64")
    out["dest_was_empty"] = ((out.oldbalance_dest == 0) & (out.newbalance_dest == 0)).astype("float64")
    for t in TX_TYPES:
        out[f"type_{t}"] = (out["type"] == t).astype("float64")
    return out


def to_xy(df: pd.DataFrame, feature_set: str = "full"):
    feats = add_features(df)
    X = feats[FEATURE_SETS[feature_set]].to_numpy(dtype=np.float64)
    y = df["is_fraud"].to_numpy(dtype=np.int8) if "is_fraud" in df else None
    return X, y
