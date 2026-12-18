"""Feature preparation for Isolation Forest (matches streaming/features.py 1-to-1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.schemas import TX_TYPES

NUMERIC_COLS = [
    "amount",
    "oldbalance_orig",
    "newbalance_orig",
    "oldbalance_dest",
    "newbalance_dest",
]

ANOMALY_FEATURE_COLS = (
    NUMERIC_COLS
    + [
        "error_balance_orig",
        "error_balance_dest",
        "hour_of_day",
        "is_flagged_fraud",
        "orig_emptied",
        "dest_was_empty",
    ]
    + [f"type_{t}" for t in TX_TYPES]
)


def build_anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 16 canonical numeric features from raw/Silver transaction columns.

    Handles missing columns and NaN values safely without mutating the input DataFrame.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=ANOMALY_FEATURE_COLS, dtype=float)

    out = pd.DataFrame(index=df.index)
    for col in NUMERIC_COLS:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            out[col] = np.nan

    amt = out["amount"].fillna(0.0)
    old_o = out["oldbalance_orig"].fillna(0.0)
    new_o = out["newbalance_orig"].fillna(0.0)
    old_d = out["oldbalance_dest"].fillna(0.0)
    new_d = out["newbalance_dest"].fillna(0.0)

    out["error_balance_orig"] = new_o + amt - old_o
    out["error_balance_dest"] = old_d + amt - new_d

    step = pd.to_numeric(df["step"], errors="coerce").fillna(1.0) if "step" in df.columns else 1.0
    out["hour_of_day"] = (step - 1.0) % 24.0

    if "is_flagged_fraud" in df.columns:
        out["is_flagged_fraud"] = pd.to_numeric(df["is_flagged_fraud"], errors="coerce").fillna(0.0)
    else:
        out["is_flagged_fraud"] = 0.0

    out["orig_emptied"] = np.where((new_o == 0.0) & (old_o > 0.0), 1.0, 0.0)
    out["dest_was_empty"] = np.where((old_d == 0.0) & (new_d == 0.0), 1.0, 0.0)

    tx_type = df["type"].astype(str) if "type" in df.columns else pd.Series("", index=df.index)
    for t in TX_TYPES:
        out[f"type_{t}"] = (tx_type == t).astype(float)

    return out[ANOMALY_FEATURE_COLS].astype(float)
