"""Data Drift, Data Quality & Concept Drift Separation Logic (Task B3).

Monitors:
  - Feature distributions (reference train vs. current production)
  - Transaction amounts
  - Transaction types
  - Transaction frequency (tx/hour on event_time/event_ts)
  - Data quality (missing values, duplicates, negative amounts)
  - Concept drift: ONLY evaluated when ground-truth labels are present with sufficient
    positive samples; NEVER inferred from feature distribution changes alone.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from common.schemas import TX_TYPES

MONITORED_NUMERIC_FEATURES = [
    "amount",
    "oldbalance_orig",
    "newbalance_orig",
    "oldbalance_dest",
    "newbalance_dest",
    "error_balance_orig",
    "error_balance_dest",
    "hour_of_day",
]


def prepare_drift_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize columns and compute derived numeric features for drift analysis."""
    if df is None or df.empty:
        return pd.DataFrame(columns=MONITORED_NUMERIC_FEATURES + ["type"])

    out = df.copy()
    for col in ["amount", "oldbalance_orig", "newbalance_orig", "oldbalance_dest", "newbalance_dest"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        else:
            out[col] = np.nan

    amt = out["amount"].fillna(0.0)
    out["error_balance_orig"] = out["newbalance_orig"].fillna(0.0) + amt - out["oldbalance_orig"].fillna(0.0)
    out["error_balance_dest"] = out["oldbalance_dest"].fillna(0.0) + amt - out["newbalance_dest"].fillna(0.0)

    if "step" in out.columns:
        out["hour_of_day"] = (pd.to_numeric(out["step"], errors="coerce").fillna(1.0) - 1.0) % 24.0
    elif "event_ts" in out.columns:
        out["hour_of_day"] = pd.to_datetime(out["event_ts"], utc=True, errors="coerce").dt.hour.astype(float)
    elif "event_time" in out.columns:
        out["hour_of_day"] = pd.to_datetime(out["event_time"], utc=True, errors="coerce").dt.hour.astype(float)
    else:
        out["hour_of_day"] = np.nan

    if "type" not in out.columns:
        out["type"] = "UNKNOWN"
    else:
        out["type"] = out["type"].fillna("UNKNOWN").astype(str)

    return out


def compute_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    ref_clean = ref[np.isfinite(ref)]
    cur_clean = cur[np.isfinite(cur)]
    if len(ref_clean) < 2 or len(cur_clean) < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref_clean, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref_clean, bins=edges)
    cur_hist, _ = np.histogram(cur_clean, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_hist / max(len(ref_clean), 1), eps, 1.0)
    cur_pct = np.clip(cur_hist / max(len(cur_clean), 1), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Compute data quality indicators on a transaction DataFrame."""
    if df is None or df.empty:
        return {
            "row_count": 0,
            "missing_value_rates": {},
            "duplicate_transaction_ids": 0,
            "negative_amounts": 0,
            "unknown_types": 0,
        }

    missing_rates = {
        col: float(df[col].isna().mean())
        for col in df.columns
        if col in MONITORED_NUMERIC_FEATURES or col in {"transaction_id", "type", "event_time", "event_ts"}
    }
    dupes = (
        int(df["transaction_id"].duplicated().sum()) if "transaction_id" in df.columns else 0
    )
    neg_amt = (
        int((pd.to_numeric(df["amount"], errors="coerce") < 0).sum()) if "amount" in df.columns else 0
    )
    unknown_types = (
        int((~df["type"].isin(TX_TYPES)).sum()) if "type" in df.columns else 0
    )
    return {
        "row_count": int(len(df)),
        "missing_value_rates": missing_rates,
        "duplicate_transaction_ids": dupes,
        "negative_amounts": neg_amt,
        "unknown_types": unknown_types,
    }


def compute_frequency_metrics(df: pd.DataFrame) -> dict[str, float | None]:
    """Compute event-time transaction frequency (tx/hour) from `event_ts` or `event_time`."""
    ts_col = "event_ts" if "event_ts" in df.columns else ("event_time" if "event_time" in df.columns else None)
    if ts_col is None or df.empty:
        return {"mean_tx_per_hour": None, "std_tx_per_hour": None, "n_hours": 0}

    ts = pd.to_datetime(df[ts_col], utc=True, errors="coerce").dropna()
    if ts.empty:
        return {"mean_tx_per_hour": None, "std_tx_per_hour": None, "n_hours": 0}

    hourly_counts = ts.dt.floor("1h").value_counts().sort_index()
    return {
        "mean_tx_per_hour": float(hourly_counts.mean()),
        "std_tx_per_hour": float(hourly_counts.std(ddof=0)) if len(hourly_counts) > 1 else 0.0,
        "n_hours": int(len(hourly_counts)),
    }


def analyze_data_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    psi_threshold: float = 0.2,
    ks_alpha: float = 0.01,
    min_labeled_for_concept_drift: int = 200,
) -> dict[str, Any]:
    """Compute structured data drift, quality, frequency, and concept-drift status.

    Strictly distinguishes:
      - `data_drift`: input distribution shift P(X)
      - `concept_drift`: only assessed when ground truth labels exist with sufficient data
      - `model_performance_degradation`: explicitly separate (requires scored + labeled prod data)
    """
    ref = prepare_drift_dataframe(reference_df)
    cur = prepare_drift_dataframe(current_df)

    feature_drift: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []

    for col in MONITORED_NUMERIC_FEATURES:
        r_vals = ref[col].dropna().to_numpy(dtype=float)
        c_vals = cur[col].dropna().to_numpy(dtype=float)
        if len(r_vals) < 2 or len(c_vals) < 2:
            feature_drift[col] = {
                "psi": 0.0,
                "ks_stat": None,
                "ks_pvalue": None,
                "drift_detected": False,
                "ref_mean": None,
                "cur_mean": None,
            }
            continue

        ks_stat, ks_p = ks_2samp(r_vals, c_vals)
        psi = compute_psi(r_vals, c_vals)
        # Use PSI >= threshold (or substantial KS stat + significant p-value) to avoid
        # false alarms from huge sample sizes where tiny shifts yield tiny p-values.
        is_drifted = bool(psi >= psi_threshold or (ks_p < ks_alpha and ks_stat >= 0.1))
        if is_drifted:
            drifted_features.append(col)

        feature_drift[col] = {
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": float(ks_p),
            "drift_detected": is_drifted,
            "ref_mean": float(np.mean(r_vals)),
            "cur_mean": float(np.mean(c_vals)),
            "ref_median": float(np.median(r_vals)),
            "cur_median": float(np.median(c_vals)),
        }

    # Transaction type distribution drift (Total Variation Distance)
    ref_types = ref["type"].value_counts(normalize=True).to_dict()
    cur_types = cur["type"].value_counts(normalize=True).to_dict()
    all_types = sorted(set(TX_TYPES) | set(ref_types) | set(cur_types))
    type_comparison = {
        t: {
            "ref_share": round(float(ref_types.get(t, 0.0)), 4),
            "cur_share": round(float(cur_types.get(t, 0.0)), 4),
            "delta": round(float(cur_types.get(t, 0.0) - ref_types.get(t, 0.0)), 4),
        }
        for t in all_types
    }
    type_tvd = 0.5 * sum(abs(v["delta"]) for v in type_comparison.values())
    type_drifted = bool(type_tvd >= 0.10)
    if type_drifted:
        drifted_features.append("type")

    # Transaction frequency comparison
    ref_freq = compute_frequency_metrics(reference_df)
    cur_freq = compute_frequency_metrics(current_df)
    freq_ratio = None
    if ref_freq["mean_tx_per_hour"] and cur_freq["mean_tx_per_hour"]:
        freq_ratio = round(cur_freq["mean_tx_per_hour"] / ref_freq["mean_tx_per_hour"], 3)

    # Concept drift assessment — NEVER inferred from feature drift alone!
    concept_drift: dict[str, Any] = {
        "evaluated": False,
        "detected": False,
        "status": "not_evaluated_missing_ground_truth",
        "explanation": (
            "Concept drift requires confirmed ground-truth labels (is_fraud) in both reference "
            "and current windows. Feature distribution drift alone is Data Drift, not Concept Drift."
        ),
    }
    if (
        "is_fraud" in reference_df.columns
        and "is_fraud" in current_df.columns
        and reference_df["is_fraud"].notna().sum() >= min_labeled_for_concept_drift
        and current_df["is_fraud"].notna().sum() >= min_labeled_for_concept_drift
    ):
        ref_rate = float(reference_df["is_fraud"].dropna().mean())
        cur_rate = float(current_df["is_fraud"].dropna().mean())
        rel_change = abs(cur_rate - ref_rate) / max(ref_rate, 1e-6)
        # Significant shift in base fraud rate or fraud-conditioned amount distribution
        concept_detected = bool(rel_change >= 0.5 and abs(cur_rate - ref_rate) >= 0.001)
        concept_drift = {
            "evaluated": True,
            "detected": concept_detected,
            "status": "target_shift_detected" if concept_detected else "stable",
            "ref_fraud_rate": round(ref_rate, 6),
            "cur_fraud_rate": round(cur_rate, 6),
            "relative_rate_change": round(rel_change, 4),
            "explanation": (
                "Evaluated using confirmed ground-truth labels (`is_fraud`) in reference vs. current windows."
            ),
        }

    total_checked = len(MONITORED_NUMERIC_FEATURES) + 1  # +1 for `type`
    drift_share = len(drifted_features) / max(total_checked, 1)

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "data_drift": {
            "dataset_drift_detected": bool(drift_share >= 0.3 or len(drifted_features) >= 3),
            "drift_share": round(drift_share, 4),
            "drifted_features": drifted_features,
            "n_features_checked": total_checked,
            "features": feature_drift,
            "transaction_type_drift": {
                "tvd": round(float(type_tvd), 4),
                "drift_detected": type_drifted,
                "distribution": type_comparison,
            },
            "transaction_frequency": {
                "reference": ref_freq,
                "current": cur_freq,
                "current_to_reference_ratio": freq_ratio,
            },
        },
        "data_quality": {
            "reference": compute_data_quality(reference_df),
            "current": compute_data_quality(current_df),
        },
        "concept_drift": concept_drift,
        "model_performance_note": (
            "Model performance degradation (Precision, Recall, F1, AUC-PR over time) is tracked "
            "separately from Data Drift and requires labeled production predictions."
        ),
    }
