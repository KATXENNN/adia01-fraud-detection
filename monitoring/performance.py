"""Task B4: Model Performance Monitoring Over Time with Delayed Labels (Reusing Youssef's Contract).

Follows `ml/handoff/fatimazahra/README.md` and `ml/src/model_metrics.py`:
  - Reads Youssef's Delta table `s3://gold/model_metrics` (or local `data/delta/gold/model_metrics`)
    when materialized.
  - Otherwise computes the exact delayed-label metrics from `s3://gold/scored_transactions`
    + `data/processed/ground_truth.parquet` + `injected_fraud_ids.txt`, accounting for the
    24-hour simulated label arrival delay (`event_ts + delay <= reference_date`, never `now()`).
  - Separates `fallback-rules` (`est_fallback = True`) from real ML models.
  - Keeps `precision` and `rappel` as `None` (NaN) when no labeled alerts/frauds exist —
    NEVER calculates fake precision/recall from unlabeled predictions.
  - Compares live 24h performance against Youssef's frozen Val & Test benchmarks
    (`ml/reports/test_results.json`, `ml/reports/frozen_selection.json`) — notably the
    CRITICAL precision reference lines **0.9155 (Val)** and **0.8268 (Test)** — and emits
    structured monitoring warnings when degradation is detected.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kpi.queries import read_delta_table

logger = logging.getLogger("monitoring.performance")

REPO_ROOT = Path(__file__).resolve().parents[1]
ML_REPORTS_DIR = REPO_ROOT / "ml" / "reports"
TEST_RESULTS_PATH = ML_REPORTS_DIR / "test_results.json"
FROZEN_SELECTION_PATH = ML_REPORTS_DIR / "frozen_selection.json"
MODEL_METRICS_SIM_PATH = ML_REPORTS_DIR / "model_metrics_simulation.json"
LOCAL_MODEL_METRICS_DELTA = REPO_ROOT / "data" / "delta" / "gold" / "model_metrics"

FALLBACK_VERSION = "fallback-rules"
DEFAULT_LABEL_DELAY_HOURS = 24.0

# Canonical Model A reference benchmarks from Youssef's ml/handoff/fatimazahra/README.md
CRITICAL_PRECISION_VAL_REF = 0.9155
CRITICAL_PRECISION_TEST_REF = 0.8268


def load_youssef_benchmarks(
    test_results_path: Path = TEST_RESULTS_PATH,
    frozen_path: Path = FROZEN_SELECTION_PATH,
) -> dict[str, Any]:
    """Load Youssef's real frozen validation & test evaluation results."""
    test_res = (
        json.loads(test_results_path.read_text(encoding="utf-8"))
        if test_results_path.exists()
        else None
    )
    frozen = (
        json.loads(frozen_path.read_text(encoding="utf-8"))
        if frozen_path.exists()
        else None
    )

    if not test_res and not frozen:
        return {"available": False}

    model_a_crit_val = (test_res or {}).get("seuils", {}).get("A", {}).get("CRITICAL", {}).get("val", {})
    model_a_crit_test = (test_res or {}).get("seuils", {}).get("A", {}).get("CRITICAL", {}).get("test", {})
    model_a_susp_val = (test_res or {}).get("seuils", {}).get("A", {}).get("SUSPECT", {}).get("val", {})
    model_a_susp_test = (test_res or {}).get("seuils", {}).get("A", {}).get("SUSPECT", {}).get("test", {})

    return {
        "available": True,
        "test_results": test_res,
        "frozen_selection": frozen,
        "thresholds_model_a": {
            "SUSPECT": (test_res or {}).get("seuils", {}).get("A", {}).get("SUSPECT", {}).get("seuil", 0.645),
            "CRITICAL": (test_res or {}).get("seuils", {}).get("A", {}).get("CRITICAL", {}).get("seuil", 0.939),
        },
        "auc_pr": (test_res or {}).get("auc_pr", {}),
        "critical_precision_val": float(model_a_crit_val.get("precision", CRITICAL_PRECISION_VAL_REF)),
        "critical_precision_test": float(model_a_crit_test.get("precision", CRITICAL_PRECISION_TEST_REF)),
        "critical_recall_val": float(model_a_crit_val.get("rappel", 0.2317)),
        "critical_recall_test": float(model_a_crit_test.get("rappel", 0.2489)),
        "suspect_precision_val": float(model_a_susp_val.get("precision", 0.4274)),
        "suspect_precision_test": float(model_a_susp_test.get("precision", 0.5285)),
        "suspect_recall_val": float(model_a_susp_val.get("rappel", 0.3672)),
        "suspect_recall_test": float(model_a_susp_test.get("rappel", 0.4087)),
        "test_confusion_critical": {
            "tp": int(model_a_crit_test.get("vrais_positifs", 0)),
            "fp": int(model_a_crit_test.get("faux_positifs", 0)),
            "fn": int(model_a_crit_test.get("fraudes_manquees", 0)),
            "tn": int(model_a_crit_test.get("vrais_negatifs", 0)),
        }
        if model_a_crit_test
        else {},
        "test_confusion_suspect": {
            "tp": int(model_a_susp_test.get("vrais_positifs", 0)),
            "fp": int(model_a_susp_test.get("faux_positifs", 0)),
            "fn": int(model_a_susp_test.get("fraudes_manquees", 0)),
            "tn": int(model_a_susp_test.get("vrais_negatifs", 0)),
        }
        if model_a_susp_test
        else {},
    }


def load_simulation_metrics_24h(path: Path = MODEL_METRICS_SIM_PATH) -> pd.DataFrame:
    """Load Youssef's reference 24h `model_metrics` simulation table (clearly tagged as Val simulation)."""
    if not path.exists():
        return pd.DataFrame()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("table_24h", [])
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df["fenetre_debut"] = pd.to_datetime(df["fenetre_debut"], utc=True, errors="coerce")
        df["fenetre_fin"] = pd.to_datetime(df["fenetre_fin"], utc=True, errors="coerce")
        return _enrich_derived_metrics(df)
    except Exception as exc:
        logger.warning("Failed to read %s: %s", path, exc)
        return pd.DataFrame()


def load_model_metrics_delta(suffix: str = "") -> pd.DataFrame:
    """Read Youssef's materialized `model_metrics` Delta table from MinIO or local path."""
    df = read_delta_table(f"s3://gold/model_metrics{suffix}")
    if df.empty and LOCAL_MODEL_METRICS_DELTA.exists():
        try:
            from deltalake import DeltaTable

            df = DeltaTable(str(LOCAL_MODEL_METRICS_DELTA)).to_pandas()
        except Exception as exc:
            logger.debug("Local Delta model_metrics unreadable: %s", exc)
            return pd.DataFrame()
    if df.empty:
        return df
    return _enrich_derived_metrics(df)


def _enrich_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add `f1` and `fpr` columns cleanly while preserving NULLs when no labeled data exists."""
    if df.empty:
        return df
    out = df.copy()
    vp = pd.to_numeric(out.get("vrais_positifs", 0), errors="coerce").fillna(0)
    fp = pd.to_numeric(out.get("faux_positifs", 0), errors="coerce").fillna(0)
    fn = pd.to_numeric(out.get("faux_negatifs", 0), errors="coerce").fillna(0)
    tx_lbl = pd.to_numeric(out.get("transactions_etiquetees", 0), errors="coerce").fillna(0)
    frauds_lbl = pd.to_numeric(out.get("fraudes_etiquetees", 0), errors="coerce").fillna(0)

    tn = np.maximum(tx_lbl - frauds_lbl - fp, 0)
    out["vrais_negatifs"] = tn.astype(int)

    denom_f1 = 2 * vp + fp + fn
    out["f1"] = np.where((vp + fp > 0) & (vp + fn > 0) & (denom_f1 > 0), (2 * vp) / denom_f1, np.nan)

    denom_fpr = fp + tn
    out["fpr"] = np.where(denom_fpr > 0, fp / denom_fpr, np.nan)
    return out


def compute_delayed_window_metrics(
    scored_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame | None,
    injected_ids: set[str] | None = None,
    window_hours: int = 24,
    label_delay_hours: float = DEFAULT_LABEL_DELAY_HOURS,
    reference_ts: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute delayed-label performance windows matching `ml/src/model_metrics.py` exactly.

    Key rules enforced:
      - Uses simulated `event_ts` (UTC), NEVER wall-clock `now()`.
      - A transaction's label is considered arrived ONLY when `event_ts + delay <= reference_ts`.
      - Separates `model_version` (`est_fallback = model_version == 'fallback-rules'`) and `origine`
        (`flux`, `injectee`, `inconnue`).
      - Produces both `SUSPECT` (SUSPECT + CRITICAL) and `CRITICAL` rows per window.
      - Leaves `precision` and `rappel` as `NaN` (not 0) when there are 0 labeled alerts or frauds.
    """
    if scored_df is None or scored_df.empty:
        return pd.DataFrame()

    df = scored_df.copy()
    ts_col = "event_ts" if "event_ts" in df.columns else ("event_time" if "event_time" in df.columns else None)
    if ts_col is None:
        return pd.DataFrame()

    df["_event_ts"] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    df = df.dropna(subset=["_event_ts"])
    if df.empty:
        return pd.DataFrame()

    # Deduplicate by transaction_id keeping latest scored_at (matching ml/src/model_metrics.py)
    if "scored_at" in df.columns:
        df = df.sort_values("scored_at", ascending=False).drop_duplicates(subset=["transaction_id"], keep="first")
    else:
        df = df.drop_duplicates(subset=["transaction_id"], keep="first")

    if "model_version" not in df.columns:
        df["model_version"] = "unknown"
    else:
        df["model_version"] = df["model_version"].fillna("unknown").astype(str)

    if "alert_level" not in df.columns:
        df["alert_level"] = "OK"
    else:
        df["alert_level"] = df["alert_level"].fillna("OK").astype(str).str.upper()

    # Attach ground truth & injected IDs
    injected = injected_ids or set()
    df["_is_injected"] = df["transaction_id"].astype(str).isin(injected)

    if ground_truth_df is not None and not ground_truth_df.empty:
        gt = ground_truth_df[["transaction_id", "is_fraud"]].drop_duplicates("transaction_id")
        df = df.merge(gt, on="transaction_id", how="left")
    else:
        df["is_fraud"] = np.nan

    df["origine"] = np.where(
        df["_is_injected"],
        "injectee",
        np.where(df["is_fraud"].notna(), "flux", "inconnue"),
    )

    ref_ts = pd.Timestamp(reference_ts, tz="UTC") if reference_ts is not None else df["_event_ts"].max()
    delay_delta = pd.Timedelta(hours=float(label_delay_hours))
    arrived = (df["_event_ts"] + delay_delta) <= ref_ts
    df["label_connu"] = (df["origine"] != "inconnue") & arrived
    raw_label = np.where(df["origine"] == "injectee", 1.0, df["is_fraud"])
    df["label"] = np.where(df["label_connu"], raw_label, np.nan)

    freq = f"{int(window_hours)}h"
    df["fenetre_debut"] = df["_event_ts"].dt.floor(freq)
    df["fenetre_fin"] = df["fenetre_debut"] + pd.Timedelta(hours=int(window_hours))

    rank = np.where(df["alert_level"] == "CRITICAL", 2, np.where(df["alert_level"] == "SUSPECT", 1, 0))
    df["_rank"] = rank

    rows: list[dict[str, Any]] = []
    group_cols = ["fenetre_debut", "fenetre_fin", "model_version", "origine"]
    for (w_start, w_end, m_ver, orig), grp in df.groupby(group_cols, dropna=False):
        n_tx = int(len(grp))
        known_mask = grp["label_connu"].to_numpy(dtype=bool)
        n_known = int(known_mask.sum())
        n_pending = int((~known_mask & (grp["origine"].to_numpy() != "inconnue")).sum())
        n_unknown = int((grp["origine"].to_numpy() == "inconnue").sum())
        is_fraud_mask = (grp["label"].to_numpy() == 1.0) & known_mask
        n_frauds = int(is_fraud_mask.sum())

        ranks = grp["_rank"].to_numpy()
        for niveau, min_rank in (("SUSPECT", 1), ("CRITICAL", 2)):
            alert_mask = ranks >= min_rank
            n_alerts = int(alert_mask.sum())
            n_alerts_known = int((alert_mask & known_mask).sum())
            vp = int((alert_mask & known_mask & is_fraud_mask).sum())
            fp = int((alert_mask & known_mask & ~is_fraud_mask).sum())
            fn = int((~alert_mask & known_mask & is_fraud_mask).sum())

            precision = (vp / (vp + fp)) if (vp + fp) > 0 else np.nan
            rappel = (vp / (vp + fn)) if (vp + fn) > 0 else np.nan

            rows.append(
                {
                    "fenetre_debut": w_start,
                    "fenetre_fin": w_end,
                    "duree_fenetre_h": int(window_hours),
                    "model_version": str(m_ver),
                    "est_fallback": str(m_ver) == FALLBACK_VERSION,
                    "origine": str(orig),
                    "niveau": niveau,
                    "transactions": n_tx,
                    "transactions_etiquetees": n_known,
                    "en_attente_label": n_pending,
                    "sans_verite_terrain": n_unknown,
                    "fraudes_etiquetees": n_frauds,
                    "alertes": n_alerts,
                    "alertes_etiquetees": n_alerts_known,
                    "vrais_positifs": vp,
                    "faux_positifs": fp,
                    "faux_negatifs": fn,
                    "precision": precision,
                    "rappel": rappel,
                    "date_reference": ref_ts,
                    "delai_label_h": float(label_delay_hours),
                }
            )

    out = pd.DataFrame(rows).sort_values(["fenetre_debut", "model_version", "origine", "niveau"]).reset_index(drop=True)
    return _enrich_derived_metrics(out)


def detect_performance_degradation(
    metrics_df: pd.DataFrame,
    benchmarks: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Inspect windowed metrics and return structured monitoring warnings."""
    warnings_list: list[dict[str, str]] = []
    if metrics_df is None or metrics_df.empty:
        return warnings_list

    bm = benchmarks or {}
    crit_val_ref = float(bm.get("critical_precision_val", CRITICAL_PRECISION_VAL_REF))
    crit_test_ref = float(bm.get("critical_precision_test", CRITICAL_PRECISION_TEST_REF))

    # 1. Fallback rules active check
    if "est_fallback" in metrics_df.columns and metrics_df["est_fallback"].any():
        fb_tx = int(
            metrics_df[(metrics_df["est_fallback"]) & (metrics_df["niveau"] == "CRITICAL")]["transactions"].sum()
        )
        warnings_list.append(
            {
                "severity": "WARNING",
                "code": "FALLBACK_RULES_ACTIVE",
                "title": "Fallback rules detected in scored windows",
                "message": (
                    f"{fb_tx:,} transactions were scored by `fallback-rules` instead of the ML model. "
                    "Fallback metrics are kept strictly separate from ML model metrics."
                ),
            }
        )

    # Filter to real ML model flux rows for degradation alerts
    ml_df = metrics_df.copy()
    if "est_fallback" in ml_df.columns:
        ml_df = ml_df[~ml_df["est_fallback"]]
    if "origine" in ml_df.columns and (ml_df["origine"] == "flux").any():
        ml_df = ml_df[ml_df["origine"] == "flux"]

    if ml_df.empty:
        return warnings_list

    # 2. Check pending labels in most recent window (label delay awareness)
    latest_ts = ml_df["fenetre_debut"].max()
    latest_rows = ml_df[ml_df["fenetre_debut"] == latest_ts]
    if not latest_rows.empty:
        row0 = latest_rows.iloc[0]
        total_tx = int(row0.get("transactions", 0))
        pending_tx = int(row0.get("en_attente_label", 0))
        if total_tx > 0 and (pending_tx / total_tx) >= 0.5:
            warnings_list.append(
                {
                    "severity": "INFO",
                    "code": "HIGH_PENDING_LABELS",
                    "title": "Recent window awaiting delayed labels (24h delay)",
                    "message": (
                        f"{pending_tx:,}/{total_tx:,} transactions ({pending_tx/total_tx:.0%}) in the latest window "
                        "are still within the 24h label arrival delay. Precision/Recall for this window are provisional or unavailable."
                    ),
                }
            )

    # 3. Check CRITICAL precision against Youssef's Val (0.92) & Test (0.83) benchmarks
    crit_labeled = ml_df[(ml_df["niveau"] == "CRITICAL") & (ml_df["precision"].notna())].sort_values("fenetre_debut")
    if not crit_labeled.empty:
        latest_crit = crit_labeled.iloc[-1]
        prec = float(latest_crit["precision"])
        n_al = int(latest_crit.get("alertes_etiquetees", 0))
        if prec < crit_test_ref:
            warnings_list.append(
                {
                    "severity": "CRITICAL",
                    "code": "CRITICAL_PRECISION_DEGRADATION",
                    "title": f"CRITICAL Precision dropped below Test benchmark ({crit_test_ref:.2%})",
                    "message": (
                        f"Latest labeled window CRITICAL precision is {prec:.2%} ({n_al} labeled alerts), "
                        f"below both Val ({crit_val_ref:.2%}) and Test ({crit_test_ref:.2%}) benchmarks."
                    ),
                }
            )
        elif prec < crit_val_ref - 0.02:
            warnings_list.append(
                {
                    "severity": "WARNING",
                    "code": "CRITICAL_PRECISION_DRIFT",
                    "title": f"CRITICAL Precision below Val target ({crit_val_ref:.2%})",
                    "message": (
                        f"Latest labeled window CRITICAL precision is {prec:.2%} ({n_al} labeled alerts) — "
                        f"between Test ({crit_test_ref:.2%}) and Val ({crit_val_ref:.2%}) reference bounds."
                    ),
                }
            )

    # 4. Check Recall degradation across labeled windows
    rec_labeled = ml_df[(ml_df["niveau"] == "CRITICAL") & (ml_df["rappel"].notna())].sort_values("fenetre_debut")
    if len(rec_labeled) >= 2:
        prev_r = float(rec_labeled.iloc[-2]["rappel"])
        curr_r = float(rec_labeled.iloc[-1]["rappel"])
        if prev_r > 0 and (prev_r - curr_r) >= 0.15:
            warnings_list.append(
                {
                    "severity": "WARNING",
                    "code": "RECALL_DROP",
                    "title": "Significant CRITICAL Recall drop detected",
                    "message": (
                        f"CRITICAL recall dropped from {prev_r:.2%} to {curr_r:.2%} "
                        f"(-{(prev_r - curr_r)*100:.1f} pp) between consecutive labeled windows."
                    ),
                }
            )

    return warnings_list
