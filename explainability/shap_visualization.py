"""Task B2: SHAP Explainability Integration & Visualization (Reusing Youssef's Outputs).

Integrates all real SHAP artifacts produced by Youssef (`ml/src/explain.py` &
`ml/handoff/fatimazahra/README.md`):
  1. Global feature importance & type effects (`ml/reports/shap_resultats.json`)
     for frozen Model A (stateless, 3 grouped features) and Model B (with 1h/24h windows).
  2. Reference local explanations (`ml/reports/shap_exemples_A.json`):
     `fraude_detectee`, `fausse_alerte`, `fraude_manquee`.
  3. Youssef's pre-rendered SHAP summary & interaction figures (`ml/reports/shap_*.png`).
  4. Live per-transaction `shap_explanation` payloads from Kafka `fraud.alerts` or
     Delta `s3://gold/shap_explanations` when present.
  5. Optional read-only on-demand TreeSHAP attribution for any live transaction row
     using Youssef's frozen exported XGBoost JSON (`ml/handoff/zakariya/`) without
     ever retraining or replacing his model.

IMPORTANT: SHAP values are in log-odds (`base_value + sum(shap) = log-odds`,
`score = sigmoid(log-odds)`). Global importances come from Youssef's stratified
validation sample (~10% fraud vs 0.059% in production) and describe how the MODEL
computes its score, not the causal root of fraud.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common.schemas import TX_TYPES

logger = logging.getLogger("explainability.shap_visualization")

REPO_ROOT = Path(__file__).resolve().parents[1]
ML_REPORTS_DIR = REPO_ROOT / "ml" / "reports"
YOUSSEF_HANDOFF_DIR = REPO_ROOT / "ml" / "handoff" / "zakariya"

SHAP_RESULTS_PATH = ML_REPORTS_DIR / "shap_resultats.json"
SHAP_EXAMPLES_PATH = ML_REPORTS_DIR / "shap_exemples_A.json"
FROZEN_META_PATH = YOUSSEF_HANDOFF_DIR / "metadata.json"

SHAP_FIGURES = {
    "importance_A": ML_REPORTS_DIR / "shap_importance_A.png",
    "importance_B": ML_REPORTS_DIR / "shap_importance_B.png",
    "resume_A": ML_REPORTS_DIR / "shap_resume_A.png",
    "resume_B": ML_REPORTS_DIR / "shap_resume_B.png",
    "amount_by_type_A": ML_REPORTS_DIR / "shap_montant_par_type_A.png",
}


def load_youssef_shap_results(path: Path = SHAP_RESULTS_PATH) -> dict[str, Any] | None:
    """Load Youssef's `ml/reports/shap_resultats.json` (Models A & B global SHAP)."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to read %s: %s", path, exc)
        return None


def load_youssef_shap_examples(path: Path = SHAP_EXAMPLES_PATH) -> dict[str, dict[str, Any]]:
    """Load Youssef's 3 real reference local explanations (`ml/reports/shap_exemples_A.json`)."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception as exc:
        logger.warning("Failed to read %s: %s", path, exc)
        return {}


def global_importance_dataframe(
    shap_results: dict[str, Any] | None,
    model_key: str = "A",
) -> pd.DataFrame:
    """Extract sorted DataFrame (`feature`, `mean_abs_shap`) for Model A or Model B."""
    if not shap_results:
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])
    model_block = shap_results.get("modeles", {}).get(model_key, {})
    imp = model_block.get("importance", {})
    if not imp:
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])
    rows = [{"feature": str(k), "mean_abs_shap": float(v)} for k, v in imp.items()]
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def type_shap_effect_dataframe(
    shap_results: dict[str, Any] | None,
    model_key: str = "A",
) -> pd.DataFrame:
    """Extract mean SHAP log-odds contribution per transaction type (`CASH_IN`, `CASH_OUT`, etc.)."""
    if not shap_results:
        return pd.DataFrame(columns=["type", "mean_shap_logodds"])
    model_block = shap_results.get("modeles", {}).get(model_key, {})
    eff = model_block.get("shap_moyen_de_type_par_type", {})
    if not eff:
        return pd.DataFrame(columns=["type", "mean_shap_logodds"])
    rows = [{"type": str(k), "mean_shap_logodds": float(v)} for k, v in eff.items()]
    return pd.DataFrame(rows).sort_values("mean_shap_logodds", ascending=False).reset_index(drop=True)


def normalize_local_explanation(
    raw: dict[str, Any],
    source: str = "youssef_report",
    case_label: str | None = None,
    base_value: float | None = None,
) -> dict[str, Any]:
    """Normalize either Youssef's `top_features` schema or flat `{feature: shap_value}` dict
    into a unified local explanation record for UI display and charting."""
    tx_id = str(raw.get("transaction_id", "UNKNOWN"))
    score = raw.get("score", raw.get("fraud_score"))
    score_f = float(score) if score is not None else None
    level = str(raw.get("level", raw.get("alert_level", "OK"))).upper()
    model_version = str(raw.get("model_version", "unknown"))

    top_features: list[dict[str, Any]] = []
    shap_map: dict[str, float] = {}

    if isinstance(raw.get("top_features"), list):
        for item in raw["top_features"]:
            feat = str(item.get("feature", ""))
            sv = float(item.get("shap_value", 0.0))
            val = item.get("value")
            direction = str(
                item.get(
                    "direction",
                    "augmente le risque" if sv > 0 else ("diminue le risque" if sv < 0 else "sans effet"),
                )
            )
            top_features.append(
                {"feature": feat, "value": val, "shap_value": sv, "direction": direction}
            )
            shap_map[feat] = sv
    elif isinstance(raw.get("shap_values"), dict):
        for feat, val in raw["shap_values"].items():
            try:
                sv = float(val)
            except (TypeError, ValueError):
                continue
            direction = "augmente le risque" if sv > 0 else ("diminue le risque" if sv < 0 else "sans effet")
            top_features.append(
                {"feature": str(feat), "value": None, "shap_value": sv, "direction": direction}
            )
            shap_map[str(feat)] = sv
        top_features.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    else:
        # Flat dict of {feature: float}
        reserved = {
            "transaction_id",
            "score",
            "fraud_score",
            "level",
            "alert_level",
            "model_version",
            "base_value",
            "is_fraud",
            "amount",
            "type",
        }
        for feat, val in raw.items():
            if feat in reserved:
                continue
            try:
                sv = float(val)
            except (TypeError, ValueError):
                continue
            direction = "augmente le risque" if sv > 0 else ("diminue le risque" if sv < 0 else "sans effet")
            top_features.append(
                {"feature": str(feat), "value": None, "shap_value": sv, "direction": direction}
            )
            shap_map[str(feat)] = sv
        top_features.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    return {
        "transaction_id": tx_id,
        "score": score_f,
        "fraud_score": score_f,
        "level": level,
        "alert_level": level,
        "model_version": model_version,
        "base_value": raw.get("base_value", base_value),
        "is_fraud": raw.get("is_fraud"),
        "source": source,
        "case_label": case_label,
        "top_features": top_features,
        "shap_values": shap_map,
    }


def explain_transaction_with_frozen_model(
    tx_row: dict[str, Any],
    handoff_dir: Path = YOUSSEF_HANDOFF_DIR,
) -> tuple[dict[str, Any] | None, str | None]:
    """Compute exact read-only TreeSHAP for a single transaction using Youssef's frozen Model A JSON.

    Uses XGBoost's native `pred_contribs=True` (exact TreeSHAP in log-odds, identical to
    `shap.TreeExplainer`) and groups `type_*` columns into `"type"` exactly like
    `ml/src/explain.py:group_types`. Never retrains or replaces Youssef's model.

    Returns `(explanation_dict, None)` or `(None, reason_if_unavailable)`.
    """
    meta_file = handoff_dir / "metadata.json"
    if not meta_file.exists():
        return None, "Frozen model metadata not found in ml/handoff/zakariya/metadata.json"

    try:
        import xgboost as xgb
    except ImportError:
        return None, "xgboost package not installed in this environment for on-demand TreeSHAP"

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    model_file = handoff_dir / meta["fichier_modele"]
    if not model_file.exists():
        return None, f"Frozen model file not found: {model_file.name}"

    features: list[str] = list(meta["features"])
    tx_type = str(tx_row.get("type", "")).upper()
    if tx_type not in TX_TYPES:
        return None, f"Transaction missing valid `type` ({tx_type!r}) required by Model A"

    try:
        amount = float(tx_row["amount"])
    except (KeyError, TypeError, ValueError):
        return None, "Transaction missing valid numeric `amount`"

    # Compute hour_of_day from `hour_of_day`, `step`, or `event_ts`/`event_time`
    if tx_row.get("hour_of_day") is not None and pd.notna(tx_row.get("hour_of_day")):
        hour_of_day = float(tx_row["hour_of_day"])
    elif tx_row.get("step") is not None and pd.notna(tx_row.get("step")):
        hour_of_day = float((int(tx_row["step"]) - 1) % 24)
    else:
        ts_val = tx_row.get("event_ts") or tx_row.get("event_time")
        parsed_ts = pd.to_datetime(ts_val, utc=True, errors="coerce") if ts_val is not None else pd.NaT
        if pd.isna(parsed_ts):
            return None, "Transaction missing `step` or `event_ts`/`event_time` to derive `hour_of_day`"
        hour_of_day = float(parsed_ts.hour)

    vec = {
        "amount": amount,
        "hour_of_day": hour_of_day,
        **{f"type_{t}": 1.0 if tx_type == t else 0.0 for t in TX_TYPES},
    }
    X = np.array([[vec[f] for f in features]], dtype=np.float32)

    booster = xgb.Booster()
    booster.load_model(str(model_file))
    dmat = xgb.DMatrix(X, feature_names=features)
    contribs = booster.predict(dmat, pred_contribs=True)[0]  # shape: (n_features + 1,) last = bias
    score = float(booster.predict(dmat)[0])

    raw_shap = {f: float(contribs[i]) for i, f in enumerate(features)}
    base_val = float(contribs[-1])

    # Group type_* one-hot columns identically to ml/src/explain.py:group_types
    type_shap = sum(raw_shap.pop(f"type_{t}", 0.0) for t in TX_TYPES)
    grouped = {
        "amount": (amount, raw_shap.get("amount", 0.0)),
        "type": (tx_type, type_shap),
        "hour_of_day": (hour_of_day, raw_shap.get("hour_of_day", 0.0)),
    }

    seuils = meta.get("seuils", {"SUSPECT": 0.645, "CRITICAL": 0.939})
    level = (
        "CRITICAL"
        if score >= float(seuils["CRITICAL"])
        else ("SUSPECT" if score >= float(seuils["SUSPECT"]) else "OK")
    )

    top_features = []
    for feat, (val, sv) in sorted(grouped.items(), key=lambda kv: abs(kv[1][1]), reverse=True):
        direction = "augmente le risque" if sv > 0 else ("diminue le risque" if sv < 0 else "sans effet")
        top_features.append(
            {"feature": feat, "value": val, "shap_value": float(sv), "direction": direction}
        )

    explanation = normalize_local_explanation(
        {
            "transaction_id": str(tx_row.get("transaction_id", "UNKNOWN")),
            "score": score,
            "level": level,
            "model_version": str(meta.get("model_version", "xgb-paysim-A2")),
            "base_value": base_val,
            "top_features": top_features,
        },
        source="on_demand_frozen_model_A",
    )
    return explanation, None


def get_available_shap_figures() -> dict[str, Path]:
    """Return existing Youssef SHAP PNG figure paths."""
    return {name: p for name, p in SHAP_FIGURES.items() if p.exists()}
