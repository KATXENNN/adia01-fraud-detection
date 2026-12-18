"""Unit tests for Task B2: SHAP Explainability Integration reusing Youssef's outputs."""
from __future__ import annotations

import pytest

from explainability.shap_visualization import (
    explain_transaction_with_frozen_model,
    get_available_shap_figures,
    global_importance_dataframe,
    load_youssef_shap_examples,
    load_youssef_shap_results,
    normalize_local_explanation,
    type_shap_effect_dataframe,
)


def test_load_youssef_real_shap_results_and_global_importance():
    results = load_youssef_shap_results()
    assert results is not None
    assert "A" in results["modeles"]
    assert "B" in results["modeles"]

    imp_a = global_importance_dataframe(results, "A")
    assert list(imp_a["feature"]) == ["type", "amount", "hour_of_day"]
    assert imp_a["mean_abs_shap"].iloc[0] == pytest.approx(4.2074656, rel=1e-4)

    imp_b = global_importance_dataframe(results, "B")
    assert len(imp_b) >= 10
    assert "dest_amount_ratio_24h" in set(imp_b["feature"])

    type_eff = type_shap_effect_dataframe(results, "A")
    assert set(type_eff["type"]) == {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
    # TRANSFER & CASH_OUT push risk up (> 0), PAYMENT & CASH_IN push risk down (< 0)
    eff_map = dict(zip(type_eff["type"], type_eff["mean_shap_logodds"]))
    assert eff_map["TRANSFER"] > 0
    assert eff_map["CASH_OUT"] > 0
    assert eff_map["PAYMENT"] < 0


def test_load_youssef_real_shap_examples_and_normalization():
    examples = load_youssef_shap_examples()
    assert set(examples.keys()) == {"fraude_detectee", "fausse_alerte", "fraude_manquee"}

    norm = normalize_local_explanation(examples["fraude_detectee"], case_label="fraude_detectee")
    assert norm["transaction_id"] == "TX04941553"
    assert norm["level"] == "CRITICAL"
    assert norm["score"] > 0.98
    assert len(norm["top_features"]) == 3
    assert norm["shap_values"]["amount"] > 5.0


def test_shap_figures_present():
    figs = get_available_shap_figures()
    assert "importance_A" in figs
    assert "resume_A" in figs
    assert "amount_by_type_A" in figs


def test_explain_transaction_handles_missing_fields_gracefully():
    exp, err = explain_transaction_with_frozen_model({"transaction_id": "TX_BAD", "type": "UNKNOWN"})
    assert exp is None
    assert err is not None
