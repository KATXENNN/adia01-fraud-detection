"""Contrat du flux (common/schemas.py) : python -m pytest tests -q"""
import json
from pathlib import Path

import pytest

from common.schemas import TRANSACTION_FIELDS, TRANSACTION_JSON_SCHEMA, validate_transaction

SAMPLE = Path("data/processed/sample_messages.jsonl")


def good():
    return {"transaction_id": "TX00000001", "event_time": "2026-01-16T17:02:14Z", "step": 378,
            "type": "TRANSFER", "amount": 1000.0, "account_orig": "C1", "oldbalance_orig": 1000.0,
            "newbalance_orig": 0.0, "account_dest": "C2", "oldbalance_dest": 0.0,
            "newbalance_dest": 0.0, "is_flagged_fraud": 0, "produced_at": 1767225600000}


def test_valid_message():
    assert validate_transaction(good()) == (True, "ok")


@pytest.mark.parametrize("mutate, reason", [
    (lambda m: m.pop("amount"), "champ manquant"),
    (lambda m: m.update(amount="abc"), "type invalide"),
    (lambda m: m.update(amount=-5.0), "négatif"),
    (lambda m: m.update(type="WIRE"), "inconnu"),
    (lambda m: m.update(event_time="hier"), "event_time"),
    (lambda m: m.update(step=True), "type invalide"),
])
def test_invalid_messages(mutate, reason):
    m = good(); mutate(m)
    ok, why = validate_transaction(m)
    assert not ok and reason in why


def test_nullable_fields_can_be_missing():
    m = good(); m.pop("is_flagged_fraud"); m.pop("produced_at")
    assert validate_transaction(m)[0]


def test_json_schema_matches_fields():
    assert set(TRANSACTION_JSON_SCHEMA["properties"]) == set(TRANSACTION_FIELDS)
    assert "is_fraud" not in TRANSACTION_FIELDS


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample_messages.jsonl absent")
def test_sample_messages_are_valid():
    for line in SAMPLE.read_text(encoding="utf-8").splitlines():
        assert validate_transaction(json.loads(line))[0]
