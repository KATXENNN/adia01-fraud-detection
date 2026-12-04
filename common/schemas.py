"""Contrat d'interface du flux de transactions (Hamza <-> Zakariya).
NE PAS modifier sans prévenir tout le groupe. Version : v1"""
from __future__ import annotations
import json
from datetime import datetime

# --- Topics Kafka ---
TOPIC_RAW = "transactions.raw"
TOPIC_DLQ = "transactions.dlq"
TOPIC_ALERTS = "fraud.alerts"
KEY_FIELD = "account_orig"          # clé de partitionnement Kafka

TX_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]

# nom -> (type python, nullable)
# is_fraud est volontairement ABSENT du flux
# (vérité terrain stockée à part : data/processed/ground_truth.parquet)
TRANSACTION_FIELDS = {
    "transaction_id":    (str,   False),
    "event_time":        (str,   False),   # ISO-8601 UTC : 2026-01-16T17:02:14Z
    "step":              (int,   False),   # heure simulée PaySim (1..743)
    "type":              (str,   False),
    "amount":            (float, False),
    "account_orig":      (str,   False),
    "oldbalance_orig":   (float, False),
    "newbalance_orig":   (float, False),
    "account_dest":      (str,   False),
    "oldbalance_dest":   (float, False),
    "newbalance_dest":   (float, False),
    "is_flagged_fraud":  (int,   True),
    "produced_at":       (int,   True),    # epoch ms, posé par le producer
}

TRANSACTION_JSON_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "Transaction",
    "type": "object",
    "required": [k for k, (_, nullable) in TRANSACTION_FIELDS.items() if not nullable],
    "properties": {
        "transaction_id": {"type": "string"},
        "event_time": {"type": "string", "description": "ISO-8601 UTC, YYYY-MM-DDTHH:MM:SSZ"},
        "step": {"type": "integer"},
        "type": {"type": "string", "enum": TX_TYPES},
        "amount": {"type": "number", "minimum": 0},
        "account_orig": {"type": "string"},
        "oldbalance_orig": {"type": "number"},
        "newbalance_orig": {"type": "number"},
        "account_dest": {"type": "string"},
        "oldbalance_dest": {"type": "number"},
        "newbalance_dest": {"type": "number"},
        "is_flagged_fraud": {"type": ["integer", "null"]},
        "produced_at": {"type": ["integer", "null"]},
    },
}


def validate_transaction(msg: dict) -> tuple[bool, str]:
    """Validation légère (sans dépendance) -> (ok, raison)."""
    if not isinstance(msg, dict):
        return False, "message non-objet"
    for name, (typ, nullable) in TRANSACTION_FIELDS.items():
        if name not in msg or msg[name] is None:
            if nullable:
                continue
            return False, f"champ manquant: {name}"
        v = msg[name]
        if isinstance(v, bool):
            return False, f"type invalide: {name}"
        if typ is float and not isinstance(v, (int, float)):
            return False, f"type invalide: {name}"
        if typ is int and not isinstance(v, int):
            return False, f"type invalide: {name}"
        if typ is str and not isinstance(v, str):
            return False, f"type invalide: {name}"
    if msg["type"] not in TX_TYPES:
        return False, "type de transaction inconnu"
    if msg["amount"] < 0:
        return False, "montant négatif"
    try:
        datetime.fromisoformat(msg["event_time"].replace("Z", "+00:00"))
    except ValueError:
        return False, "event_time invalide"
    return True, "ok"


if __name__ == "__main__":
    print(json.dumps(TRANSACTION_JSON_SCHEMA, indent=2))