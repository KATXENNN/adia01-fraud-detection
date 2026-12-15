import json

import pandas as pd

from common.schemas import validate_transaction
from producer.replay import corrupt, to_msg

ROW = {"transaction_id": "TX00000001", "event_time": pd.Timestamp("2026-01-16 17:02:14"),
       "step": 378, "type": "CASH_OUT", "amount": 10.5, "account_orig": "C1",
       "oldbalance_orig": 10.5, "newbalance_orig": 0.0, "account_dest": "C2",
       "oldbalance_dest": 0.0, "newbalance_dest": 10.5, "is_flagged_fraud": 0, "is_fraud": 1}


def test_to_msg_follows_contract_and_hides_label():
    m = to_msg(ROW, produced_at=123)
    assert m["event_time"] == "2026-01-16T17:02:14Z"
    assert m["produced_at"] == 123 and "is_fraud" not in m
    assert validate_transaction(m) == (True, "ok")
    json.dumps(m)  # sérialisable


def test_corrupt_always_invalid():
    import random
    random.seed(0)
    for _ in range(50):
        raw = corrupt(to_msg(ROW))
        try:
            ok = validate_transaction(json.loads(raw))[0]
        except json.JSONDecodeError:
            ok = False
        assert not ok
