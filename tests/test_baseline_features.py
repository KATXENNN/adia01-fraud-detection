"""La baseline (pandas) doit rester alignée sur streaming/features.py (Spark, Job 3)."""
import ast
from pathlib import Path

import pandas as pd

from ml.baseline.features import FEATURE_COLS, NUMERIC, TX_TYPES, add_features


def _spark_constants():
    tree = ast.parse(Path("streaming/features.py").read_text(encoding="utf-8"))
    env = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id in {"TX_TYPES", "NUMERIC", "FEATURE_COLS"}:
            env[node.targets[0].id] = eval(compile(ast.Expression(node.value), "f", "eval"), {}, env)
    return env


def test_same_feature_list_as_streaming():
    env = _spark_constants()
    assert env["TX_TYPES"] == TX_TYPES
    assert env["NUMERIC"] == NUMERIC
    assert env["FEATURE_COLS"] == FEATURE_COLS


def test_feature_values():
    df = pd.DataFrame([{"step": 25, "type": "TRANSFER", "amount": 100.0, "oldbalance_orig": 100.0,
                        "newbalance_orig": 0.0, "oldbalance_dest": 0.0, "newbalance_dest": 0.0,
                        "is_flagged_fraud": None}])
    r = add_features(df).iloc[0]
    assert r.error_balance_orig == 0.0 and r.error_balance_dest == 100.0
    assert r.hour_of_day == 0 and r.orig_emptied == 1.0 and r.dest_was_empty == 1.0
    assert r.type_TRANSFER == 1.0 and r.type_CASH_OUT == 0.0 and r.is_flagged_fraud == 0.0
