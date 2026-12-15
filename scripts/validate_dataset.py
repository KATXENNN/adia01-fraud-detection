"""Validation du jeu de données préparé (tâche « Jeux de données et schéma commun »).

Vérifie, sans Docker :
  - PaySim brut : ~6,36 M de lignes, ~0,13 % de fraude ;
  - découpage chronologique 70/15/15 sans chevauchement ;
  - transaction_id unique et cohérent avec ground_truth.parquet ;
  - colonnes conformes au contrat (common/schemas.py) ;
  - sample_messages.jsonl : messages valides, sans is_fraud.

Usage (racine du repo) : python -m scripts.validate_dataset [--skip-raw]
"""
import argparse, json, sys
from pathlib import Path

import pandas as pd

from common.schemas import TRANSACTION_FIELDS, validate_transaction

DATA = Path("data/processed")
RAW = Path("data/raw/PS_20174392719_1491204439457_log.csv")
results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'OK' if cond else 'FAIL'}]   {name}" + (f" -> {detail}" if detail else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-raw", action="store_true", help="ne relit pas le CSV brut (470 Mo)")
    a = ap.parse_args()

    if not a.skip_raw and RAW.exists():
        raw = pd.read_csv(RAW, usecols=["isFraud"])
        rate = raw.isFraud.mean() * 100
        check("PaySim brut : ~6,36 M lignes", 6_300_000 <= len(raw) <= 6_400_000, f"{len(raw):,}")
        check("PaySim brut : ~0,13 % de fraude", 0.12 <= rate <= 0.14, f"{rate:.3f} %")

    cols = ["transaction_id", "event_time", "is_fraud"]
    parts = {n: pd.read_parquet(DATA / f"{n}.parquet", columns=cols) for n in ("train", "val", "test")}
    n = sum(len(p) for p in parts.values())
    for name, exp in (("train", .70), ("val", .15), ("test", .15)):
        share = len(parts[name]) / n
        check(f"split {name} = {exp:.0%}", abs(share - exp) < 0.001,
              f"{len(parts[name]):,} lignes ({share:.2%}), fraude {parts[name].is_fraud.mean()*100:.3f} %")
    check("train <= val (chronologique)",
          parts["train"].event_time.max() <= parts["val"].event_time.min())
    check("val <= test (chronologique)",
          parts["val"].event_time.max() <= parts["test"].event_time.min())

    ids = pd.concat([p.transaction_id for p in parts.values()])
    check("transaction_id unique", ids.is_unique, f"{len(ids):,} IDs")

    gt = pd.read_parquet(DATA / "ground_truth.parquet")
    allf = pd.concat(parts.values())
    merged = allf.merge(gt, on="transaction_id", suffixes=("", "_gt"))
    check("ground_truth couvre tous les IDs", len(merged) == len(allf) == len(gt), f"{len(gt):,}")
    check("ground_truth cohérent avec is_fraud", (merged.is_fraud == merged.is_fraud_gt).all(),
          f"{int(gt.is_fraud.sum()):,} fraudes")

    schema_cols = set(TRANSACTION_FIELDS) - {"produced_at"}
    test_cols = set(pd.read_parquet(DATA / "test.parquet").columns)
    check("colonnes du contrat présentes", schema_cols <= test_cols,
          f"manquantes : {schema_cols - test_cols or 'aucune'}")

    msgs = [json.loads(l) for l in open(DATA / "sample_messages.jsonl", encoding="utf-8")]
    oks = [validate_transaction(m)[0] for m in msgs]
    check("sample_messages.jsonl valides", all(oks), f"{sum(oks)}/{len(msgs)}")
    check("is_fraud absent du flux", all("is_fraud" not in m for m in msgs))

    print(f"\n{sum(results)}/{len(results)} vérifications OK")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
