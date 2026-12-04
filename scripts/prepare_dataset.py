"""PaySim -> train/val/test chronologiques + ground truth + échantillon de messages.
Usage (racine du repo) : python scripts/prepare_dataset.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo
import numpy as np
import pandas as pd

RAW = Path("data/raw/PS_20174392719_1491204439457_log.csv")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)
START = pd.Timestamp("2026-01-01T00:00:00")
SEED = 42

RENAME = {
    "nameOrig": "account_orig", "oldbalanceOrg": "oldbalance_orig",
    "newbalanceOrig": "newbalance_orig", "nameDest": "account_dest",
    "oldbalanceDest": "oldbalance_dest", "newbalanceDest": "newbalance_dest",
    "isFraud": "is_fraud", "isFlaggedFraud": "is_flagged_fraud",
}
COLS = ["transaction_id", "event_time", "step", "type", "amount", "account_orig",
        "oldbalance_orig", "newbalance_orig", "account_dest", "oldbalance_dest",
        "newbalance_dest", "is_flagged_fraud", "is_fraud"]

print("Lecture…")
df = pd.read_csv(RAW).rename(columns=RENAME)
print(f"{len(df):,} lignes | fraude = {df.is_fraud.mean()*100:.3f} %")

rng = np.random.default_rng(SEED)
offset = rng.integers(0, 3600, size=len(df))
df["event_time"] = (START + pd.to_timedelta(df["step"] - 1, unit="h")
                    + pd.to_timedelta(offset, unit="s"))

df = df.sort_values(["event_time", "account_orig"], kind="mergesort").reset_index(drop=True)
df["transaction_id"] = ["TX" + str(i).zfill(8) for i in range(len(df))]

df[["transaction_id", "is_fraud"]].to_parquet(OUT / "ground_truth.parquet", index=False)

n = len(df)
i1, i2 = int(n * 0.70), int(n * 0.85)
splits = {"train": df.iloc[:i1], "val": df.iloc[i1:i2], "test": df.iloc[i2:]}
for name, part in splits.items():
    part[COLS].to_parquet(OUT / f"{name}.parquet", index=False)
    print(f"{name:5s}: {len(part):>9,} lignes | fraudes = {int(part.is_fraud.sum()):>5,} "
          f"({part.is_fraud.mean()*100:.3f} %) | {part.event_time.min()} -> {part.event_time.max()}")

assert df.transaction_id.is_unique
assert splits["train"].event_time.max() <= splits["val"].event_time.min()
assert splits["val"].event_time.max() <= splits["test"].event_time.min()

# échantillon de VRAIS messages (début du jeu de test, tel qu'envoyé dans Kafka)
from producer.replay import to_msg  # noqa: E402
sample = splits["test"].head(500).to_dict("records")
with open(OUT / "sample_messages.jsonl", "w", encoding="utf-8") as f:
    for r in sample:
        f.write(json.dumps(to_msg(r, produced_at=1767225600000)) + "\n")
print("OK : IDs uniques, split chronologique valide, sample_messages.jsonl écrit.")