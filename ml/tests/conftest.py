"""Fixtures : une session Spark pour tous les tests + un petit jeu de données au format de Hamza."""
import pandas as pd
import pytest

from ml.src.data import get_spark


@pytest.fixture(scope="session")
def spark():
    s = get_spark("tests-youssef", memory="2g")
    yield s
    s.stop()


def make_rows(start_id: int, n: int, start: str) -> pd.DataFrame:
    """n transactions au format des parquets préparés (event_time en nanosecondes, is_fraud inclus)."""
    times = pd.date_range(start, periods=n, freq="37min")           # datetime64[ns], sans fuseau
    return pd.DataFrame({
        "transaction_id": [f"TX{i:08d}" for i in range(start_id, start_id + n)],
        "event_time": times,
        "step": [int((t - pd.Timestamp("2026-01-01")).total_seconds() // 3600) + 1 for t in times],
        "type": ["TRANSFER"] * n,
        "amount": [100.0 * (i + 1) for i in range(n)],
        "account_orig": [f"C{i % 3}" for i in range(n)],
        "oldbalance_orig": [1000.0] * n,
        "newbalance_orig": [900.0] * n,
        "account_dest": [f"M{i % 2}" for i in range(n)],
        "oldbalance_dest": [0.0] * n,
        "newbalance_dest": [0.0] * n,
        "is_flagged_fraud": [0] * n,
        "is_fraud": [1 if i == 1 else 0 for i in range(n)],
    })


@pytest.fixture()
def data_dir(tmp_path):
    """Dossier temporaire avec train/val/test/ground_truth.parquet (4 lignes par split)."""
    parts = {"train": make_rows(0, 4, "2026-01-01 00:00:01"),
             "val": make_rows(4, 4, "2026-01-14 10:40:12"),
             "test": make_rows(8, 4, "2026-01-16 17:02:14")}
    for name, df in parts.items():
        df.to_parquet(tmp_path / f"{name}.parquet", index=False)
    truth = pd.concat(parts.values())[["transaction_id", "is_fraud"]]
    truth.to_parquet(tmp_path / "ground_truth.parquet", index=False)
    return tmp_path
