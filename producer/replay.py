"""Rejeu de transactions vers Kafka/Redpanda.
Depuis la racine du repo (venv activé) :
  python -m producer.replay --rate 50 --limit 5000
  python -m producer.replay --burst --limit 100000
  python -m producer.replay --rate 100 --inject-fraud-every 200 --corrupt-ratio 0.01
  python -m producer.replay --dry-run --limit 5        # affiche sans Kafka (debug)
Dans Docker : --bootstrap redpanda:9092
"""
import argparse, json, random, time
from pathlib import Path
import pandas as pd

from common.schemas import TOPIC_RAW, validate_transaction

DATA = Path("data/processed")
FIELDS = ["transaction_id", "event_time", "step", "type", "amount", "account_orig",
          "oldbalance_orig", "newbalance_orig", "account_dest", "oldbalance_dest",
          "newbalance_dest", "is_flagged_fraud"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bootstrap", default="localhost:19092")
    p.add_argument("--topic", default=TOPIC_RAW)
    p.add_argument("--file", default=str(DATA / "test.parquet"))
    p.add_argument("--rate", type=float, default=100, help="transactions/seconde")
    p.add_argument("--burst", action="store_true", help="aucune pause (débit max)")
    p.add_argument("--limit", type=int, default=0, help="0 = tout le fichier")
    p.add_argument("--inject-fraud-every", type=int, default=0,
                   help="toutes les N tx, rejoue une fraude connue (nouvel ID INJ...)")
    p.add_argument("--corrupt-ratio", type=float, default=0.0,
                   help="proportion de messages invalides (test DLQ)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="n'envoie rien, affiche les messages")
    return p.parse_args()


def to_msg(row, produced_at=None) -> dict:
    d = {k: row[k] for k in FIELDS}
    d["event_time"] = pd.Timestamp(d["event_time"]).strftime("%Y-%m-%dT%H:%M:%SZ")
    for k in ("step", "is_flagged_fraud"):
        d[k] = int(d[k])
    for k in ("amount", "oldbalance_orig", "newbalance_orig", "oldbalance_dest", "newbalance_dest"):
        d[k] = float(d[k])
    d["produced_at"] = produced_at if produced_at is not None else int(time.time() * 1000)
    return d


def corrupt(msg: dict) -> bytes:
    kind = random.choice(["missing", "badtype", "garbage", "negative"])
    if kind == "missing":
        msg.pop("amount", None)
    elif kind == "badtype":
        msg["amount"] = "abc"
    elif kind == "negative":
        msg["amount"] = -50.0
    else:
        return b"{not a json"
    return json.dumps(msg).encode()


def main():
    a = parse_args()
    random.seed(a.seed)
    df = pd.read_parquet(a.file)
    # pool construit AVANT --limit : sinon un petit --limit ne contient souvent aucune fraude
    fraud_pool = df[df.is_fraud == 1].to_dict("records") if "is_fraud" in df else []
    if a.limit:
        df = df.head(a.limit)
    records = df.to_dict("records")
    print(f"{len(records):,} transactions | {len(fraud_pool)} fraudes dans le pool | "
          f"{'BURST' if a.burst else f'{a.rate} tx/s'} | topic={a.topic} | broker={a.bootstrap}")

    prod = None
    if not a.dry_run:
        from confluent_kafka import Producer
        prod = Producer({"bootstrap.servers": a.bootstrap, "linger.ms": 5,
                         "compression.type": "lz4", "acks": "all",
                         "enable.idempotence": True})
    stats = {"sent": 0, "errors": 0, "injected": 0, "corrupted": 0}
    injected_ids = []

    def on_delivery(err, _msg):
        if err is not None:
            stats["errors"] += 1

    def send(key: str, payload: bytes):
        if a.dry_run:
            print(key, payload.decode(errors="replace"))
        else:
            while True:
                try:
                    prod.produce(a.topic, key=key.encode(), value=payload,
                                 on_delivery=on_delivery)
                    break
                except BufferError:
                    prod.poll(0.1)
            prod.poll(0)
        stats["sent"] += 1

    t0 = time.perf_counter()
    next_t = t0
    for i, row in enumerate(records, start=1):
        msg = to_msg(row)
        if random.random() < a.corrupt_ratio:
            send(msg["account_orig"], corrupt(dict(msg)))
            stats["corrupted"] += 1
        else:
            ok, why = validate_transaction(msg)
            assert ok, why
            send(msg["account_orig"], json.dumps(msg).encode())

        if a.inject_fraud_every and fraud_pool and i % a.inject_fraud_every == 0:
            f = to_msg(random.choice(fraud_pool))
            f["transaction_id"] = f"INJ{stats['injected']:07d}"
            # horodatage du flux courant : sinon la fraude rejouée arrive « en retard »
            # et serait écartée par le watermark du Job 2
            f["event_time"], f["step"] = msg["event_time"], msg["step"]
            send(f["account_orig"], json.dumps(f).encode())
            injected_ids.append(f["transaction_id"])
            stats["injected"] += 1

        if not a.burst and not a.dry_run:
            next_t += 1.0 / a.rate
            wait = next_t - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        if i % 5000 == 0:
            el = time.perf_counter() - t0
            print(f"  {i:>9,} envoyées | {i/el:,.0f} tx/s réels | erreurs={stats['errors']}")

    if prod:
        prod.flush()
    el = time.perf_counter() - t0
    print(f"Terminé en {el:.1f}s -> {stats}")
    if injected_ids:
        Path("data/processed/injected_fraud_ids.txt").write_text("\n".join(injected_ids))
        print("IDs des fraudes injectées -> data/processed/injected_fraud_ids.txt")


if __name__ == "__main__":
    main()