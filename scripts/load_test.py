"""Test de charge du flux Kafka/Redpanda : débit et latence p50/p95/p99.

Latence mesurée = heure de consommation - produced_at (posé par le producer, epoch ms).
Le consommateur est démarré AVANT l'envoi (nouveau group.id, offsets « latest »), donc seuls
les messages du test sont mesurés.

Par défaut on écrit dans un topic dédié (`loadtest.raw`, 3 partitions, clé = account_orig)
pour ne pas polluer le pipeline Bronze/Silver/Gold. `--topic transactions.raw` mesure le
vrai topic (les Jobs Spark consommeront alors aussi ces messages).

  python -m scripts.load_test                                   # paliers 100, 500, 1000, 2000 tx/s
  python -m scripts.load_test --rates 200 1000 --duration 20
  python -m scripts.load_test --burst --n 100000 --append       # débit maximal, ajouté au rapport
Résultats : docs/load_test_results.json + docs/load_test_results.md
"""
import argparse, json, threading, time, uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from confluent_kafka import Consumer, Producer
from confluent_kafka.admin import AdminClient, NewTopic

from common.config import KAFKA_BOOTSTRAP
from producer.replay import to_msg

OUT = Path("docs")


def ensure_topic(bootstrap, topic, partitions):
    admin = AdminClient({"bootstrap.servers": bootstrap})
    if topic in admin.list_topics(timeout=10).topics:
        return
    for _, f in admin.create_topics([NewTopic(topic, partitions, 1)]).items():
        try:
            f.result(timeout=10)
        except Exception:
            pass


class LatencyConsumer(threading.Thread):
    def __init__(self, bootstrap, topic, run_id):
        super().__init__(daemon=True)
        self.c = Consumer({"bootstrap.servers": bootstrap, "group.id": f"loadtest-{uuid.uuid4().hex}",
                           "auto.offset.reset": "latest", "enable.auto.commit": False,
                           "fetch.wait.max.ms": 10})
        self.assigned = threading.Event()
        self.c.subscribe([topic], on_assign=lambda c, p: self.assigned.set())
        self.run_id = run_id
        self.lat_ms, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            m = self.c.poll(0.1)
            if m is None or m.error():
                continue
            now = time.time() * 1000
            try:
                d = json.loads(m.value())
            except ValueError:
                continue
            if d.get("transaction_id", "").startswith(self.run_id):
                self.lat_ms.append(now - d["produced_at"])
        self.c.close()


def run_step(bootstrap, topic, records, rate, n, burst):
    run_id = f"LT{uuid.uuid4().hex[:6]}-"
    cons = LatencyConsumer(bootstrap, topic, run_id)
    cons.start()
    deadline = time.time() + 30
    while not cons.assigned.is_set() and time.time() < deadline:
        time.sleep(0.1)          # poll() tourne dans le thread : on attend l'assignation
    time.sleep(1.0)              # laisse le consommateur se positionner en fin de partition

    prod = Producer({"bootstrap.servers": bootstrap, "linger.ms": 5, "compression.type": "lz4",
                     "acks": "all", "enable.idempotence": True})
    errors = [0]

    def on_delivery(err, _):
        if err is not None:
            errors[0] += 1

    t0 = time.perf_counter()
    next_t = t0
    for i in range(n):
        msg = to_msg(records[i % len(records)])
        msg["transaction_id"] = f"{run_id}{i:08d}"
        while True:
            try:
                prod.produce(topic, key=msg["account_orig"].encode(),
                             value=json.dumps(msg).encode(), on_delivery=on_delivery)
                break
            except BufferError:
                prod.poll(0.05)
        prod.poll(0)
        if not burst:
            next_t += 1.0 / rate
            wait = next_t - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
    prod.flush(60)
    send_s = time.perf_counter() - t0

    end = time.time() + 30
    while len(cons.lat_ms) < n and time.time() < end:
        time.sleep(0.2)
    cons.stop.set()
    cons.join(5)

    lat = np.array(cons.lat_ms) if cons.lat_ms else np.array([np.nan])
    return {
        "target_rate": "burst" if burst else rate, "sent": n, "received": len(cons.lat_ms),
        "lost": n - len(cons.lat_ms), "delivery_errors": errors[0],
        "achieved_rate_tx_s": round(n / send_s, 1),
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        "latency_ms_p99": round(float(np.percentile(lat, 99)), 1),
        "latency_ms_max": round(float(np.max(lat)), 1),
    }


def write_report(rows, args):
    OUT.mkdir(exist_ok=True)
    meta = {"date": datetime.now().isoformat(timespec="seconds"), "bootstrap": args.bootstrap,
            "topic": args.topic, "partitions": args.partitions}
    (OUT / "load_test_results.json").write_text(json.dumps({"meta": meta, "results": rows}, indent=2),
                                                encoding="utf-8")
    lines = ["# Test de charge Kafka/Redpanda", "",
             f"Date : {meta['date']} · broker `{args.bootstrap}` · topic `{args.topic}` "
             f"({args.partitions} partitions) · latence = consommation − `produced_at`", "",
             "| Cadence visée | Envoyés | Reçus | Perdus | Débit réel (tx/s) | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['target_rate']} | {r['sent']:,} | {r['received']:,} | {r['lost']:,} | "
                     f"{r['achieved_rate_tx_s']:,} | {r['latency_ms_p50']} | {r['latency_ms_p95']} | "
                     f"{r['latency_ms_p99']} | {r['latency_ms_max']} |")
    lines += ["", "Généré par `python -m scripts.load_test`."]
    (OUT / "load_test_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default=KAFKA_BOOTSTRAP)
    ap.add_argument("--topic", default="loadtest.raw")
    ap.add_argument("--partitions", type=int, default=3)
    ap.add_argument("--file", default="data/processed/test.parquet")
    ap.add_argument("--rates", type=float, nargs="+", default=[100, 500, 1000, 2000])
    ap.add_argument("--duration", type=float, default=15, help="secondes par palier")
    ap.add_argument("--burst", action="store_true", help="un seul palier sans pause")
    ap.add_argument("--n", type=int, default=50000, help="messages en mode --burst")
    ap.add_argument("--append", action="store_true", help="ajoute les paliers au rapport existant")
    a = ap.parse_args()

    ensure_topic(a.bootstrap, a.topic, a.partitions)
    records = pd.read_parquet(a.file).head(200_000).to_dict("records")
    steps = [(0, a.n, True)] if a.burst else [(r, int(r * a.duration), False) for r in a.rates]
    rows = []
    for rate, n, burst in steps:
        print(f"-> palier {'BURST' if burst else f'{rate:g} tx/s'} : {n:,} messages…", flush=True)
        r = run_step(a.bootstrap, a.topic, records, rate, n, burst)
        print("   ", r, flush=True)
        rows.append(r)
    prev = OUT / "load_test_results.json"
    if a.append and prev.exists():
        rows = json.loads(prev.read_text(encoding="utf-8"))["results"] + rows
    write_report(rows, a)
    print("Résultats -> docs/load_test_results.md / .json")


if __name__ == "__main__":
    main()
