"""Vérifie qu'un topic reçoit bien des messages (lecture seule).
  python -m scripts.consume_check                      # 10 messages de transactions.raw
  python -m scripts.consume_check --topic fraud.alerts -n 5
  python -m scripts.consume_check --bootstrap redpanda:9092   # depuis un conteneur
"""
import argparse, json, time
from confluent_kafka import Consumer
from common.schemas import validate_transaction

p = argparse.ArgumentParser()
p.add_argument("--bootstrap", default="localhost:19092")
p.add_argument("--topic", default="transactions.raw")
p.add_argument("-n", type=int, default=10)
p.add_argument("--timeout", type=float, default=15)
a = p.parse_args()

c = Consumer({"bootstrap.servers": a.bootstrap, "group.id": "consume-check",
              "auto.offset.reset": "earliest", "enable.auto.commit": False})
c.subscribe([a.topic])
seen = ok_n = 0
end = time.time() + a.timeout
while seen < a.n and time.time() < end:
    m = c.poll(1.0)
    if m is None or m.error():
        continue
    seen += 1
    raw = m.value().decode(errors="replace")
    try:
        ok, why = validate_transaction(json.loads(raw))
    except json.JSONDecodeError:
        ok, why = False, "JSON invalide"
    ok_n += ok
    print(f"p{m.partition()} off={m.offset()} key={m.key().decode()} valide={ok} ({why})")
c.close()
print(f"{seen} lus, {ok_n} valides")