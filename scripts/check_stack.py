"""Test complet de la stack Docker. Usage : python -m scripts.check_stack"""
import sys, time, uuid, urllib.request
import boto3
from botocore.config import Config
from confluent_kafka import Consumer, Producer
from confluent_kafka.admin import AdminClient, NewTopic

from common.config import (KAFKA_BOOTSTRAP, S3_ENDPOINT, MLFLOW_TRACKING_URI,
                           AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
from common.schemas import TOPIC_ALERTS, TOPIC_DLQ, TOPIC_RAW

results = []


def check(name, fn):
    try:
        print(f"[OK]   {name} -> {fn()}")
        results.append(True)
    except Exception as e:
        print(f"[FAIL] {name} -> {type(e).__name__}: {e}")
        results.append(False)


def kafka_topics():
    admin = AdminClient({"bootstrap.servers": KAFKA_BOOTSTRAP})
    md = admin.list_topics(timeout=10)
    topics = {t: len(v.partitions) for t, v in md.topics.items() if not t.startswith("_")}
    for t, n in [(TOPIC_RAW, 3), (TOPIC_DLQ, 1), (TOPIC_ALERTS, 1)]:
        assert t in topics, f"topic manquant: {t}"
        assert topics[t] == n, f"{t}: {topics[t]} partitions (attendu {n})"
    return f"{len(md.brokers)} broker(s) ; {TOPIC_RAW}=3p, {TOPIC_DLQ}=1p, {TOPIC_ALERTS}=1p"


def kafka_roundtrip():
    topic = "healthcheck"
    admin = AdminClient({"bootstrap.servers": KAFKA_BOOTSTRAP})
    for _, f in admin.create_topics([NewTopic(topic, 1, 1)]).items():
        try:
            f.result(timeout=10)
        except Exception:
            pass                                   # existe déjà
    token = uuid.uuid4().hex
    p = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP})
    p.produce(topic, key=b"k", value=token.encode())
    p.flush(10)
    c = Consumer({"bootstrap.servers": KAFKA_BOOTSTRAP, "group.id": "hc-" + token,
                  "auto.offset.reset": "earliest"})
    c.subscribe([topic])
    end = time.time() + 25
    while time.time() < end:
        m = c.poll(1.0)
        if m is not None and not m.error() and m.value().decode() == token:
            c.close()
            return "message produit puis relu"
    c.close()
    raise RuntimeError("message non relu en 25 s")


def minio_buckets():
    s3 = boto3.client("s3", endpoint_url=S3_ENDPOINT, aws_access_key_id=AWS_ACCESS_KEY_ID,
                      aws_secret_access_key=AWS_SECRET_ACCESS_KEY, region_name="us-east-1",
                      config=Config(signature_version="s3v4"))
    names = {b["Name"] for b in s3.list_buckets()["Buckets"]}
    missing = {"bronze", "silver", "gold", "checkpoints", "mlflow"} - names
    assert not missing, f"buckets manquants: {missing}"
    return sorted(names)


def mlflow_health():
    with urllib.request.urlopen(MLFLOW_TRACKING_URI.rstrip("/") + "/health", timeout=10) as r:
        assert r.status == 200
        return r.read().decode().strip()


def mlflow_artifact():
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("healthcheck")
    with mlflow.start_run(run_name="check_stack") as run:
        mlflow.log_param("ok", 1)
        mlflow.log_text("hello minio", "hello.txt")
    return f"run {run.info.run_id[:8]} + artefact envoyé dans MinIO (bucket mlflow)"


check("Kafka : broker + 3 topics", kafka_topics)
check("Kafka : produire puis consommer", kafka_roundtrip)
check("MinIO : 5 buckets", minio_buckets)
check("MLflow : /health", mlflow_health)
check("MLflow : artefact -> MinIO", mlflow_artifact)

print(f"\n{sum(results)}/{len(results)} tests OK")
sys.exit(0 if all(results) else 1)