# Interface Hamza → Zakariya (contrat v1)

Ce document correspond aux fichiers réels du repo : `docker-compose.yml`,
`common/schemas.py`, `producer/replay.py`. En cas de doute, le code fait foi.

## 1. Broker : Redpanda (API Kafka)
- Service / conteneur : `redpanda` · Réseau Docker : `adia01-net`
- Même protocole que Kafka : connecteur Spark `spark-sql-kafka-0-10`, confluent-kafka, etc.

| Où tourne le code | KAFKA_BOOTSTRAP |
|---|---|
| Conteneur Docker (Spark) | `redpanda:9092` |
| Machine hôte (scripts, producer) | `localhost:19092` |

Pour que le service Spark voie Redpanda, dans son compose :
```yaml
networks:
  default:
    name: adia01-net
    external: true
```
Console web des topics : http://localhost:8080

## 2. Autres services
| Service | Dans Docker | Hôte | Identifiants |
|---|---|---|---|
| MinIO (S3) | `http://minio:9000` | `http://localhost:9000` | minioadmin / minioadmin |
| Console MinIO | – | http://localhost:9001 | idem |
| MLflow | `http://mlflow:5000` | `http://localhost:5000` | – |

Buckets créés au démarrage : `bronze`, `silver`, `gold`, `checkpoints`, `mlflow`.
S3A Spark : `fs.s3a.endpoint=http://minio:9000`, `fs.s3a.path.style.access=true`.

## 3. Topics (créés par `redpanda-init` au démarrage)
| Topic | Partitions | Écrit par |
|---|---|---|
| `transactions.raw` | 3 | producer (clé = `account_orig`) |
| `transactions.dlq` | 1 | Job 1 (messages invalides) |
| `fraud.alerts` | 1 | Job 3 |

## 4. Schéma des messages (JSON UTF-8, 1 transaction par message)
| Champ | Type | Nullable | Remarque |
|---|---|---|---|
| transaction_id | string | non | unique, `TX` + 8 chiffres (fraudes injectées : `INJ` + 7 chiffres) |
| event_time | string | non | **ISO 8601 UTC `YYYY-MM-DDTHH:MM:SSZ`** (pas un timestamp numérique) |
| step | int | non | heure simulée PaySim (1..743) |
| type | string | non | PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN |
| amount | double | non | ≥ 0 |
| account_orig | string | non | clé Kafka |
| oldbalance_orig | double | non | |
| newbalance_orig | double | non | |
| account_dest | string | non | |
| oldbalance_dest | double | non | |
| newbalance_dest | double | non | |
| is_flagged_fraud | int | oui | règle métier PaySim |
| produced_at | long | oui | epoch ms au moment de l'envoi |

`is_fraud` n'est **pas** dans le flux. Vérité terrain : `data/processed/ground_truth.parquet`
(`transaction_id`, `is_fraud`).

## 5. Pour le Job 2 (watermark)
- `F.to_timestamp("event_time")` parse directement le format.
- Dates simulées du jeu rejoué : **2026-01-16 17:02:14 → 2026-01-31 22:40:28** (954 393 transactions).
  Elles n'ont aucun lien avec l'heure réelle : ne jamais comparer à `current_timestamp()`.
- Rejeu en ordre chronologique sur 3 partitions → léger désordre possible → watermark conseillé : `10 minutes`.
- Doublons : seulement si on rejoue le fichier deux fois → `dropDuplicates(["transaction_id"])`.

## 6. Messages invalides (test de la DLQ)
`--corrupt-ratio X` produit au hasard : JSON cassé (`{not a json`), `amount` absent,
`amount = "abc"`, `amount` négatif. Référence : `common.schemas.validate_transaction`.

## 7. Démarrage
```bash
pip install -r requirements.txt
docker compose up -d --build
python scripts/prepare_dataset.py          # une seule fois
python -m scripts.check_stack              # doit afficher 5/5 tests OK
python -m producer.replay --rate 50 --limit 5000
python -m scripts.consume_check -n 10
```
Autres modes du producer :
```bash
python -m producer.replay --burst --limit 100000                 # rafale
python -m producer.replay --rate 100 --corrupt-ratio 0.02        # test DLQ
python -m producer.replay --rate 100 --inject-fraud-every 200    # fraudes connues
```
Les fraudes injectées (`INJ…`) reprennent l'`event_time` de la transaction courante (pas de rejet par le
watermark) ; leurs IDs sont écrits dans `data/processed/injected_fraud_ids.txt`.

Producer dans Docker (sans venv, réseau `adia01-net`) :
```bash
COMPOSE_BAKE=false docker compose --profile replay build producer   # une fois
docker compose --profile replay run --rm producer --rate 200 --inject-fraud-every 500
```

Vérifications :
```bash
python -m scripts.validate_dataset      # 13 contrôles du jeu préparé (taille, fraude, split, IDs, contrat)
python -m pytest tests -q               # tests unitaires (schéma, producer, features baseline)
python -m scripts.load_test             # test de charge Kafka -> docs/load_test_results.md (p50/p95/p99)
```
Échantillon de vrais messages : `data/processed/sample_messages.jsonl` (500 lignes, générées par `prepare_dataset.py`).

## 8. Spark : point de départ du Job 1
Package : `org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1`
```python
import os
from pyspark.sql import functions as F
from pyspark.sql.types import *

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "redpanda:9092")
schema = StructType([
    StructField("transaction_id", StringType()), StructField("event_time", StringType()),
    StructField("step", IntegerType()), StructField("type", StringType()),
    StructField("amount", DoubleType()), StructField("account_orig", StringType()),
    StructField("oldbalance_orig", DoubleType()), StructField("newbalance_orig", DoubleType()),
    StructField("account_dest", StringType()), StructField("oldbalance_dest", DoubleType()),
    StructField("newbalance_dest", DoubleType()), StructField("is_flagged_fraud", IntegerType()),
    StructField("produced_at", LongType()),
])
raw = (spark.readStream.format("kafka")
       .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
       .option("subscribe", "transactions.raw")
       .option("startingOffsets", "earliest").load())
parsed = (raw.select(F.col("key").cast("string").alias("kafka_key"),
                     F.col("value").cast("string").alias("raw_json"),
                     "topic", "partition", "offset", F.col("timestamp").alias("kafka_ts"))
          .withColumn("p", F.from_json("raw_json", schema)))
# p IS NULL ou champ obligatoire NULL -> DLQ ; sinon Bronze/Silver
```

## 9. Répartition chronologique 70/15/15
| Split | Lignes | Fraudes | Taux |
|---|---|---|---|
| train | 4 453 834 | 3 642 | 0,082 % |
| val | 954 393 | 561 | 0,059 % |
| test (= flux rejoué) | 954 393 | 4 010 | 0,420 % |