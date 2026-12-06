# Contrat de la couche Gold : `scored_transactions` (Zakariya -> Fatimazahra)

## Où lire
| Élément | Valeur |
|---|---|
| Table Delta | `s3a://gold/scored_transactions` (bucket `gold`, préfixe `scored_transactions/`) |
| Format | Delta Lake, partitionnée par `event_date` |
| MinIO depuis Docker | `http://minio:9000` ; depuis le Mac : `http://localhost:9000` |
| Identifiants | `minioadmin` / `minioadmin` |
| Spark | `spark.read.format("delta").load("s3a://gold/scored_transactions")` |

## Colonnes
| Colonne | Type | Remarque |
|---|---|---|
| transaction_id | string | unique (jamais de doublon : MERGE) |
| event_ts | timestamp | date **simulée** (janvier 2026) : à utiliser pour les fenêtres, jamais `now()` |
| event_date | date | colonne de partition |
| type | string | PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN |
| amount | double | |
| account_orig | string | |
| account_dest | string | |
| fraud_score | double | probabilité de fraude, entre 0 et 1 |
| alert_level | string | `OK` (< 0,5), `SUSPECT` (>= 0,5), `CRITICAL` (>= 0,85) |
| model_version | string | ex. `gbt-paysim-20261205-112725` |
| scored_at | timestamp | heure réelle du scoring |

## Topic Kafka `fraud.alerts` (alertes SUSPECT et CRITICAL uniquement)
- Broker : `redpanda:9092` (Docker) ou `localhost:19092` (Mac). Clé = `account_orig`.
- Valeur = JSON : `transaction_id, event_time (ISO UTC), type, amount, account_orig, account_dest, fraud_score, alert_level, model_version`.
- Livraison **au moins une fois** : après un crash, une alerte peut arriver en double (dédupliquer sur `transaction_id`).

## Ce que Gold ne contient PAS
- **Pas de vérité terrain** (`is_fraud`) : elle est dans `data/processed/ground_truth.parquet` (`transaction_id`, `is_fraud`). Joindre sur `transaction_id` pour calculer précision et rappel réels.
- **Pas d'agrégats** : `gold.fraud_kpis` (volume, taux de fraude, montant suspect par minute et par heure) est à calculer par Fatimazahra à partir de cette table.
- Pas de SHAP : fourni par Youssef.

## Exemple de lecture en Python (sans Spark)

    from deltalake import DeltaTable   # pip install deltalake
    opts = {"AWS_ENDPOINT_URL": "http://localhost:9000", "AWS_ACCESS_KEY_ID": "minioadmin",
            "AWS_SECRET_ACCESS_KEY": "minioadmin", "AWS_REGION": "us-east-1", "AWS_ALLOW_HTTP": "true"}
    df = DeltaTable("s3://gold/scored_transactions", storage_options=opts).to_pandas()

(exemple à adapter ; la lecture avec Spark ci-dessus est celle qui a été testée)
