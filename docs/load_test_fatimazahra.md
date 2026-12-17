# Rapport de Test de Charge — Locust (Task A4 · Fatimazahra)

- **Date d'exécution :** 2026-12-17 22:08:50 UTC
- **Mode :** `all`
- **Utilisateurs virtuels :** `10` (montée en charge : `2/s`)
- **Durée :** `30s`
- **Cible Dashboard :** `http://localhost:8502`
- **Broker Kafka/Redpanda :** `localhost:19092`
- **Rapport HTML interactif :** `data\monitoring\load_test_report.html`

## Résultats mesurés

| Type | Endpoint / Opération | Requêtes | Échecs | Débit (req/s) | Médiane (ms) | P95 (ms) | P99 (ms) | Max (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GET | `dashboard_health` | 62 | 0 | 2.20 | 3 | 7 | 12 | 12.362000008579344 |
| GET | `dashboard_home` | 10 | 0 | 0.35 | 3 | 140 | 140 | 144.96849999704864 |
| KAFKA | `kafka_produce_corrupt` | 35 | 0 | 1.24 | 0.011099997209385037 | 0 | 0 | 0.109200002043508 |
| KAFKA | `kafka_produce_valid` | 3568 | 0 | 126.48 | 0.007800001185387373 | 0 | 0 | 2.711499997531064 |
|  | `Aggregated` | 3675 | 0 | 130.27 | 0.007800001185387373 | 0 | 3 | 144.96849999704864 |

## Limites & observations

- Ce test est exécuté sur une machine locale Windows (Docker Desktop, broker Redpanda 1 nœud, 1 Go RAM).
- `kafka_produce_valid` et `kafka_produce_corrupt` (1 % de messages corrompus vers la DLQ) mesurent le débit d'ingestion côté producer `confluent-kafka`.
- `dashboard_health` et `dashboard_home` mesurent la réactivité HTTP de NEXORA (Streamlit) sous accès concurrents sans blocage par Kafka.
