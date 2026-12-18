# Module Fatimazahra — ADIA-01 Real-Time Banking Fraud Detection

Ce document explique l'architecture, le fonctionnement et l'exécution pas-à-pas de la partie complète **Fatimazahra El Amrani** (**100 % des tâches A1, A2, A3, A4, B1, B2, B3, B4** finalisées et intégrées aux travaux de Hamza, Zakariya et Youssef).

---

## 1. Architecture & Organisation des fichiers

```text
kpi/
  aggregations.py         # A1 : Job PySpark + Spark SQL -> Delta Lake s3a://gold/fraud_kpis*
  queries.py              # A1 : Lecture directe MinIO/Delta (deltalake) + calculs KPI Pandas
alerts/
  alert_processor.py      # A2 : Validation JSON, seuils (0.5 / 0.85), déduplication, SQLite WAL
  consumer.py             # A2 : Consumer Kafka/Redpanda temps réel sur le topic `fraud.alerts`
anomaly_detection/
  features.py             # B1 : 16 features identiques à streaming/features.py
  model.py                # B1 : Pipeline Isolation Forest (imputation + scaling + joblib)
  train.py                # B1 : Entraînement non supervisé sur train.parquet + évaluation val.parquet
  predict.py              # B1 : Scoring batch sur test.parquet / Silver + export pour le dashboard
monitoring/
  drift.py                # B3 : PSI, KS-test, dérive de type/fréquence, qualité, séparation Data/Concept Drift
  evidently_reports.py    # B3 : Génération rapport HTML Evidently + JSON structuré
dashboard/
  data_loader.py          # A3 : Chargement mis en cache & résilient (MinIO, Alertes, Anomalies, Drift)
  charts.py               # A3 : Graphiques interactifs Plotly
  app.py                  # A3 : Dashboard Streamlit temps réel (6 onglets, auto-refresh 2–10s)
  Dockerfile              # A3 : Conteneurisation Docker du dashboard et du consumer
tests/
  test_kpi.py             # A4 : Tests unitaires KPI (cas vides, nulls, ground truth, fenêtres)
  test_alerts.py          # A4 : Tests unitaires consumer (SUSPECT/CRITICAL, dédup, messages malformés)
  test_anomaly.py         # A4 : Tests unitaires Isolation Forest
  test_monitoring.py      # A4 : Tests unitaires Data Drift & séparation Concept Drift
  test_dashboard.py       # A4 : Tests unitaires graphiques Plotly
  test_integration.py     # A4 : Tests E2E (contrats offline + tests live Kafka/MinIO/Delta)
  locustfile.py           # A4 : Tests de charge Locust (débit Kafka + réactivité Dashboard)
```

---

## 2. Flux de données

```text
PaySim (data/processed/*.parquet)
  └── producer/replay.py (Hamza) ──► Redpanda [transactions.raw]
                                       │
                                       ▼
                     Job 1 (Zakariya) ─► Bronze (s3a://bronze/transactions) + [transactions.dlq]
                                       │
                                       ▼
                     Job 2 (Zakariya) ─► Silver (s3a://silver/transactions) + _rejected
                                       │
                                       ▼
                     Job 3 (Zakariya) ─► Gold (s3a://gold/scored_transactions)
                                       │         │
                                       │         └──► Redpanda [fraud.alerts]
                                       │                      │
                                       ▼                      ▼
                     A1: kpi/aggregations.py        A2: alerts/consumer.py
                     (s3a://gold/fraud_kpis*)       (data/alerts/fraud_alerts.db)
                                       │                      │
                                       └──────────┬───────────┘
                                                  ▼
                                       A3: dashboard/app.py (Streamlit :8501)
                                                  ▲
                       ┌──────────────────────────┴──────────────────────────┐
                B1: anomaly_detection/                                B3: monitoring/
                (Isolation Forest .joblib)                            (Evidently HTML + JSON)
```

---

## 3. Explication rapide de chaque module

### A1 — KPIs Gold (`kpi/aggregations.py`, `kpi/queries.py`)
- Calcule les indicateurs bancaires temps réel depuis `s3a://gold/scored_transactions` : nombre total de transactions, transactions suspectes (`SUSPECT` + `CRITICAL`), alertes par sévérité, fraudes confirmées (uniquement quand `ground_truth.parquet` est disponible), taux de fraude, montants totaux/suspects, transactions par minute et par heure (calculés sur `event_ts`, jamais `current_timestamp()`), distribution par type et par sévérité.
- Écrit trois tables Delta dans MinIO : `s3a://gold/fraud_kpis`, `s3a://gold/fraud_kpis_by_type`, `s3a://gold/fraud_kpis_by_severity`.

### A2 — Consumer d'alertes Kafka (`alerts/consumer.py`, `alerts/alert_processor.py`)
- Écoute le topic `fraud.alerts` produit par le Job 3 de Zakariya.
- Ne recrée pas un deuxième moteur de scoring : respecte strictement `fraud_score` et les seuils `SUSPECT >= 0.5` et `CRITICAL >= 0.85`.
- Valide chaque JSON, isole les messages malformés dans la table `malformed_alerts`, déduplique par `transaction_id` (clé primaire SQLite + cache mémoire) et stocke les alertes en SQLite mode **WAL** pour que le dashboard lise en temps réel sans jamais bloquer.

### B1 — Détection d'anomalies Isolation Forest (`anomaly_detection/`)
- Entraîné de manière **100 % non supervisée** sur `data/processed/train.parquet` (16 features identiques à `streaming/features.py`, imputation médiane + standardisation).
- Modèle sauvegardé dans `models/anomaly_detection/isolation_forest.joblib` + métriques d'évaluation dans `models/anomaly_detection/metrics.json`.
- **Important :** une anomalie statistique détectée par Isolation Forest n'est **pas** automatiquement une fraude confirmée ; c'est un signal complémentaire au modèle supervisé.

### B3 — Data Drift avec Evidently (`monitoring/`)
- Compare les données de référence (`train.parquet`) aux données courantes (`test.parquet` ou `s3://silver/transactions`).
- Surveille : dérive des features numériques (PSI + KS-test), montants, distribution des types de transactions (TVD), fréquence horaire (`tx/h`), et qualité des données (valeurs manquantes, doublons, montants négatifs).
- Génère un rapport HTML interactif Evidently (`data/monitoring/evidently_data_drift.html`) + un résumé JSON (`data/monitoring/drift_summary.json`).
- **Distinction stricte :** Data Drift ($P(X)$) ≠ Concept Drift ($P(Y|X)$, évalué uniquement avec labels confirmés) ≠ Dégradation de performance modèle.

### A3 — Dashboard Streamlit (`dashboard/app.py`)
- Interface interactive à 6 onglets : **Overview**, **Transaction Monitoring**, **Fraud Alerts**, **Analytics**, **Model & Drift Monitoring**, **Explainability (SHAP)**.
- Auto-refresh non bloquant (2 à 10 secondes via `@st.fragment`), cache court (`ttl=2–10s`), et gestion propre des déconnexions sans jamais afficher de faux chiffres.

### A4 — Tests Pytest & Charge Locust (`tests/`)
- `pytest tests/ -v` exécute tous les tests unitaires + contrats E2E + tests live (si Docker tourne).
- `tests/locustfile.py` permet de mesurer le débit Kafka (`KafkaTransactionLoadUser`) et la réactivité du dashboard (`DashboardLoadUser`).

---

## 4. Commandes exactes Windows PowerShell

### 4.1 Installation des dépendances
```powershell
pip install -r requirements.txt -r requirements-fatimazahra.txt
```

### 4.2 Entraîner Isolation Forest (B1) & scorer le jeu de test
```powershell
python -m anomaly_detection.train --sample 100000 --eval-sample 50000
python -m anomaly_detection.predict --limit 50000
```

### 4.3 Générer le rapport Data Drift Evidently (B3)
```powershell
# Depuis test.parquet (sans Docker) :
python -m monitoring.evidently_reports --sample 50000

# Ou depuis Silver dans MinIO (quand Docker + Job 2 tournent) :
python -m monitoring.evidently_reports --from-silver --sample 50000
```

### 4.4 Lancer la stack Docker complète + Pipeline temps réel
*(Démarrer d'abord Docker Desktop)*
```powershell
docker compose up -d --build
python -m scripts.check_stack

# Entraîner le modèle MLlib de Zakariya (une fois) :
docker exec spark python streaming/train_model.py --data /app/data/processed/train.parquet --val /app/data/processed/val.parquet --sample 500000

# Lancer les jobs Spark dans des terminaux séparés :
docker exec spark python streaming/job1_kafka_to_bronze.py
docker exec spark python streaming/job2_bronze_to_silver.py
docker exec spark python streaming/job3_silver_to_gold.py

# Lancer le calcul des KPIs Gold (A1) :
docker exec spark python kpi/aggregations.py --once
# (ou en continu toutes les 15s : docker exec spark python kpi/aggregations.py --interval 15)

# Injecter des transactions via le producer de Hamza :
python -m producer.replay --rate 50 --limit 5000 --inject-fraud-every 100 --corrupt-ratio 0.01
```

### 4.5 Lancer le Consumer d'alertes (A2) & le Dashboard Streamlit (A3) en local
```powershell
# Terminal 1 — Consumer Kafka fraud.alerts :
python -m alerts.consumer

# Terminal 2 — Dashboard Streamlit (http://localhost:8501) :
streamlit run dashboard/app.py
```
*(Si vous utilisez `docker compose up -d --build`, `alert-consumer` et `dashboard` démarrent aussi automatiquement sur http://localhost:8501.)*

### 4.6 Lancer les tests Pytest & Locust (A4)
```powershell
# Tous les tests unitaires + E2E :
python -m pytest tests/ -v

# Test de charge Locust (interface web sur http://localhost:8089) :
locust -f tests/locustfile.py --host http://localhost:8501

# Test de charge Locust en mode headless (10 users, 30 secondes, export CSV) :
locust -f tests/locustfile.py --headless -u 10 -r 2 -t 30s --host http://localhost:8501 --csv data/monitoring/load_test
```

---

## 5. Intégration finale avec Youssef (B2 SHAP & B4 Performance)

- **B2 — Explainability SHAP (`explainability/shap_visualization.py`)** : réutilise directement les sorties SHAP réelles de Youssef (`ml/reports/shap_resultats.json`, `ml/reports/shap_exemples_A.json`, figures `ml/reports/shap_*.png`, et modèle figé `ml/handoff/zakariya/xgb-paysim-A2-20261216-194846.json` en lecture seule), sans réentraîner ni remplacer son modèle. Intégré dans l'onglet **SHAP Explainability** de NEXORA.
- **B4 — Monitoring de performance dans le temps (`monitoring/performance.py`)** : lit la table Delta `s3://gold/model_metrics` de Youssef (`ml/src/model_metrics.py`) ou la recalcule avec délai simulé de 24 h sur `event_ts`, sépare `fallback-rules`, compare la précision `CRITICAL` aux repères gelés **0,9155 (Val)** et **0,8268 (Test)** (`ml/reports/test_results.json`), et génère des alertes automatiques de dégradation dans l'onglet **Model & Drift Monitoring**.
