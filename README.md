# ADIA-01 · Détection de fraude bancaire en temps réel

Flux PaySim rejoué dans Kafka (Redpanda) → lakehouse Delta sur MinIO (Bronze → Silver → Gold)
→ scoring Spark → alertes `fraud.alerts` → dashboard.

## Démarrage rapide
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (source .venv/bin/activate sinon)
pip install -r requirements.txt
docker compose up -d --build
python scripts/prepare_dataset.py                     # une seule fois (data/raw/PS_*.csv requis)
python -m scripts.check_stack                         # 5/5 tests OK
python -m producer.replay --rate 50 --limit 5000
```

## Documentation
| Sujet | Fichier |
|---|---|
| Contrat du flux Kafka, services, topics (Hamza → Zakariya) | [docs/data_contract.md](docs/data_contract.md) |
| Contrat de la couche Gold (Zakariya → Fatimazahra) | [docs/gold_contract.md](docs/gold_contract.md) |
| Contrat ML / SHAP / `model_metrics` (Youssef → Fatimazahra) | [ml/handoff/fatimazahra/README.md](ml/handoff/fatimazahra/README.md) |
| Module Fatimazahra (KPIs Gold, Alert Consumer, Dashboard NEXORA, Isolation Forest, Drift, SHAP & Performance) | [docs/fatimazahra_module.md](docs/fatimazahra_module.md) |
| Analyse exploratoire PaySim | [notebooks/01_eda_paysim.ipynb](notebooks/01_eda_paysim.ipynb) |
| Modèles de référence (LR + RF, déséquilibre) | [docs/baseline_results.md](docs/baseline_results.md) |
| Test de charge Kafka (latence p95) | [docs/load_test_results.md](docs/load_test_results.md) |

## Modèles de référence
```bash
python -m ml.baseline.train_baseline                  # 16 runs -> MLflow (expérience baseline-hamza)
```
MLflow : http://localhost:5000 · Console Redpanda : http://localhost:8080 · MinIO : http://localhost:9001
